"""V9.0 shared BERT with gated aggregation of deterministic 3+2 review groups."""

import hashlib
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .automation import AutoBudgetReached, auto_cache_array, auto_checkpoint, auto_digest, auto_guard
from .balanced import FIELDS, balanced_inputs, pad_examples
from .bert import bert_batch_vectors, bert_device, load_offline_bert
from .common import check_course_counts, load_data, settings, validation_split, write_json, write_submission
from .semantic_reviews import prepare_sentences, select_tokens, split_reviews
from .v6 import MINE_DEPTH, choose_negatives, compare_depths, rerank
from .v51 import V5_SPLIT
from .v62 import (DEPTHS, benchmark, fingerprint, frozen_candidates, retrieval_cache, score_cache,
                  train_epochs, training_step)
from .v63 import frozen_encoder, load_cross, semantic_products


GROUPS = ((0, 1, 2), (3, 4))
LIMIT = 384
FINAL_DEPTHS = (50, 100, 150, 200)
ENCODER_LR = 5e-6
HEAD_LR = 2e-5
REFERENCE = {
    "V6.3": {100: .62850, 200: .65000},
    "V8.0": {100: .61900, 200: .64625},
    "V6.3 + V8.0 exploratory": {100: .64050, 200: .67000},
}
PROXY_REFERENCE = {50: .593750, 100: .625, 200: .671875}


class HierarchicalReranker(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.gate = torch.nn.Linear(2 * hidden, hidden)
        self.aggregation = torch.nn.Sequential(torch.nn.Linear(3 * hidden, hidden // 2),
                                                torch.nn.GELU(), torch.nn.LayerNorm(hidden // 2))
        self.score = torch.nn.Linear(hidden // 2, 1)

    def forward(self, packed):
        cls = self.encoder(**packed).last_hidden_state[:, 0, :]
        a, b = cls.chunk(2, dim=0)
        weight = self.gate(torch.cat((a, b), dim=-1)).sigmoid()
        blended = weight * a + (1 - weight) * b
        features = torch.cat((blended, (a - b).abs(), a * b), dim=-1)
        return self.score(self.aggregation(features)).squeeze(-1)


def pack_groups(reviews, products, tokenizer, device, *, audit=False):
    first, second, measurements = [], [], []
    by_query = {}
    for i, row in enumerate(reviews):
        by_query.setdefault(id(row), []).append(i)
    encoded = [None] * len(reviews)
    for indices in by_query.values():
        pieces, joined, offsets, vectors = reviews[indices[0]]
        similarities = np.stack([products[i][1] for i in indices]) @ vectors.astype(np.float32).T
        for i, scores in zip(indices, similarities):
            metadata = products[i][0]
            packed = []
            for group in GROUPS:
                def select(local, quota):
                    j = group[local]
                    return select_tokens(pieces[j], scores[offsets[j]:offsets[j + 1]], quota, .25)

                packed.append(balanced_inputs(tuple(joined[j] for j in group) + tuple(metadata),
                                              LIMIT, tokenizer, select=select))
            encoded[i] = packed
            if audit:
                legacy = balanced_inputs((*joined, *metadata), 512, tokenizer)[2]
                kept_a, kept_b = packed[0][2], packed[1][2]
                measurements.append({
                    "original_reviews": sum(map(len, joined)), "original_metadata": sum(map(len, metadata)),
                    "v63_review_tokens": sum(legacy[:5]), "v63_metadata_tokens": sum(legacy[5:]),
                    "v9_review_tokens": sum(kept_a[:3]) + sum(kept_b[:2]),
                    "v9_unique_metadata_tokens": sum(map(max, zip(kept_a[3:], kept_b[2:]))),
                    "v9_total_metadata_tokens": sum(kept_a[3:] + kept_b[2:]),
                    "v9_duplicate_metadata_positions": sum(map(min, zip(kept_a[3:], kept_b[2:]))),
                    "v9_reviews_represented": sum(n > 0 for n in kept_a[:3] + kept_b[:2]),
                    "v63_reviews_represented": sum(n > 0 for n in legacy[:5]),
                    "v9_group_a_tokens": len(packed[0][0]), "v9_group_b_tokens": len(packed[1][0]),
                })
    for a, b in encoded:
        first.append(a)
        second.append(b)
    return pad_examples(tokenizer, first + second, device), measurements


def forward(reviews, products, tokenizer, model, device, bf16):
    tokens, _ = pack_groups(reviews, products, tokenizer, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        return model(tokens).float()


def load_hierarchical(base, device, teacher_checkpoint, source_fingerprint, teacher_epoch):
    _, tokenizer, encoder = load_offline_bert(base, torch.device("cpu"))
    weights = torch.load(teacher_checkpoint, map_location="cpu", weights_only=True)
    if weights.get("fingerprint") != source_fingerprint or weights.get("epoch") != teacher_epoch:
        raise ValueError("V6.3 initialization checkpoint does not match its report")
    prefix = "encoder."
    encoder.load_state_dict({k[len(prefix):]: v for k, v in weights["model"].items() if k.startswith(prefix)})
    del weights
    torch.manual_seed(settings.SEED)
    return tokenizer, HierarchicalReranker(encoder).to(device).eval()


def optimizer_for(model, steps):
    enc_params = list(model.encoder.parameters())
    excluded = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in excluded]
    optimizer = torch.optim.AdamW([{"params": enc_params, "lr": ENCODER_LR},
                                   {"params": head_params, "lr": HEAD_LR}], foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / max(1, round(steps * .06)),
                                 max(0, (steps - s) / max(1, round(steps * .94)))))
    return optimizer, scheduler


def retention_summary(samples):
    totals = {name: sum(x[name] for x in samples) for name in samples[0]}
    output = {f"mean_{name}": value / len(samples) for name, value in totals.items()}
    output["queries"] = len(samples)
    for model, meta in (("v9", "v9_unique_metadata_tokens"), ("v63", "v63_metadata_tokens")):
        output[f"{model}_review_retention"] = totals[f"{model}_review_tokens"] / max(1, totals["original_reviews"])
        output[f"{model}_metadata_retention"] = totals[meta] / max(1, totals["original_metadata"])
    return output


def throughput(timing):
    rate = timing["pairs_per_second"]
    return {**timing, "complete_pairs_per_second": rate,
            "bert_branch_pairs_per_second": 2 * rate if rate is not None else None}


def pair_files(folder, candidate_ids, records, item_ids, *, configuration):
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(candidate_ids.astype("<i8").tobytes()).hexdigest()
    manifest_file = folder / "manifest.json"
    manifest = {**configuration, "candidate_sha256": digest,
                "query_order_sha256": fingerprint([r["query_id"] for r in records]),
                "catalog_order_sha256": fingerprint(item_ids),
                "candidate_ids": "candidates.npy (catalog row indices); catalog_item_ids.json maps to item_id",
                "dense_scores": "dense/ (32 rows per numeric shard in candidate order)",
                "relevance_scores": configuration.get("relevance_scores",
                    "relevance/ (32 rows per numeric shard in candidate order)"),
                "dense_score_type": "V5.1 cosine on cached candidate IDs",
                "fusion": "0.75 / (20 + reranker_rank) + 0.25 / (20 + V5.1_rank)",
                "depth": candidate_ids.shape[1]}
    if manifest_file.is_file() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError("Cached V9.0 scores use a different ordered shortlist or configuration")
    auto_cache_array(folder / "candidates.npy", lambda: candidate_ids, lambda a: np.array_equal(a, candidate_ids))
    write_json(folder / "catalog_item_ids.json", item_ids)
    write_json(folder / "query_ids.json", [r["query_id"] for r in records])
    write_json(manifest_file, manifest)


def dense_scores(folder, candidates, rows, catalog_path, tokenizer, encoder, device, deadline):
    folder.mkdir(parents=True, exist_ok=True)
    vectors = np.load(catalog_path, mmap_mode="r", allow_pickle=False)
    for start in tqdm(range(0, len(rows), 32), desc="Saved V5.1 cosine scores", unit="block"):
        auto_guard(deadline)
        c = candidates[start:start + 32]

        def build():
            batch = rows[start:start + len(c)]
            texts = [review["text"] for row in batch for review in row["reviews"]]
            bs = settings.BERT_BATCH_SIZE
            with torch.inference_mode():
                encoded = np.concatenate([bert_batch_vectors(texts[i:i + bs], tokenizer, encoder, device)
                                          .cpu().numpy() for i in range(0, len(texts), bs)])
            queries = encoded.reshape(len(batch), 5, -1).mean(axis=1)
            queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
            return np.einsum("bd,bkd->bk", queries, vectors[c]).astype(np.float32)

        auto_cache_array(folder / f"{start:06d}.npy", build,
                         lambda a: a.shape == c.shape and a.dtype == np.float32 and np.isfinite(a).all())


def paired_proxy(folder, source, candidates, labels, depths, report):
    """Reconcile archived proxy metrics before publishing any paired counts."""
    width = candidates.shape[1]
    expected = (len(labels), width)
    prior = folder / "cross" / f"proxy-epoch-{source['best_epoch']}"

    def read(path):
        blocks = [np.load(path / f"{i:06d}.npy", allow_pickle=False)
                  for i in range(0, len(labels), 32)]
        array = np.vstack(blocks)
        if array.shape != expected or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("Invalid proxy score shards")
        return array

    try:
        reference = read(prior)
        published = next(e["results"] for e in source["epochs"] if e["epoch"] == source["best_epoch"])
        observed = compare_depths(candidates, reference, labels, candidates.max() + 1, depths)
        for measured in observed:
            other = next(r for r in published if r["depth"] == measured["depth"] and r["method"] == measured["method"])
            if any(not math.isclose(measured[k], other[k], abs_tol=1e-8)
                   for k in ("Recall@10", "MRR@10", "candidate_recall")):
                raise ValueError("Archived V6.3 proxy scores do not reproduce published metrics")
    except (OSError, ValueError, StopIteration, KeyError, EOFError):
        return {"status": "unavailable", "source": str(prior),
                "reason": "Missing, incompatible, or unverifiable V6.3 proxy shards"}
    results = []
    for epoch in report["epochs"]:
        own = read(Path(epoch["checkpoint"]).parent / f"proxy-epoch-{epoch['epoch']}")
        for depth in depths:
            before = (rerank(candidates[:, :depth], reference[:, :depth], "fusion")[:, :10]
                      == labels[:, None]).any(axis=1)
            after = (rerank(candidates[:, :depth], own[:, :depth], "fusion")[:, :10]
                     == labels[:, None]).any(axis=1)
            results.append({"epoch": epoch["epoch"], "depth": depth, "V9_only": int((after & ~before).sum()),
                            "V6.3_only": int((before & ~after).sum()), "both": int((before & after).sum()),
                            "neither": int((~before & ~after).sum())})
    return {"status": "complete", "rows": results, "interpretation": "Exploratory paired proxy counts"}


def benchmark_v9(data, train, val, train_ranks, features, products, sentence_stats, loader,
                 base, device, bf16, deadline):
    labels = data["labels"][train[:len(features)]]
    b = min(settings.V6_TRAIN_BATCH, len(features))
    c = train_ranks[:len(features)]
    groups = np.column_stack((labels[:b], choose_negatives(c[:b], labels[:b], settings.SEED + 100)))
    rates = benchmark(base, device, bf16, features[:b], groups, products, features[:8], c[:8, :100],
                      deadline, forward=forward, warmup=True, model_loader=loader, diagnose=True)
    for phase in ("training", "inference"):
        complete = rates[f"{phase}_pairs_per_second"]
        rates[f"{phase}_complete_pairs_per_second"] = complete
        rates[f"{phase}_bert_branch_pairs_per_second"] = 2 * complete
    if device.type == "cuda":
        tokenizer, model = loader(base, device)
        try:
            with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                n = min(4, c.shape[1])
                forward(features[:1] * n, [products[i] for i in c[0, :n]], tokenizer, model, device, bf16)
                torch.cuda.synchronize(device)
            rates["diagnostics"]["attention_ops"] = [x.key for x in profile.key_averages()
                                                    if "scaled_dot_product" in x.key]
        except RuntimeError as error:
            rates["diagnostics"]["attention_profile_error"] = type(error).__name__
        del model
    training = len(train) * 9 / rates["training_complete_pairs_per_second"]
    inf = rates["inference_complete_pairs_per_second"]
    width = min(200, len(data["documents"]))
    proxy = min(256, len(val)) * width / inf
    full = len(val) * width / inf
    prep_rate = sentence_stats["sample_sentences"] / sentence_stats["sample_seconds"]
    prep_seconds = sentence_stats["train_validation_sentences"] / max(1., prep_rate)
    final_prep = sentence_stats["test_sentences"] / max(1., prep_rate)
    final = {str(k): {"scoring": len(data["test"]) * min(k, width) / inf,
                      "scoring_plus_uncached_sentence_vectors":
                          len(data["test"]) * min(k, width) / inf + final_prep}
             for k in FINAL_DEPTHS}
    core = 2 * (training + proxy) + full
    estimate = {"one_epoch_training_seconds": training, "two_epoch_training_seconds": 2 * training,
                "one_proxy_seconds": proxy, "both_proxies_seconds": 2 * proxy,
                "full_validation_seconds": full, "train_val_uncached_sentence_seconds": prep_seconds,
                "final_uncached_sentence_seconds": final_prep, "final_seconds": final,
                "total_if_sentence_cache_reused_seconds": {k: core + x["scoring"] for k, x in final.items()},
                "total_cold_seconds": {k: core + prep_seconds + x["scoring_plus_uncached_sentence_vectors"]
                                       for k, x in final.items()},
                "setup_observed_seconds": sentence_stats,
                "estimate_excludes": "scheduler administration, checkpoint I/O, and full dense cache reconstruction"}
    estimate["warnings"] = ["The depth-100 cold plan exceeds 15 instance hours."
                            ] if estimate["total_cold_seconds"]["100"] > 15 * 3600 else []
    return rates, estimate


def run_v9(data_dir, output, mode, checkpoint, device_setting, *, verify_course_sizes=True):
    if mode == "SMOKE":
        return smoke(output)
    if mode not in {"BENCHMARK", "EXPERIMENT", "VALIDATE", "FINAL"}:
        raise ValueError("Choose SMOKE, BENCHMARK, EXPERIMENT, VALIDATE, or FINAL for V9.0")
    if mode == "EXPERIMENT" and not settings.V9_ALLOW_TRAINING:
        raise ValueError("Review the benchmark and explicitly set V9_ALLOW_TRAINING before EXPERIMENT")
    if mode == "VALIDATE" and not settings.V9_ALLOW_FULL_VALIDATION:
        raise ValueError("Review proxy results and explicitly set V9_ALLOW_FULL_VALIDATION before VALIDATE")
    base, device = Path(checkpoint).expanduser().resolve(), bert_device(device_setting)
    bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if verify_course_sizes and not bf16:
        raise ValueError("V9.0's AWS benchmark and experiment require CUDA BF16")
    started = time.monotonic()
    if (settings.V6_TRAIN_BATCH != 4 or settings.V6_SCORE_BATCH < 1 or settings.V6_RECOVERY_STEPS < 1
            or settings.V9_FINAL_DEPTH not in FINAL_DEPTHS or settings.V9_BUDGET_MINUTES <= 0
            or tuple(settings.FIELDS) != FIELDS):
        raise ValueError("V9.0 requires batch size 4, a supported depth, positive budget and the original fields")
    deadline = started + settings.V9_BUDGET_MINUTES * 60
    teacher = Path(settings.V9_SOURCE_CHECKPOINT).expanduser()
    parent = teacher.parent.parent
    source = json.loads((parent / "report.json").read_text())
    if source.get("status") != "complete" or source["v7"]["selection"]["generator"] != "V5.1":
        raise ValueError("Use the completed V6.3 run with frozen V5.1 candidates")
    print(f"V9.0 {mode}: checking local source and candidate cache.", flush=True)
    data = load_data(data_dir, include_product_fields=True)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, val, split = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if split != source["split_id"] or (verify_course_sizes and
            (split != V5_SPLIT or settings.SEED != 42 or (len(train), len(val)) != (16000, 4000))):
        raise ValueError("V9.0 requires the original split and seed 42")
    proxy = np.sort(np.random.default_rng(settings.SEED).choice(len(val), min(256, len(val)), replace=False))
    proxy_hash = hashlib.sha256(proxy.astype("<i8").tobytes()).hexdigest()
    retriever = Path(settings.V6_RETRIEVER).expanduser()
    retriever_report = json.loads((retriever.parent / "report.json").read_text())
    identity, cache = retrieval_cache(data_dir, output, base, retriever, split, device)
    if (source["configuration"]["proxy_hash"] != proxy_hash
            or fingerprint({"retrieval": identity, "configuration": source["configuration"]}) != source["fingerprint"]):
        raise ValueError("Match V6.3's retrieval environment, source data and validation proxy")
    configuration = dict(version=1, teacher=auto_digest(teacher), teacher_run=source["fingerprint"],
                         groups=GROUPS, max_tokens=LIMIT, review_fraction=.6, prefix_fraction=.25,
                         encoder_peak_lr=ENCODER_LR, head_peak_lr=HEAD_LR, seed=settings.SEED,
                         epochs=2, effective_query_batch=4, score_batch=settings.V6_SCORE_BATCH,
                         bf16=bf16, proxy_hash=proxy_hash)
    key = fingerprint({"retrieval": identity, "configuration": configuration})
    folder = output / "V9.0" / key[:16]
    cross = folder / "cross"
    path = folder / "report.json"
    report = json.loads(path.read_text()) if path.is_file() else {
        "experiment_id": "V9.0", "fingerprint": key, "configuration": configuration, "split_id": split,
        "epochs": [], "training_seconds": 0., "artifacts": {"report": str(path), "resume": str(cross / "resume.pt")},
    }
    if mode == "BENCHMARK" and "estimate" in report:
        return report
    if mode != "BENCHMARK" and "estimate" not in report:
        raise ValueError("Run BENCHMARK first")
    if mode == "EXPERIMENT" and report.get("proxy_complete"):
        return report
    if mode in {"VALIDATE", "FINAL"} and not report.get("proxy_complete"):
        raise ValueError("Complete EXPERIMENT and review proxy metrics first")
    if mode == "VALIDATE" and "full_validation" in report:
        return report
    if mode == "FINAL" and "full_validation" not in report:
        raise ValueError("Complete separately approved VALIDATE before FINAL")

    def loader(path, device):
        return load_hierarchical(path, device, teacher, source["fingerprint"], source["best_epoch"])

    elapsed = report.get("runtime_seconds", 0.)

    def publish(status="running"):
        report.update(mode=mode, status=status, runtime_seconds=elapsed + time.monotonic() - started)
        write_json(path, report)
        write_json(output / "V9.0" / "latest.json", {"status": status, "report": str(path)})

    size = len(data["documents"])
    depths = tuple(sorted({min(size, k) for k in DEPTHS}))
    full_depths = tuple(sorted({min(size, k) for k in (100, 200)}))

    def retrieve(name, rows, width):
        return frozen_candidates(cache, name, rows, width, data, retriever, retriever_report, base, device, deadline)

    def inputs(name, rows, tokenizer, encoder):
        return prepare_sentences(folder / "sentences" / name, split_reviews(rows), tokenizer, encoder,
                                 device, deadline, reuse_from=parent / "sentences" / name)

    if mode == "FINAL":
        return final_v9(folder, report, data, data_dir, cache, retrieve, inputs, loader,
                        base, retriever, retriever_report, device, bf16, deadline, started)
    try:
        publish()
        before = time.monotonic()
        if mode != "VALIDATE":
            train_rows = [data["train"][i] for i in train]
            train_ranks = retrieve("train", train_rows, min(size, max(500, MINE_DEPTH)))[:, :MINE_DEPTH]
        if mode != "BENCHMARK":
            val_rows = [data["train"][i] for i in val]
            ranked_val = retrieve("validation", val_rows, min(size, 500))[:, :max(depths)]
        setup = {"retrieval_seconds": time.monotonic() - before}
        frozen_tokenizer, frozen = frozen_encoder(base, retriever, retriever_report, device)
        before = time.monotonic()
        products = semantic_products(cache, frozen_tokenizer, frozen, data, device)
        setup["product_preprocessing_seconds"] = time.monotonic() - before

        if mode == "BENCHMARK":
            sample_rows = train_rows[:min(16, len(train_rows))]
            sample_parts = split_reviews(sample_rows)
            sentence_count = lambda groups: sum(len(review) for row in groups for review in row)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                before = time.monotonic()
                features = prepare_sentences(Path(tmp), sample_parts, frozen_tokenizer, frozen, device, deadline)
                setup["sample_seconds"] = time.monotonic() - before
            setup.update(sample_sentences=sentence_count(sample_parts),
                         train_validation_sentences=sentence_count(split_reviews(data["train"])),
                         test_sentences=sentence_count(split_reviews(data["test"])),
                         source_sentence_shards={name: len(list((parent / "sentences" / name).glob("*.npy")))
                                                 for name in ("train", "validation")})
            _, retention = pack_groups(features, [products[i] for i in data["labels"][train[:len(features)]]],
                                       frozen_tokenizer, torch.device("cpu"), audit=True)
            del frozen
            if device.type == "cuda":
                torch.cuda.empty_cache()
            rates, estimate = benchmark_v9(data, train, val, train_ranks, features, products,
                                           setup, loader, base, device, bf16, deadline)
            report.update(benchmark=rates, estimate=estimate, benchmark_retention=retention_summary(retention))
            publish("benchmark_complete")
            return report

        if mode == "EXPERIMENT":
            proxy_items = ranked_val[proxy]
            proxy_rows = [val_rows[i] for i in proxy]
            validation = inputs("validation", val_rows, frozen_tokenizer, frozen)
            proxy_tokens = [validation[i] for i in proxy]
            del validation
            training = inputs("train", train_rows, frozen_tokenizer, frozen)
            pairs = folder / "proxy_pairs"
            pair_files(pairs, proxy_items, proxy_rows, data["item_ids"],
                       configuration={"fingerprint": key, "subset": "V6.3 validation proxy",
                                      "relevance_scores": "cross/proxy-epoch-N/ (one directory per epoch)"})
            dense_scores(pairs / "dense", proxy_items, proxy_rows, cache / "catalog.npy",
                         frozen_tokenizer, frozen, device, deadline)
            del frozen
            tokenizer, model = loader(base, device)
            schedule = optimizer_for(model, 2 * math.ceil(len(train) / 4))
            labels = data["labels"]
            train_epochs(labels[train], train_ranks, training, products, proxy_tokens, proxy_items,
                         labels[val][proxy], depths, tokenizer, model, device, bf16, report["benchmark"],
                         cross, key, report, deadline, publish, forward=forward, stage="V9.0",
                         optimizer_schedule=schedule)
            for record in report["epochs"]:
                record["training_complete_pairs_per_second"] = record["training_pairs_per_second"]
                record["training_bert_branch_pairs_per_second"] = 2 * record["training_pairs_per_second"]
                record["throughput"] = throughput(record["throughput"])
                record["head_mean_lr"] = record["learning_rate"]["mean_update"] * HEAD_LR / ENCODER_LR
                record["proxy_delta_vs_v63"] = {str(r["depth"]): r["Recall@10"] - PROXY_REFERENCE[r["depth"]]
                                               for r in record["results"] if r["method"] == "fusion"
                                               and r["depth"] in PROXY_REFERENCE}
            score = report["best_proxy_recall_at_10"]
            report["proxy_interpretation"] = ("underperforming" if score < .671875 else
                                               "marginal or uncertain" if score < .70 else
                                               "promising" if score <= .75 else "strong")
            report["paired_proxy"] = paired_proxy(parent, source, proxy_items, labels[val][proxy], depths, report)
            report["proxy_reference_fused_recall_at_10"] = PROXY_REFERENCE
            report["proxy_complete"] = True
            publish("proxy_complete")
            return report

        validation = inputs("validation", val_rows, frozen_tokenizer, frozen)
        pairs = folder / "validation_pairs"
        pair_files(pairs, ranked_val, val_rows, data["item_ids"],
                   configuration={"fingerprint": key, "epoch": report["best_epoch"], "subset": "full validation"})
        dense_scores(pairs / "dense", ranked_val, val_rows, cache / "catalog.npy",
                     frozen_tokenizer, frozen, device, deadline)
        del frozen
        tokenizer, model = loader(base, device)
        load_cross(cross, report, model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        scores, timing = score_cache(pairs / "relevance", validation, ranked_val, products, tokenizer,
                                     model, device, bf16, report["benchmark"]["inference_batch"], deadline,
                                     forward=forward)
        report["full_validation"] = compare_depths(ranked_val, scores, data["labels"][val], size, full_depths)
        report["full_validation_throughput"] = throughput(timing)
        report["full_validation_peak_cuda_bytes"] = (torch.cuda.max_memory_allocated(device)
                                                      if device.type == "cuda" else None)
        report["comparison"] = {str(row["depth"]): {**{name: value.get(row["depth"])
                                                       for name, value in REFERENCE.items()},
                                                   "V9.0": row["Recall@10"]}
                                for row in report["full_validation"] if row["method"] == "fusion"}
        samples = []
        gold = data["labels"][val]
        for start in tqdm(range(0, len(val), 32), desc="Unique token retention", unit="block"):
            auto_guard(deadline)
            block = validation[start:start + 32]
            _, counts = pack_groups(block, [products[i] for i in gold[start:start + len(block)]],
                                    tokenizer, torch.device("cpu"), audit=True)
            samples.extend(counts)
        report["validation_retention_gold_pairs"] = retention_summary(samples)
        publish("complete")
    except AutoBudgetReached:
        publish("budget_paused")
    except Exception as error:
        report["error_type"] = type(error).__name__
        publish("error")
        raise
    return report


def final_v9(folder, report, data, data_dir, cache, retrieve, inputs, loader, base, retriever,
             source, device, bf16, deadline, started):
    depth = settings.V9_FINAL_DEPTH
    test_hash = auto_digest(data_dir / "test_queries.json")[:16]
    output = folder / f"final-depth-{depth}" / test_hash
    name = f"test-{test_hash}"
    state = {"experiment_id": "V9.0", "mode": "FINAL", "depth": depth,
             "checkpoint": report["artifacts"]["checkpoint"]}
    try:
        candidates = retrieve(name, data["test"], min(len(data["documents"]), 500))[:, :depth]
        tokenizer, encoder = frozen_encoder(base, retriever, source, device)
        products = semantic_products(cache, tokenizer, encoder, data, device)
        reviews = inputs(name, data["test"], tokenizer, encoder)
        pair_files(output, candidates, data["test"], data["item_ids"],
                   configuration={"fingerprint": report["fingerprint"], "epoch": report["best_epoch"],
                                  "subset": name})
        dense_scores(output / "dense", candidates, data["test"], cache / "catalog.npy",
                     tokenizer, encoder, device, deadline)
        del encoder
        tokenizer, model = loader(base, device)
        load_cross(folder / "cross", report, model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        scores, timing = score_cache(output / "relevance", reviews, candidates, products, tokenizer,
                                     model, device, bf16, report["benchmark"]["inference_batch"], deadline,
                                     forward=forward)
        ranked = rerank(candidates, scores, "fusion")
        csv = output / settings.SUBMISSION_NAME
        write_submission(csv, data["test_ids"], ranked[:, :settings.TOP_K], data["item_ids"])
        state.update(status="complete", submission=str(csv), throughput=throughput(timing),
                     peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device)
                     if device.type == "cuda" else None)
    except AutoBudgetReached:
        state["status"] = "budget_paused"
    state["runtime_seconds"] = time.monotonic() - started
    write_json(output / "final.json", state)
    return state


def rerank_saved(folder, depth, cross_weight=.75):
    """CPU-only prefix and fusion sweep of a saved full-validation or test score bundle."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    candidates = np.load(folder / "candidates.npy", allow_pickle=False)
    if not 10 <= depth <= candidates.shape[1] or not 0 <= cross_weight <= 1:
        raise ValueError("Use a saved depth of at least 10 and a fusion weight from 0 to 1")
    if hashlib.sha256(candidates.astype("<i8").tobytes()).hexdigest() != manifest["candidate_sha256"]:
        raise ValueError("Candidate IDs do not match the saved manifest")
    output = []
    for start in range(0, len(candidates), 32):
        ids = candidates[start:start + 32, :depth]
        scores = np.load(folder / "relevance" / f"{start:06d}.npy", allow_pickle=False)
        if scores.shape != (len(ids), candidates.shape[1]) or not np.isfinite(scores).all():
            raise ValueError("Score block does not align with the saved candidates")
        order = np.argsort(-scores[:, :depth], axis=1, kind="stable")
        cross_ranks = np.argsort(order, axis=1) + 1
        fused = cross_weight / (20 + cross_ranks) + (1 - cross_weight) / (20 + np.arange(1, depth + 1))
        output.append(np.take_along_axis(ids, np.argsort(-fused, axis=1, kind="stable")[:, :10], axis=1))
    return np.vstack(output)


def smoke(output):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    started = time.monotonic()
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        words = "[PAD] [UNK] [CLS] [SEP] [MASK] sample fit useful product a b c d e ."
        vocab = path / "vocab.txt"
        vocab.write_text("\n".join(words.split()) + "\n")
        tokenizer = BertTokenizerFast(vocab_file=str(vocab))
        fit = [np.full(450, tokenizer.convert_tokens_to_ids(piece), dtype=np.int32) for piece in "abcde"]
        reviews = [[fit[i]] for i in range(5)]
        feature = (reviews, fit, np.arange(6), np.ones((5, 1), dtype=np.float32))
        metadata = tuple(np.full(n, tokenizer.convert_tokens_to_ids("product"), dtype=np.int32)
                         for n in (5, 300, 100, 20))
        products = [(metadata, np.ones(1, dtype=np.float32))] * 9
        tokens, audit = pack_groups([feature], products[:1], tokenizer, device, audit=True)
        assert tokens["input_ids"].shape == (2, LIMIT)
        assert [int((row == tokenizer.sep_token_id).sum()) for row in tokens["input_ids"]] == [4, 3]
        for i, group in enumerate(GROUPS):
            for j in range(5):
                assert bool((tokens["input_ids"][i] == int(fit[j][0])).any()) == (j in group)
        stats = audit[0]
        assert stats["v9_reviews_represented"] == 5 and stats["v9_group_a_tokens"] == LIMIT
        assert stats["v9_total_metadata_tokens"] == stats["v9_unique_metadata_tokens"] + stats["v9_duplicate_metadata_positions"]
        config = BertConfig(vocab_size=len(words.split()), hidden_size=16, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=32)
        model = HierarchicalReranker(BertModel(config, add_pooling_layer=False))
        optimizer, scheduler = optimizer_for(model, 4)
        gradients = []

        def capture(_module, _args, output):
            output.last_hidden_state.register_hook(lambda grad: gradients.append(grad.detach().abs().sum((1, 2))))

        hook = model.encoder.register_forward_hook(capture)
        pairs, _ = pack_groups([feature] * 9, products, tokenizer, device)
        logits = model(pairs)
        assert logits.shape == (9,)
        loss = torch.nn.functional.cross_entropy(logits.reshape(1, 9), torch.tensor([0]))
        loss.backward()
        hook.remove()
        assert len(gradients) == 1 and torch.all(gradients[0][:9] > 0) and torch.all(gradients[0][9:] > 0)
        assert model.score.weight.grad is not None and model.gate.weight.grad is not None
        assert torch.isfinite(loss) and len({id(p) for p in model.encoder.parameters()}) == len(list(model.encoder.parameters()))
        optimizer.step()
        scheduler.step()
        resume = path / "resume.pt"
        auto_checkpoint(resume, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "scheduler": scheduler.state_dict(), "epoch": 0, "step": 1})
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        restored = HierarchicalReranker(BertModel(config, add_pooling_layer=False))
        fresh, next_step = optimizer_for(restored, 4)
        restored.load_state_dict(saved["model"])
        fresh.load_state_dict(saved["optimizer"])
        next_step.load_state_dict(saved["scheduler"])
        torch.testing.assert_close(model.eval()(tokens), restored.eval()(tokens))
        assert next_step.last_epoch == scheduler.last_epoch and fresh.state
        resumed_loss = training_step([feature], np.arange(9).reshape(1, 9), products, tokenizer,
                                     restored, device, False, fresh, next_step, 1, forward=forward)
        assert next_step.last_epoch == scheduler.last_epoch + 1 and math.isfinite(resumed_loss)
    report = {"experiment_id": "V9.0", "mode": "SMOKE", "status": "complete", "synthetic_only": True,
              "encoder_calls_per_pair_batch": 1, "review_group_sizes": [3, 2],
              "scores_per_candidate": 1, "training_loss": float(loss.detach()), "resumed_loss": resumed_loss,
              "retention": retention_summary(audit), "runtime_seconds": time.monotonic() - started}
    write_json(output / "V9.0" / "smoke.json", report)
    return report
