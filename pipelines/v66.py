"""Continue the V6.3 cross-encoder for one epoch using archived V8.0 mining pools."""

from collections import Counter
import hashlib
import math
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch

from .automation import AutoBudgetReached, auto_digest
from .balanced import FIELDS
from .bert import bert_device
from .common import check_course_counts, load_data, settings, validation_split, write_json
from .diagnostics import MissingArtifact, candidate_matrix, gold_ranks, load_model_artifacts, read_json
from .ensemble_v9 import array, blocks, check_checkpoint, evaluate_grid, paired, rank_gold
from .semantic_reviews import SemanticForward, prepare_sentences, split_reviews
from .v6 import compare_depths, load_reranker
from .v51 import V5_SPLIT
from .v62 import benchmark, fingerprint, retrieval_cache, score_cache, train_epochs, training_step
from .v63 import final, frozen_encoder, load_cross, semantic_products
from .v9 import dense_scores, pair_files


V63 = "69c6632b070bd37c"
V8 = "ee9ea5647157b721"
MINING = "45536f0bddd5411a"
COUNTS = (6, 4, 1, 4)
NAMES = ("teacher", "dense", "bm25", "random")
PROXY_DEPTHS = (50, 100, 200)
FULL_DEPTHS = (50, 100, 150, 200)
REFERENCE = {
    "V6.2": {100: .60450, 200: .62525}, "V6.3": {100: .62850, 200: .65000},
    "V8.0": {100: .61900, 200: .64625}, "V9.0": {100: .63150, 200: .65825},
    "V6.3 + V8.0 exploratory": {100: .64050, 200: .67000},
}


def valid_ids(ids, rows, width, size):
    return (ids.shape == (rows, width) and ids.dtype.kind in "iu" and not np.any(ids < 0)
            and not np.any(ids >= size) and not np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0))


def mining_pools(root, identity, cache, teacher, source, labels, size, bf16):
    manifest = read_json(root / "manifest.json")
    required_fields = {"configuration", "dense_candidates", "teacher_scores", "bm25_candidates"}
    if not required_fields.issubset(manifest):
        raise MissingArtifact(f"{root}/manifest.json: missing {sorted(required_fields - manifest.keys())}")
    cfg = manifest["configuration"]
    expected = {"version": 1, "retrieval": identity, "teacher": auto_digest(teacher),
                "teacher_run": source["fingerprint"], "precision": bf16,
                "bm25": [settings.K1, settings.B, settings.EPSILON]}
    if (manifest.get("scope") != "training only; catalog row indices"
            or manifest.get("rows") != len(labels)
            or any(fingerprint(cfg.get(k)) != fingerprint(v) for k, v in expected.items())):
        raise MissingArtifact(f"{root}: mining cache identity or training scope does not match")
    depth = cfg.get("depth")
    if type(depth) is not int or depth < 16:
        raise MissingArtifact(f"{root}: at least 16 scored candidates per training query are required")
    dense = array(root / manifest["dense_candidates"])
    if not valid_ids(dense, len(labels), depth, size) or dense.dtype != np.int32:
        raise MissingArtifact(f"{root}: invalid training candidate matrix")
    digest = hashlib.sha256(dense.tobytes()).hexdigest()
    if digest != manifest.get("dense_sha256_int32") or manifest.get("teacher_scores") != f"teacher-scores-{digest[:16]}":
        raise MissingArtifact(f"{root}: teacher score directory does not bind to the dense training candidates")
    # The current retriever's ordered cache independently verifies query-row alignment.
    for path in cache.glob("train-*.npy"):
        suffix = path.stem.rsplit("-", 1)[-1]
        if suffix.isdigit() and int(suffix) >= depth:
            cached = array(path)
            if not valid_ids(cached, len(labels), int(suffix), size):
                raise MissingArtifact(f"{path}: invalid shared dense candidate cache")
            if not np.array_equal(cached[:, :depth], dense):
                raise MissingArtifact(f"{path}: mining candidate rows differ from current V5.1")
            break
    else:
        raise MissingArtifact(f"{cache}/train-*.npy: a shared shortlist of at least depth {depth} is required")
    scores = blocks(root / manifest["teacher_scores"], len(labels), depth)
    lexical_blocks = []
    for i in range(0, len(labels), 256):
        path = root / manifest["bm25_candidates"] / f"{i:06d}.npy"
        row = array(path)
        if not valid_ids(row, min(256, len(labels) - i), depth, size):
            raise MissingArtifact(f"{path}: malformed BM25 shard")
        lexical_blocks.append(row)
    lexical = np.vstack(lexical_blocks)
    if not valid_ids(lexical, len(labels), depth, size):
        raise MissingArtifact(f"{root}/bm25: missing, malformed, or duplicate BM25 candidates")
    return dense, scores, lexical


def sample_groups(dense, scores, bm25, labels, size, seed):
    """Take top rank, then spread samples across the eligible head of each hard pool."""
    teacher = np.take_along_axis(dense, np.argsort(-scores, axis=1, kind="stable"), axis=1)
    groups = np.empty((len(labels), 16), dtype=np.int64)
    groups[:, 0] = labels
    rng = np.random.default_rng(seed)
    counts, fallbacks, overlaps = Counter(), Counter(), Counter()
    ranks = {name: [] for name in NAMES[:3]}
    fallback_queries = 0
    for i, gold in enumerate(labels):
        pools = teacher[i], dense[i], bm25[i]
        heads = [set([int(x) for x in pool if x != gold][:count])
                 for pool, count in zip(pools, COUNTS)]
        for a, b in ((0, 1), (0, 2), (1, 2)):
            overlaps[f"{NAMES[a]}_{NAMES[b]}"] += len(heads[a] & heads[b])
        used = {int(gold)}
        col = 1
        did_fallback = False
        for j, (name, quota) in enumerate(zip(NAMES, COUNTS)):
            eligible = ([(r, int(x)) for r, x in enumerate(pools[j], 1) if int(x) not in used]
                        if j < len(pools) else [])
            if len(eligible) > quota:
                # Sample disjoint, ordered bands of the eligible list, keeping the top item.
                head = min(len(eligible), quota * 4)
                bands = np.array_split(np.arange(head), quota)
                eligible = [eligible[0]] + [eligible[int(rng.choice(band))] for band in bands[1:]]
            for rank, item in eligible[:quota]:
                groups[i, col] = item
                col += 1
                used.add(item)
                counts[name] += 1
                ranks[name].append(rank)
            missing = quota - min(len(eligible), quota)
            if missing and name != "random":
                fallbacks[name] += missing
                did_fallback = True
            for _ in range(missing):
                item = int(rng.integers(size))
                while item in used:
                    item = int(rng.integers(size))
                groups[i, col] = item
                col += 1
                used.add(item)
                counts["random"] += 1
        fallback_queries += did_fallback
    return groups, {
        "queries": len(labels), "requested_per_query": dict(zip(NAMES, COUNTS)),
        "selected": {name: counts[name] for name in NAMES}, "fallback_to_random": dict(fallbacks),
        "requested_random_total": len(labels) * COUNTS[-1],
        "fallback_random_total": sum(fallbacks.values()),
        "fallback_queries": fallback_queries, "fallback_query_fraction": fallback_queries / len(labels),
        "mean_effective_negatives": (groups.shape[1] - 1),
        "top_quota_overlap_total": dict(overlaps),
        "selected_rank_histograms": {name: dict(sorted(Counter(values).items())) for name, values in ranks.items()},
        "rank_policy": "Keep top eligible; sample disjoint rank bands within the first 4×quota eligible candidates",
    }


def optimizer_for(model, steps):
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6, foreach=False)
    warm = max(1, round(.05 * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warm, max(0, (steps - step) / max(1, steps - warm))))
    return optimizer, scheduler


def evaluate(candidates, scores, v63, v8, labels, ids, depths, size):
    own = compare_depths(candidates, scores, labels, size, depths)
    baseline = compare_depths(candidates, v63, labels, size, depths)
    overlaps = []
    for depth in depths:
        prefix = candidates[:, :depth]
        for fused in (False, True):
            a, b = [rank_gold(prefix, x[:, :depth], labels, fused) for x in (v63, scores)]
            overlaps.append({"depth": depth, "dense_fusion": fused, **paired(a, b)})
    kwargs = dict(depths=depths, previous={})
    old, split = evaluate_grid(candidates, v63, v8, labels, ids, model_names=("V6.3", "V8.0"), **kwargs)
    new, other = evaluate_grid(candidates, scores, v8, labels, ids, model_names=("V6.6", "V8.0"), **kwargs)
    assert split == other
    ensemble = {}
    for depth, new_rows in new.items():
        old_rows = old[depth]
        # Select a genuine mixed model on each tuning half, using the same grid and split.
        before, after = [entry["mixed_selected_on_selection"] for entry in (old_rows, new_rows)]
        matched = next(row for row in old_rows["exploratory_grid"]
                       if row["method"] == after["method"] and row["dense_fusion"] == after["dense_fusion"]
                       and row["V8.0_weight"] == after["V8.0_weight"])
        ensemble[depth] = {
            "V6.3_plus_V8.0_selected": before, "V6.6_plus_V8.0_selected": after,
            "V6.3_plus_V8.0_at_V6.6_settings": matched,
            "held_out_delta_independently_selected": after["held_out"]["Recall@10"] - before["held_out"]["Recall@10"],
            "held_out_delta_identical_fusion": after["held_out"]["Recall@10"] - matched["held_out"]["Recall@10"],
            "V6.3_plus_V8.0_exploratory_max": old_rows["exploratory_grid"][0],
            "V6.6_plus_V8.0_exploratory_max": new_rows["exploratory_grid"][0],
        }
    return {"V6.6": own, "V6.3_same_queries": baseline, "paired_V63_then_V66": overlaps,
            "ensemble": ensemble, "ensemble_partition": split}


def run_v66(data_dir, output, mode, checkpoint, device_setting, *, verify_course_sizes=True):
    if mode == "SMOKE":
        return smoke(output)
    if mode not in {"BENCHMARK", "EXPERIMENT", "VALIDATE", "FINAL"}:
        raise ValueError("V6.6 supports SMOKE, BENCHMARK, EXPERIMENT, VALIDATE, and FINAL")
    if mode == "EXPERIMENT" and not settings.V66_ALLOW_TRAINING:
        raise ValueError("Review BENCHMARK and enable V66_ALLOW_TRAINING before EXPERIMENT")
    if mode == "VALIDATE" and not settings.V66_ALLOW_FULL_VALIDATION:
        raise ValueError("Review the proxy and enable V66_ALLOW_FULL_VALIDATION before VALIDATE")
    if mode == "FINAL" and settings.V66_FINAL_DEPTH not in FULL_DEPTHS:
        raise ValueError("V66_FINAL_DEPTH must be 50, 100, 150, or 200")
    started = time.monotonic()
    device = bert_device(device_setting)
    bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if verify_course_sizes and not bf16:
        raise ValueError("Use the original CUDA BF16 environment for V6.6")
    if (settings.V6_TRAIN_BATCH != 4 or settings.V6_SCORE_BATCH <= 0 or settings.V6_RECOVERY_STEPS <= 0
            or settings.V66_BUDGET_MINUTES <= 0 or tuple(settings.FIELDS) != FIELDS):
        raise ValueError("Match the original field order and batch size 4 with positive budget and recovery settings")
    deadline = started + settings.V66_BUDGET_MINUTES * 60
    base = Path(checkpoint).expanduser().resolve()
    parent = output / "V6.3" / V63
    v8_parent = output / "V8.0" / V8
    source = read_json(parent / "report.json")
    v8 = read_json(v8_parent / "report.json") if mode != "FINAL" else None
    if (source["status"] != "complete" or source["best_epoch"] != 2
            or source["v7"]["selection"]["generator"] != "V5.1"
            or source["configuration"]["prefix_fraction"] != .25):
        raise ValueError("V6.6 requires the completed V6.3 epoch-2 Balanced-512 run")
    teacher = check_checkpoint(parent, source)
    mines = output / "hard_negative_mining" / MINING
    retriever = Path(settings.V6_RETRIEVER).expanduser()
    retriever_report = read_json(retriever.parent / "report.json")
    data = load_data(data_dir, include_product_fields=True)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, val, split = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if (split != source["split_id"] or (v8 is not None and split != v8["split_id"]) or (verify_course_sizes and
            (split != V5_SPLIT or settings.SEED != 42 or (len(train), len(val)) != (16000, 4000)))):
        raise ValueError("V6.6 needs the original 16,000/4,000 split and seed")
    identity, cache = retrieval_cache(data_dir, output, base, retriever, split, device)
    if fingerprint({"retrieval": identity, "configuration": source["configuration"]}) != source["fingerprint"]:
        raise ValueError("Match the source retrieval environment and source data")
    proxy = np.sort(np.random.default_rng(settings.SEED).choice(len(val), min(1024, len(val)), replace=False))
    config = {"version": 1, "mining": MINING, "teacher": auto_digest(teacher), "source_run": source["fingerprint"],
              "counts": dict(zip(NAMES, COUNTS)), "epoch": 3, "lr_peak": 5e-6, "warmup_fraction": .05,
              "score_batch": settings.V6_SCORE_BATCH, "effective_query_batch": 4, "bf16": bf16,
              "proxy_hash": hashlib.sha256(proxy.astype("<i8").tobytes()).hexdigest(), "seed": settings.SEED}
    key = fingerprint({"retrieval": identity, "configuration": config})
    folder = output / "V6.6" / key[:16]
    cross, path = folder / "cross", folder / "report.json"
    report = read_json(path) if path.is_file() else {
        "experiment_id": "V6.6", "configuration": config, "fingerprint": key, "split_id": split,
        "epochs": [], "training_seconds": 0., "artifacts": {"report": str(path), "resume": str(cross / "resume.pt")},
    }
    if mode == "FINAL":
        if (not report.get("proxy_complete") or report.get("fingerprint") != key
                or report.get("split_id") != split or report.get("best_epoch") != config["epoch"]):
            raise ValueError("Complete the matching V6.6 EXPERIMENT before FINAL")
        if report.get("benchmark", {}).get("inference_batch", 0) < 1:
            raise ValueError("The V6.6 experiment report is missing its inference batch size")
        check_checkpoint(folder, report)
        inference_report = {**report, "v7": {"selection": {"generator": "V5.1"}},
                            "benchmark": {"v63": report["benchmark"]}}
        return final(folder, inference_report, data, data_dir, cache, base, retriever, retriever_report,
                     device, bf16, min(500, len(data["documents"])), settings.V66_FINAL_DEPTH,
                     SemanticForward(.25), deadline, started, parent_folder=parent, save_pair_scores=True)
    if mode == "BENCHMARK" and "estimate" in report:
        return report
    if mode != "BENCHMARK" and "estimate" not in report:
        raise ValueError("Complete BENCHMARK before V6.6 training")
    if mode == "EXPERIMENT" and report.get("proxy_complete"):
        return report
    if mode == "VALIDATE" and not report.get("proxy_complete"):
        raise ValueError("Complete EXPERIMENT and review the proxy results first")
    if mode == "VALIDATE" and report.get("status") == "complete":
        return report

    prior = report.get("runtime_seconds", 0.)

    def publish(status="running"):
        report.update(status=status, mode=mode, runtime_seconds=prior + time.monotonic() - started)
        write_json(path, report)
        write_json(output / "V6.6" / "latest.json", {"status": status, "report": str(path)})

    def loader(base, device):
        tokenizer, model = load_reranker(base, device)
        load_cross(parent / "cross", source, model)
        return tokenizer, model

    forward = SemanticForward(.25)
    size = len(data["documents"])
    labels = data["labels"]
    try:
        publish()
        print("V6.6 verifying cached training pools and validation baselines.", flush=True)
        if size < 200:
            raise MissingArtifact("V6.6 requires at least 200 catalog items")
        if mode != "VALIDATE":
            dense, teacher_scores, lexical = mining_pools(
                mines, identity, cache, teacher, source, labels[train], size, bf16)
            groups, stats = sample_groups(dense, teacher_scores, lexical, labels[train], size, settings.SEED + 102)
            pool_digests = {name: hashlib.sha256(values.tobytes()).hexdigest() for name, values in
                            (("dense", dense), ("teacher", teacher_scores), ("bm25", lexical))}
            previous_digests = report.get("mining_audit", {}).get("pool_digests")
            if previous_digests is not None and previous_digests != pool_digests:
                raise MissingArtifact("Mining arrays changed since the benchmark; restore the audited cache")
            report["mining_audit"] = {"status": "verified", "path": str(mines), "scored_depth": dense.shape[1],
                                      "pool_digests": pool_digests, "teacher_inference_pairs": 0,
                                      "negative_sampling": stats}
        sources = {"V6.3": (parent, source), "V8.0": (v8_parent, v8)}
        archived = [load_model_artifacts(name, sources, output, labels[val], size, split,
                                        {"catalog": identity["catalog"], "labels": identity["labels"]})
                    for name in sources]
        _, ranks = candidate_matrix(cache, len(val), size)
        ranks = ranks[:, :200]
        if not all(np.array_equal(item["ranks"][:, :200], ranks) for item in archived):
            raise MissingArtifact("V6.3 and V8.0 baseline scores use incompatible candidate order")
        baseline63, baseline8 = [item["scores"] for item in archived]
        report.pop("blocker", None)
        report.pop("recovery_estimate", None)
        tokenizer, encoder = frozen_encoder(base, retriever, retriever_report, device)
        begin = time.monotonic()
        products = semantic_products(cache, tokenizer, encoder, data, device)
        product_seconds = time.monotonic() - begin

        def features(name, records):
            return prepare_sentences(folder / "sentences" / name, split_reviews(records), tokenizer, encoder,
                                     device, deadline, reuse_from=parent / "sentences" / name)

        if mode == "BENCHMARK":
            n = min(16, len(train))
            sample = [data["train"][i] for i in train[:n]]
            parts = split_reviews(sample)
            begin = time.monotonic()
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                sampled = prepare_sentences(Path(temp), parts, tokenizer, encoder, device, deadline)
            sentence_seconds = time.monotonic() - begin
            hidden_size = encoder.config.hidden_size
            del encoder
            if device.type == "cuda":
                torch.cuda.empty_cache()
            n_train = min(4, n)
            rates = benchmark(base, device, bf16, sampled[:n_train], groups[:n_train], products,
                              sampled[:8], dense[:8], deadline, forward=forward, warmup=True,
                              model_loader=loader, diagnose=True)
            t = len(train) * 16 / rates["training_pairs_per_second"]
            proxy_t = len(proxy) * 200 / rates["inference_pairs_per_second"]
            full_t = len(val) * 200 / rates["inference_pairs_per_second"]
            sentences = sum(len(review) for row in split_reviews(data["train"]) for review in row)
            count = sum(len(review) for row in parts for review in row)
            storage = teacher.stat().st_size * 8 + (len(val) + len(proxy)) * 200 * 16
            estimate = {"training_seconds": t, "proxy_seconds": proxy_t, "full_validation_seconds": full_t,
                        "product_preprocessing_sample_seconds": product_seconds,
                        "through_full_validation_cached_seconds": t + proxy_t + full_t + 2 * product_seconds,
                        "sentence_cold_seconds": sentence_seconds * sentences / max(1, count),
                        "peak_additional_disk_bytes_with_sentence_cache": storage,
                        "extra_disk_bytes_if_all_sentence_shards_missing": sentences * hidden_size * 2,
                        "free_storage_bytes": shutil.disk_usage(folder).free}
            estimate["warnings"] = []
            if estimate["through_full_validation_cached_seconds"] > 2.75 * 3600:
                estimate["warnings"].append("Cached scoring and training estimate exceeds the 2.5-hour target by over 10%.")
            if storage > estimate["free_storage_bytes"]:
                estimate["warnings"].append("Estimated peak storage exceeds available disk space.")
            report.update(benchmark=rates, estimate=estimate)
            publish("benchmark_complete")
            return report

        if mode == "EXPERIMENT":
            training = features("train", [data["train"][i] for i in train]) if not report["epochs"] else None
        validation = features("validation", [data["train"][i] for i in val])
        rows = proxy if mode == "EXPERIMENT" else np.arange(len(val))
        records = [data["train"][i] for i in val[rows]]
        candidates = ranks[rows]
        pairs = folder / ("proxy_pairs" if mode == "EXPERIMENT" else "validation_pairs")
        pair_files(pairs, candidates, records, data["item_ids"],
                   configuration={"fingerprint": key, "epoch": 3, "subset":
                                  "validation proxy" if mode == "EXPERIMENT" else "full validation",
                                  "relevance_scores": ("../cross/proxy-epoch-3/ (32 rows per shard)"
                                                       if mode == "EXPERIMENT" else
                                                       "relevance/ (32 rows per shard)")})
        dense_scores(pairs / "dense", candidates, records, cache / "catalog.npy",
                     tokenizer, encoder, device, deadline)
        del encoder
        tokenizer, model = loader(base, device)
        features_now = [validation[i] for i in rows]
        runtime = report["benchmark"]
        if mode == "EXPERIMENT":
            if training is not None:
                schedule = optimizer_for(model, math.ceil(len(train) / 4))
                train_epochs(labels[train], dense, training, products, features_now, candidates,
                             labels[val][rows], PROXY_DEPTHS, tokenizer, model, device, bf16, runtime,
                             cross, key, report, deadline, publish, forward=forward, stage="V6.6",
                             start_epoch=2, optimizer_schedule=schedule, build_groups=lambda _: groups, epochs=1)
            scores = blocks(cross / "proxy-epoch-3", len(rows), 200)
            del model
        else:
            load_cross(cross, report, model)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            scores, timing = score_cache(pairs / "relevance", features_now, candidates, products,
                                         tokenizer, model, device, bf16, runtime["inference_batch"], deadline,
                                         forward=forward)
            report["full_validation_throughput"] = timing
            report["full_validation_peak_cuda_bytes"] = (torch.cuda.max_memory_allocated(device)
                                                         if device.type == "cuda" else None)
            del model
        depths = PROXY_DEPTHS if mode == "EXPERIMENT" else FULL_DEPTHS
        result = evaluate(candidates, scores, baseline63[rows], baseline8[rows], labels[val][rows],
                          [r["query_id"] for r in records], depths, size)
        if mode == "EXPERIMENT":
            report.update(proxy_complete=True, proxy_validation=result)
            publish("proxy_complete")
        else:
            report["full_validation"] = result
            report["comparison"] = {
                str(r["depth"]): {"V6.6": r["Recall@10"], **{name: values[r["depth"]]
                                  for name, values in REFERENCE.items() if r["depth"] in values}}
                for r in result["V6.6"] if r["method"] == "fusion"
            }
            publish("complete")
    except MissingArtifact as error:
        rate = v8.get("estimate", {}).get("teacher_pairs_per_second") or 274.84
        report["blocker"] = str(error)
        report["recovery_estimate"] = {
            "teacher_full_recovery_scoring_seconds_at_depth_50": len(train) * 50 / rate,
            "BM25_recovery_seconds_estimate": v8.get("estimate", {}).get("stages_seconds", {}).get("bm25_if_uncached"),
            "note": "Restore matching artifacts first. No recovery inference or retrieval was started.",
        }
        publish("blocked")
    except AutoBudgetReached:
        publish("budget_paused")
    except Exception as error:
        report["error_type"] = type(error).__name__
        publish("error")
        raise
    return report


def smoke(output):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    from .v3 import BertReranker

    size = 24
    labels = np.array([0, 1, 2, 3])
    dense = np.tile(np.arange(20), (4, 1))
    scores = np.tile(np.arange(20, 0, -1), (4, 1))
    lexical = np.tile(np.arange(4, 24), (4, 1))
    groups, stats = sample_groups(dense, scores, lexical, labels, size, 42)
    assert all(len(set(row)) == 16 for row in groups)
    assert np.array_equal(groups[:, 0], labels)
    assert np.array_equal(groups, sample_groups(dense, scores, lexical, labels, size, 42)[0])
    assert stats["requested_per_query"] == {"teacher": 6, "dense": 4, "bm25": 1, "random": 4}
    assert stats["selected"] == {"teacher": 24, "dense": 16, "bm25": 4, "random": 16}
    assert stats["fallback_random_total"] == 0
    sparse_inputs = (dense[:, :5], scores[:, :5], lexical[:, :1], labels, size, 42)
    fallback_groups, fallbacks = sample_groups(*sparse_inputs)
    assert fallbacks["fallback_queries"] == 4 and fallbacks["fallback_random_total"] > 0
    assert fallbacks["selected"]["random"] == 16 + fallbacks["fallback_random_total"]
    assert np.array_equal(fallback_groups[:, 0], labels)
    assert all(len(set(row)) == 16 for row in fallback_groups)
    assert np.array_equal(fallback_groups, sample_groups(*sparse_inputs)[0])
    torch.manual_seed(42)
    config = BertConfig(vocab_size=16, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
    model = BertReranker(BertModel(config, add_pooling_layer=False))
    import copy

    other = copy.deepcopy(model)
    with tempfile.TemporaryDirectory() as temp:
        vocab = Path(temp) / "vocab.txt"
        vocab.write_text("\n".join("[PAD] [UNK] [CLS] [SEP] [MASK] a b c d e f g h i j k".split()) + "\n")
        token = BertTokenizerFast(vocab_file=str(vocab))
        ids = np.array([5, 6, 7, 8, 9], dtype=np.int32)
        feature = ([[ids]] * 5, [ids] * 5, np.arange(6), np.ones((5, 1), dtype=np.float32))
        data = [((np.array([5 + i % 11]), np.array([5 + i // 11]), np.array([], dtype=int),
                  np.array([], dtype=int)), np.ones(1, dtype=np.float32)) for i in range(size)]
        optimizer, schedule = optimizer_for(model, 1)
        cpu = torch.device("cpu")
        dense_loss = training_step([feature] * 4, groups, data, token, model, cpu, False, optimizer, schedule,
                                   4, forward=SemanticForward(.25))
        opt, sched = optimizer_for(other, 1)
        micro_loss = training_step([feature] * 4, groups, data, token, other, cpu, False, opt, sched,
                                   1, forward=SemanticForward(.25))
        assert math.isclose(dense_loss, micro_loss, abs_tol=1e-6)
        for a, b in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)
    result = {"experiment_id": "V6.6", "mode": "SMOKE", "status": "complete", "synthetic_only": True,
              "candidates_per_group": 16, "loss": dense_loss, "microbatch_loss": micro_loss,
              "gradient_parity": True, "sampling": stats}
    write_json(output / "V6.6" / "smoke.json", result)
    return result
