"""Orchestrate V5.1 shortlist generation, V7 refinement and V6.3 reranking."""

import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import v7
from .automation import AutoBudgetReached, auto_cache_array, auto_digest, auto_guard
from .balanced import FIELDS, tokenize_products
from .bert import bert_device, encode_bert, load_offline_bert
from .common import check_course_counts, load_data, settings, validation_split, write_json, write_submission
from .semantic_reviews import MAX_TOKENS, SemanticForward, prepare_sentences, select_tokens, split_reviews
from .v5 import v5_optimizer
from .v51 import V5_SPLIT
from .v6 import choose_negatives, compare_depths, load_reranker, rerank
from .v62 import (
    DEPTHS, benchmark, fingerprint, frozen_candidates, matching_v61_metrics, retrieval_cache,
    score_cache, train_epochs, training_step, v61_report,
)


REFERENCE = {100: .60450, 200: .62525}


def frozen_encoder(base, retriever, source, device):
    _, tokenizer, model = load_offline_bert(base, device)
    saved = torch.load(retriever, weights_only=True, map_location="cpu")
    if saved["fingerprint"] != source["fingerprint"] or saved["epoch"] != source["best_epoch"]:
        raise ValueError("V5.1 checkpoint does not match its report")
    model.load_state_dict(saved["model"])
    return tokenizer, model.eval().requires_grad_(False)


def late_encoder(base, retriever, source, device, dimension):
    torch.manual_seed(settings.SEED)
    tokenizer, backbone = frozen_encoder(base, retriever, source, device)
    return tokenizer, v7.LateInteraction(backbone.requires_grad_(True), dimension).to(device)


def semantic_products(folder, tokenizer, encoder, data, device):
    vectors = auto_cache_array(
        folder / "catalog.npy",
        lambda: encode_bert(data["documents"], tokenizer, encoder, device, "Frozen V5.1 products"),
        lambda a: a.shape == (len(data["documents"]), encoder.config.hidden_size) and a.dtype == np.float32
        and np.isfinite(a).all(),
    )
    return list(zip(tokenize_products(tokenizer, data["product_fields"]), vectors))


def warmup_benchmarks(folder, train, val, val_ranks, train_ranks, data, labels, base,
                      retriever, source, device, bf16, dimension, cache, forward, deadline):
    """Run preflight samples on both architectures before either full training run."""
    rng = np.random.default_rng(settings.SEED)
    train_sample = rng.choice(len(train), min(24, len(train)), replace=False)
    val_sample = rng.choice(len(val), min(8, len(val)), replace=False)
    batch = min(settings.V6_TRAIN_BATCH, len(train_sample))
    training_groups = v7.groups_for(train_ranks[train_sample[:batch]], labels[train_sample[:batch]],
                                    len(data["documents"]), settings.SEED)
    inference_items = val_ranks[val_sample, :50]
    train_parts = split_reviews([train[i] for i in train_sample])
    val_parts = split_reviews([val[i] for i in val_sample])
    tokenizer, encoder = frozen_encoder(base, retriever, source, device)
    products = semantic_products(cache, tokenizer, encoder, data, device)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        start = time.monotonic()
        train_sem = prepare_sentences(tmp / "sentences-train", train_parts, tokenizer, encoder, device, deadline)
        val_sem = prepare_sentences(tmp / "sentences-val", val_parts, tokenizer, encoder, device, deadline)
        sentence_count = sum(len(r) for row in train_parts + val_parts for r in row)
        sentence_rate = sentence_count / max(time.monotonic() - start, .001)
        del encoder
        example_rows = [val_sem[i] for i in range(len(val_sem)) for _ in range(inference_items.shape[1])]
        example_items = [products[i] for i in inference_items.ravel()]
        start = time.monotonic()
        for i in range(0, len(example_rows), settings.V6_SCORE_BATCH):
            forward.collate(example_rows[i:i + settings.V6_SCORE_BATCH], example_items[i:i + settings.V6_SCORE_BATCH],
                            tokenizer, torch.device("cpu"))
        selection_rate = len(example_items) / max(time.monotonic() - start, .001)
        cross_groups = np.column_stack((labels[train_sample[:batch]], choose_negatives(
            train_ranks[train_sample[:batch]], labels[train_sample[:batch]], settings.SEED)))
        cross = benchmark(base, device, bf16, train_sem[:batch], cross_groups, products, val_sem,
                          inference_items, deadline, forward=forward, warmup=True)
        tokenizer, model = late_encoder(base, retriever, source, device, dimension)
        queries = v7.query_ids(tokenizer, [train[i] for i in train_sample[:batch]])
        late = v7.benchmark(tmp / "index", model, tokenizer, queries,
                            v7.product_ids(tokenizer, data["documents"]), training_groups,
                            train_ranks[train_sample[:batch]], device, bf16, deadline)
    return {"warmup": "Discarded warm-up updates before timing model training and scoring",
            "v7": late, "v63": cross, "sentence_vectors_per_second": sentence_rate,
            "semantic_selection_pairs_per_second": selection_rate}


def estimates(bench, train_count, val_count, catalog_count, proxy_count, test_count, width,
              sentence_count, final_depth, hidden_size):
    late, cross = bench["v7"], bench["v63"]
    cross_rate = cross["inference_pairs_per_second"]
    v7_eval = (2 * val_count + train_count) * width
    seconds = {
        "v7_training": 2 * train_count * 9 / late["training_pairs_per_second"],
        "v7_indexing": 2 * catalog_count / late["index_products_per_second"],
        "v7_maxsim_if_selected": v7_eval / late["scoring_pairs_per_second"],
        "sentence_cache": sentence_count / max(1., bench["sentence_vectors_per_second"]),
        "v63_training": 2 * train_count * 9 / cross["training_pairs_per_second"],
        "v63_validation": (2 * proxy_count + val_count) * min(width, 200) / cross_rate,
    }
    final = test_count * min(width, final_depth) / cross_rate
    final += test_count * width / late["scoring_pairs_per_second"]
    test_sentences = round(test_count * sentence_count / (train_count + val_count))
    return {"experiment_seconds": sum(seconds.values()), "stages_seconds": seconds,
            "final_sentence_cache_seconds": test_sentences / max(1., bench["sentence_vectors_per_second"]),
            "final_sentence_cache_bytes": test_sentences * hidden_size * 2,
            "final_seconds_excluding_sentence_cache": final,
            "disk_bytes": (2 * late["index_bytes_per_epoch"] + sentence_count * hidden_size * 2
                           + (train_count + val_count + test_count) * width * 16 + 12 * 1024**3)}


def run_v63(data_dir, output_dir, mode, checkpoint, device_setting, *, verify_course_sizes=True, frozen_only=False):
    if mode not in {"SMOKE", "EXPERIMENT", "FINAL"}:
        raise ValueError("Choose SMOKE, EXPERIMENT, or FINAL for V6.3")
    device = bert_device(device_setting)
    bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    base = Path(checkpoint).expanduser().resolve()
    dimension, fraction = settings.V7_DIMENSION, settings.V63_PREFIX_FRACTION
    depth = settings.V63_FINAL_DEPTH
    if not 1 <= dimension <= 768 or not 0 <= fraction <= 1 or depth not in DEPTHS:
        raise ValueError("Invalid V7 projection dimension, V6.3 prefix fraction, or FINAL depth")
    if mode == "SMOKE":
        return smoke(output_dir, base, device, bf16, dimension, fraction)
    started = time.monotonic()
    limit = settings.V63_BUDGET_MINUTES
    if min(limit, settings.V6_TRAIN_BATCH, settings.V6_SCORE_BATCH, settings.V6_RECOVERY_STEPS) <= 0:
        raise ValueError("V6.3 requires positive runtime budget, batch sizes, and recovery interval")
    if tuple(settings.FIELDS) != FIELDS:
        raise ValueError("V6.3 requires product fields in title, features, description, store order")
    deadline = started + 60 * limit
    retriever = Path(settings.V6_RETRIEVER).expanduser()
    data = load_data(data_dir, include_product_fields=True)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train_rows, val_rows, split = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if verify_course_sizes and (split != V5_SPLIT or settings.SEED != 42 or
                                (len(train_rows), len(val_rows)) != (16000, 4000)):
        raise ValueError("V6.3 requires the original 16,000/4,000 split and seed 42")
    source = json.loads((retriever.parent / "report.json").read_text())
    if (source.get("status") != "complete" or source["split_id"] != split or
        source["configuration"]["max_tokens"] != settings.BERT_MAX_LENGTH or
        source["configuration"]["base_checkpoint"] != base.name):
        raise ValueError("V5.1 checkpoint report is incompatible")
    previous = (v61_report(output_dir, split, required=verify_course_sizes)
                if mode != "FINAL" and not frozen_only else {})
    proxy = np.sort(np.random.default_rng(settings.SEED).choice(
        len(val_rows), min(256, len(val_rows)), replace=False))
    proxy_hash = hashlib.sha256(proxy.astype("<i8").tobytes()).hexdigest()
    if previous and previous["proxy"]["query_hash"] != proxy_hash:
        raise ValueError("V6.3 could not reproduce the original 256-query proxy")
    identity, cache = retrieval_cache(data_dir, output_dir, base, retriever, split, device)
    configuration = dict(version=1, dimension=dimension, v7_query_length=v7.QUERY_LENGTH,
                         v7_product_length=v7.PRODUCT_LENGTH, initial_depth=v7.DEPTH,
                         cross_length=MAX_TOKENS, cross_depths=DEPTHS, prefix_fraction=fraction,
                         proxy_hash=proxy_hash, bf16=bf16, effective_query_batch=settings.V6_TRAIN_BATCH,
                         score_batch=settings.V6_SCORE_BATCH, epochs_per_stage=2,
                         learning_rate=2e-5, v7_negatives="4 V5.1 hard + 4 random",
                         v63_negatives="8 selected-generator rank-band hard",
                         fusion="0.75 cross / 0.25 retrieval RRF, offset 20")
    if frozen_only:
        configuration["frozen_only"] = True
    key = fingerprint({"retrieval": identity, "configuration": configuration})
    folder = output_dir / "V6.3" / key[:16]
    path = folder / "report.json"
    if path.is_file():
        report = json.loads(path.read_text())
    else:
        report = dict(experiment_id="V6.3", mode=mode, fingerprint=key, split_id=split,
                      configuration=configuration, v7={"epochs": []}, epochs=[], training_seconds=0.,
                      artifacts={"report": str(path), "retriever": str(retriever), "retrieval_cache": str(cache)})
    size = len(data["documents"])
    width = min(v7.DEPTH, size)
    if width < 10:
        raise ValueError("V6.3 requires at least ten catalog products")
    forward = SemanticForward(fraction)
    if mode == "FINAL":
        if report.get("status") != "complete" or report["fingerprint"] != key:
            raise ValueError("Complete the matching V6.3 EXPERIMENT before FINAL")
        return final(folder, report, data, data_dir, cache, base, retriever, source, device, bf16,
                     width, depth, forward, deadline, started, incremental=True)
    if report.get("status") == "complete":
        return report
    elapsed = report.get("runtime_seconds", 0.)

    def publish(status="running"):
        report.update(status=status, runtime_seconds=elapsed + time.monotonic() - started)
        write_json(path, report)
        write_json(output_dir / "V6.3" / "latest.json", {"status": status, "report": str(path)})

    try:
        publish()
        train, val = ([data["train"][i] for i in rows] for rows in (train_rows, val_rows))
        labels, gold = data["labels"][train_rows], data["labels"][val_rows]
        train_ranks = frozen_candidates(cache, "train", train, width, data, retriever, source, base, device, deadline)
        val_ranks = frozen_candidates(cache, "validation", val, width, data, retriever, source, base, device, deadline)
        train_parts, val_parts = split_reviews(train), split_reviews(val)
        if "benchmark" not in report:
            report["benchmark"] = warmup_benchmarks(
                folder, train, val, val_ranks, train_ranks, data, labels, base,
                retriever, source, device, bf16, dimension, cache, forward, deadline)
        bench = report["benchmark"]
        sample = sum(len(r) for row in train_parts + val_parts for r in row)
        hidden_size = json.loads((base / "config.json").read_text())["hidden_size"]
        report["estimate"] = estimates(bench, len(train), len(val), size, len(proxy), len(data["test"]),
                                       width, sample, depth, hidden_size)
        estimate = report["estimate"]
        free = shutil.disk_usage(folder).free
        existing = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
        problems = []
        if estimate["disk_bytes"] > free + existing:
            problems.append("Estimated experiment disk usage exceeds available storage.")
        if estimate["experiment_seconds"] > 3600 * settings.V7_MAX_ESTIMATED_HOURS:
            problems.append("Estimated experiment runtime exceeds V7_MAX_ESTIMATED_HOURS.")
        report["preflight_problems"] = problems
        print(f"V6.3 preflight: {json.dumps(estimate)}", flush=True)
        if problems or settings.V7_BENCHMARK_ONLY:
            print(f"Preflight stopped before full training. {problems}", flush=True)
            publish("preflight_blocked" if problems else "benchmark_complete")
            return report
        publish()
        report["v51_candidate_recall"] = v7.coverage(val_ranks, gold)
        report["v51_recall_at_10"] = float((val_ranks[:, :10] == gold[:, None]).any(axis=1).mean())
        work = folder / "V7"
        v7_report = report["v7"]
        if frozen_only and "selection" not in v7_report:
            v7_report["selection"] = {"generator": "V5.1",
                                      "criterion": "Fixed historical final configuration"}
            publish()
        if "selection" not in v7_report:
            tokenizer, model = late_encoder(base, retriever, source, device, dimension)
            product_ids = v7.product_ids(tokenizer, data["documents"])
            v7.fit(work, v7_report, publish, model, tokenizer, v7.query_ids(tokenizer, train),
                   v7.query_ids(tokenizer, val), product_ids, train_ranks, val_ranks,
                   labels, gold, device, bf16, deadline, bench["v7"])
            del model, product_ids
            ceiling = report["v51_candidate_recall"]["Recall@500"]
            for epoch in v7_report["epochs"]:
                if epoch["metrics"]["Recall@500"] == ceiling:
                    continue
                print(f"Rechecking V7 epoch {epoch['epoch']} shortlist using its saved weights.", flush=True)
                repaired = refined(folder, {"best": epoch}, "validation", val, val_ranks, data,
                                   base, retriever, source, device, bf16, deadline, bench["v7"])
                metrics = v7.coverage(repaired, gold)
                if metrics["Recall@500"] != ceiling:
                    raise RuntimeError("V7 validation did not preserve the V5.1 shortlist")
                epoch.setdefault("metrics_before_shortlist_recheck", epoch["metrics"])
                epoch["metrics"] = metrics
                publish()
            best = max(v7_report["epochs"], key=lambda e: v7.quality(e["metrics"]))
            selected = "V7" if v7.quality(best["metrics"]) > v7.quality(report["v51_candidate_recall"]) else "V5.1"
            v7_report["selection"] = {"generator": selected, "best": best,
                                     "criterion": "Recall@100, then Recall@200; full ties keep V5.1"}
            publish()
        selection = v7_report["selection"]
        report["candidate_generator"] = selection["generator"]
        if selection["generator"] == "V7":
            train_ranks = refined(folder, selection, "train", train, train_ranks, data, base,
                                  retriever, source, device, bf16, deadline, bench["v7"])
            val_ranks = refined(folder, selection, "validation", val, val_ranks, data, base,
                                retriever, source, device, bf16, deadline, bench["v7"])
        report["selected_candidate_recall"] = v7.coverage(val_ranks, gold)
        del train, val
        tokenizer, encoder = frozen_encoder(base, retriever, source, device)
        products = semantic_products(cache, tokenizer, encoder, data, device)
        val_features = prepare_sentences(folder / "sentences" / "validation", val_parts,
                                         tokenizer, encoder, device, deadline)
        del val_parts
        train_features = None
        if len(report["epochs"]) < 2:
            train_features = prepare_sentences(folder / "sentences" / "train", train_parts,
                                               tokenizer, encoder, device, deadline)
        del encoder, train_parts
        tokenizer, model = load_reranker(base, device)
        depths = tuple(sorted({min(size, k) for k in DEPTHS}))
        full_depths = tuple(sorted({min(size, k) for k in (100, 200)}))
        cross = folder / "cross"
        if train_features is not None:
            train_epochs(labels, train_ranks[:, :128], train_features, products,
                         [val_features[i] for i in proxy], val_ranks[proxy, :max(depths)], gold[proxy],
                         depths, tokenizer, model, device, bf16, bench["v63"], cross,
                         key, report, deadline, publish, forward=forward, stage="V6.3")
            del train_features
        load_cross(cross, report, model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        scores, timing = score_cache(cross / f"full-epoch-{report['best_epoch']}", val_features,
                                     val_ranks[:, :max(full_depths)], products, tokenizer, model, device,
                                     bf16, bench["v63"]["inference_batch"], deadline, forward=forward)
        report["full_validation"] = compare_depths(val_ranks, scores, gold, size, full_depths)
        report["full_validation_throughput"] = timing
        report["full_validation_peak_cuda_bytes"] = (torch.cuda.max_memory_allocated(device)
                                                     if device.type == "cuda" else None)
        v61 = matching_v61_metrics(previous)
        report["comparison"] = {
            str(row["depth"]): {"V6.3": row["Recall@10"], "V6.2": REFERENCE.get(row["depth"]),
                               "V6.1": v61.get(str(row["depth"])),
                               "V5.1_dense_recall_at_10": report["v51_recall_at_10"],
                               "V5.1_candidate_recall": report["v51_candidate_recall"].get(f"Recall@{row['depth']}")}
            for row in report["full_validation"] if row["method"] == "fusion"}
        publish("complete")
    except AutoBudgetReached:
        publish("budget_paused")
    except Exception as error:
        report["error_type"] = type(error).__name__
        publish("error")
        raise
    return report


def refined(folder, selection, name, records, candidates, data, base, retriever, source,
            device, bf16, deadline, runtime):
    best = selection["best"]
    checkpoint = Path(best["checkpoint"])
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    tokenizer, model = late_encoder(base, retriever, source, device, weights["projection.weight"].shape[0])
    model.load_state_dict(weights)
    del weights
    index_folder = checkpoint.parent / "index"
    shards = v7.index_products(index_folder, model, tokenizer, v7.product_ids(tokenizer, data["documents"]),
                               device, bf16, runtime["encode_batch"], deadline)
    score_folder = (checkpoint.parent / "validation" if name == "validation" else
                    folder / "V7" / f"{name}-{auto_digest(checkpoint)[:16]}-{candidates.shape[1]}")
    return v7.refine(score_folder, model, tokenizer, v7.query_ids(tokenizer, records),
                     candidates, shards, device, bf16, deadline)


def load_cross(folder, report, model):
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["fingerprint"] != report["fingerprint"] or checkpoint["epoch"] != report["best_epoch"]:
        raise ValueError("V6.3 checkpoint does not match the selected epoch")
    model.load_state_dict(checkpoint["model"])


def final(folder, report, data, data_dir, cache, base, retriever, source, device,
          bf16, width, depth, forward, deadline, started, *, parent_folder=None, model_report=None, tokenize_inputs=None,
          model_loader=None, inference_base=None, save_pair_scores=False, incremental=False):
    output = folder / f"final-depth-{depth}"
    test_hash = auto_digest(data_dir / "test_queries.json")
    name = f"test-{test_hash[:16]}"
    selection = report["v7"]["selection"]
    model_folder, selected_report = model_report if model_report else (folder / "cross", report)
    bundle = output / name
    save_pair_scores = save_pair_scores or incremental
    if save_pair_scores:
        if tokenize_inputs is not None:
            raise ValueError("Saved dense scores require the frozen encoder input path")
        from .v9 import dense_scores, pair_files

        output = bundle
        checkpoint_hash = auto_digest(model_folder / "best.pt")
    prefixes = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        candidates = frozen_candidates(cache, name, data["test"], width, data, retriever,
                                       source, base, device, deadline)
        if selection["generator"] == "V7":
            candidates = refined(folder, selection, name, data["test"], candidates, data, base,
                                 retriever, source, device, bf16, deadline, report["benchmark"]["v7"])
        candidates = candidates[:, :depth]
        if tokenize_inputs is None:
            tokenizer, encoder = frozen_encoder(base, retriever, source, device)
            products = semantic_products(cache, tokenizer, encoder, data, device)
            reviews = prepare_sentences(folder / "sentences" / name, split_reviews(data["test"]),
                                         tokenizer, encoder, device, deadline,
                                         reuse_from=parent_folder / "sentences" / name if parent_folder else None)
            if incremental:
                from .final_score_cache import bind_bundle, incremental_dense, prefix_sources
                manifest = bind_bundle(bundle, candidates, data["test_ids"], data["item_ids"],
                                       selected_report, checkpoint_hash, test_hash)
                prefixes = prefix_sources(folder, bundle, cache, name, candidates, selected_report,
                                          model_folder / "best.pt", manifest, folder.parent.parent)
                incremental_dense(bundle, cache, test_hash, candidates, data["test"],
                                  tokenizer, encoder, device, deadline)
            elif save_pair_scores:
                pair_files(bundle, candidates, data["test"], data["item_ids"],
                           configuration={"fingerprint": selected_report["fingerprint"],
                                          "epoch": selected_report["best_epoch"],
                                          "checkpoint_sha256": checkpoint_hash, "subset": name})
                dense_scores(bundle / "dense", candidates, data["test"], cache / "catalog.npy",
                             tokenizer, encoder, device, deadline)
            del encoder
            tokenizer, model = (model_loader or load_reranker)(inference_base or base, device)
        else:
            tokenizer, model = load_reranker(base, device)
            reviews, products = tokenize_inputs(data, tokenizer)
        load_cross(model_folder, selected_report, model)
        batch = report["benchmark"]["v63"]["inference_batch"]
        if incremental:
            from .final_score_cache import incremental_scores
            scores, timing = incremental_scores(bundle, candidates, prefixes, reviews, products, tokenizer,
                                                model, device, bf16, batch, deadline, forward)
        else:
            scores, timing = score_cache(bundle / "relevance" if save_pair_scores else bundle, reviews,
                                         candidates, products, tokenizer, model, device, bf16, batch,
                                         deadline, forward=forward)
        ranked = rerank(candidates, scores, "fusion")
        submission = output / settings.SUBMISSION_NAME
        if not incremental or not submission.exists():
            write_submission(submission, data["test_ids"], ranked[:, :settings.TOP_K], data["item_ids"])
        result = {"status": "complete", "submission": str(submission), "throughput": timing,
                  "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    except AutoBudgetReached:
        result = {"status": "budget_paused"}
    if save_pair_scores:
        result.update(full_validation_performed="full_validation" in selected_report,
                      score_bundle=str(bundle), checkpoint_sha256=checkpoint_hash)
    result.update(experiment_id=report["experiment_id"], mode="FINAL", depth=depth,
                  candidate_generator=selection["generator"],
                  checkpoint=str(model_folder / "best.pt"), runtime_seconds=time.monotonic() - started)
    if incremental and prefixes:
        result["prefix_sources"] = [{"depth": d, "path": str(p), "provenance": provenance}
                                    for d, p, provenance in prefixes]
    saved_final = output / "final.json"
    if incremental and saved_final.exists():
        previous = json.loads(saved_final.read_text())
        if previous.get("status") == "complete":
            return previous
    write_json(saved_final, result)
    return result


def smoke(output_dir, base, device, bf16, dimension, fraction):
    started = time.monotonic()
    query = torch.tensor([[[1., 0.], [0., 1.]]], device=device)
    product = torch.tensor([[[[-1., 0.], [1., 0.]], [[1., 0.], [0., 1.]]]], device=device)
    mask = torch.tensor([[True, False]], device=device)
    masked = v7.maxsim(query, mask, product, mask[:, None, :].expand(1, 2, 2))
    assert masked.tolist() == [[-1., 1.]]
    torch.manual_seed(settings.SEED)
    _, tokenizer, encoder = load_offline_bert(base, device)
    records = [{"reviews": [{"text": "It does not fit. " + "Useful accessory. " * 110} for _ in range(5)]}]
    texts = [f"Synthetic product {i}. Useful accessory." for i in range(10)]
    model = v7.LateInteraction(encoder, dimension).to(device)
    queries = v7.query_ids(tokenizer, records)
    products = v7.product_ids(tokenizer, texts)
    optimizer, scheduler = v5_optimizer(model, 2e-5, 1)
    late_loss = v7.train_step(model, tokenizer, queries, products, np.arange(9).reshape(1, 9),
                              optimizer, scheduler, device, bf16, 1)
    assert np.isfinite(late_loss)
    del optimizer, scheduler, model
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        vectors = encode_bert(texts[:1], tokenizer, encoder.eval(), device, "Synthetic product")
        query = prepare_sentences(folder, split_reviews(records), tokenizer, encoder, device, float("inf"))
    del encoder
    fields = tokenize_products(tokenizer, [["Synthetic product", "Useful", "", ""]])
    forward = SemanticForward(fraction)
    batch = forward.collate(query, [(fields[0], vectors[0])], tokenizer, device)
    assert batch["input_ids"].shape == (1, 512)
    assert (batch["input_ids"] == tokenizer.sep_token_id).sum().item() == 6
    # A complete short review keeps its original order, while a long review can select later content.
    sentences = [np.array(tokens) for tokens in ([1, 2], [3, 4], [5, 6])]
    assert select_tokens(sentences, [0, 0, 1], 4, .5).tolist() == [1, 2, 5, 6]
    tokenizer, model = load_reranker(base, device)
    optimizer, scheduler = v5_optimizer(model, 2e-5, 1)
    cross_loss = training_step(query, np.array([[0, 1]]), [(fields[0], vectors[0])] * 2,
                               tokenizer, model, device, bf16, optimizer, scheduler, 1, forward=forward)
    result = dict(experiment_id="V6.3", mode="SMOKE", status="complete", synthetic_only=True,
                  v7_training_loss=late_loss, v63_training_loss=cross_loss, sequence_tokens=512,
                  runtime_seconds=time.monotonic() - started)
    write_json(output_dir / "V6.3" / "smoke.json", result)
    return result
