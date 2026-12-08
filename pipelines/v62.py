"""V6.2 Balanced-384 cross-encoder, with frozen V5.1 retrieval."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from .automation import AutoBudgetReached, auto_cache_array, auto_checkpoint, auto_digest, auto_guard
from .balanced import FIELDS, balanced_batch, tokenize_products, tokenize_reviews
from .bert import bert_device, encode_bert, load_offline_bert
from .common import (
    check_course_counts, load_data, register_experiment, settings, validation_split,
    write_json, write_submission,
)
from .v3 import BertReranker
from .v5 import v5_optimizer
from .v6 import (
    INFERENCE_MARGIN, MINE_DEPTH, NEGATIVES, PEAK_LR, RANK_BANDS,
    choose_negatives, compare_depths, load_reranker, neural_candidates, rerank,
)
from .v51 import V5_SPLIT


MAX_TOKENS = 384
EPOCHS = 2
DEPTHS = (50, 100, 200)


def fingerprint(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def cross_scores(reviews, products, tokenizer, model, device, bf16):
    inputs = balanced_batch(tokenizer, reviews, products, MAX_TOKENS, device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        return model(inputs).float()


def training_step(reviews, groups, products, tokenizer, model, device, bf16,
                  optimizer, scheduler, microbatch, *, forward=cross_scores):
    """Accumulate gradients over query groups with one optimizer update."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    width = groups.shape[1]
    total_loss = 0.0
    for start in range(0, len(groups), microbatch):
        block = groups[start:start + microbatch]
        logits = forward(
            [row for row in reviews[start:start + len(block)] for _ in range(width)],
            [products[i] for i in block.ravel()], tokenizer, model, device, bf16,
        ).reshape(len(block), width)
        target = torch.zeros(len(block), dtype=torch.long, device=device)
        loss = torch.nn.functional.cross_entropy(logits, target, reduction="sum") / len(groups)
        value = float(loss.detach())
        if not np.isfinite(value):
            raise ValueError("V6.2 training produced a non-finite loss")
        loss.backward()
        total_loss += value
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
    if norm <= 0:
        raise ValueError("V6.2 training did not produce a gradient")
    optimizer.step()
    scheduler.step()
    return total_loss


@torch.inference_mode()
def score_pairs(reviews, candidates, products, tokenizer, model, device, bf16, batch_size, deadline, *, forward=cross_scores):
    model.eval()
    scores = np.empty(candidates.shape, dtype=np.float32)
    flat = candidates.ravel()
    width = candidates.shape[1]
    for start in range(0, len(flat), batch_size):
        auto_guard(deadline)
        stop = min(start + batch_size, len(flat))
        values = forward(
            [reviews[i // width] for i in range(start, stop)],
            [products[i] for i in flat[start:stop]], tokenizer, model, device, bf16,
        )
        scores.ravel()[start:stop] = values.cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("V6.2 reranker produced a non-finite score")
    return scores


def score_cache(folder, reviews, candidates, products, tokenizer, model, device, bf16,
                batch_size, deadline, *, forward=cross_scores):
    folder.mkdir(parents=True, exist_ok=True)
    blocks = []
    timing_file = folder / "timing.json"
    timing = json.loads(timing_file.read_text()) if timing_file.is_file() else {"pairs": 0, "seconds": 0.0}
    previous_pairs = timing["pairs"]
    for start in tqdm(range(0, len(reviews), 32), desc=folder.name, unit="block"):
        block = candidates[start:start + 32]

        def build():
            began = time.monotonic()
            scored = score_pairs(reviews[start:start + len(block)], block, products, tokenizer, model,
                                 device, bf16, batch_size, deadline, forward=forward)
            timing["seconds"] += time.monotonic() - began
            timing["pairs"] += block.size
            return scored

        blocks.append(auto_cache_array(
            folder / f"{start:06d}.npy", build,
            lambda a: a.shape == block.shape and a.dtype == np.float32 and np.isfinite(a).all(),
        ))
        write_json(timing_file, timing)
    return np.vstack(blocks), {**timing, "new_pairs": timing["pairs"] - previous_pairs, "pairs_per_second":
                               timing["pairs"] / timing["seconds"] if timing["seconds"] else None}


def benchmark(base, device, bf16, reviews, groups, products, inference_reviews, inference_items,
              deadline, *, forward=cross_scores, warmup=False, model_loader=None, diagnose=False, batch_limits=None):
    """Test memory and throughput on the real input lengths before training."""
    group_batch = settings.V6_TRAIN_BATCH
    microbatch = group_batch
    score_batch = settings.V6_SCORE_BATCH
    if batch_limits is not None:
        microbatch = min(microbatch, batch_limits[0])
        score_batch = min(score_batch, batch_limits[1])
    warmup_seconds = {}
    diagnostics = {"bf16_requested": bool(bf16)}
    phase = "training"

    def observe_inputs(_module, _args, tokens):
        rows, width = tokens["input_ids"].shape
        shapes = diagnostics.setdefault(phase, {}).setdefault("batch_shapes", {})
        label = f"{rows}x{width}"
        shapes[label] = shapes.get(label, 0) + 1

    def observe_dtype(_module, _args, logits):
        diagnostics.setdefault(phase, {})["head_output_dtype"] = str(logits.dtype)

    def measure_train(micro):
        if diagnose:
            diagnostics[phase] = {}
        model = BertReranker(encoder).to(device) if model_loader is None else scratch
        optimizer, schedule = v5_optimizer(model, PEAK_LR, 2)
        if device.type == "cuda":
            if diagnose:
                diagnostics.setdefault(phase, {})["baseline_cuda_bytes"] = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        if warmup:
            warm_started = time.monotonic()
            training_step(reviews, groups, products, tokenizer, model, device, bf16,
                          optimizer, schedule, micro, forward=forward)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            warmup_seconds["training"] = time.monotonic() - warm_started
        started = time.monotonic()
        for _ in range(2):
            auto_guard(deadline)
            training_step(reviews, groups, products, tokenizer, model, device, bf16,
                          optimizer, schedule, micro, forward=forward)
        if diagnose:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        return (2 * groups.size / elapsed,
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)

    def measure_score(batch):
        if diagnose:
            diagnostics[phase] = {}
        if device.type == "cuda":
            if diagnose:
                diagnostics.setdefault(phase, {})["baseline_cuda_bytes"] = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        if warmup:
            warm_started = time.monotonic()
            score_pairs(inference_reviews[:1], inference_items[:1], products, tokenizer, probe_model,
                        device, bf16, batch, deadline, forward=forward)
            warmup_seconds["inference"] = time.monotonic() - warm_started
        started = time.monotonic()
        score_pairs(inference_reviews, inference_items, products, tokenizer, probe_model, device,
                    bf16, batch, deadline, forward=forward)
        elapsed = time.monotonic() - started
        return (inference_items.size / elapsed,
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)

    if model_loader is None:
        _, tokenizer, encoder = load_offline_bert(base, device)
    else:
        tokenizer, scratch = model_loader(base, device)
        if diagnose:
            attention = scratch.encoder.encoder.layer[0].attention.self
            diagnostics["attention_class"] = type(attention).__name__
            diagnostics["attention_config"] = scratch.encoder.config._attn_implementation
            scratch.encoder.register_forward_pre_hook(observe_inputs, with_kwargs=True)
            scratch.score.register_forward_hook(observe_dtype)
    # A separate scratch model is used for the benchmark and discarded afterward.
    while True:
        try:
            train_rate, train_peak = measure_train(microbatch)
            break
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or microbatch <= 1:
                raise
        if model_loader is not None:
            scratch.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        microbatch = max(1, microbatch // 2)
        print(f"V6.2 benchmark retry with {microbatch} query groups per microbatch.")
    probe_model = BertReranker(encoder).to(device) if model_loader is None else scratch
    phase = "inference"
    if device.type == "cuda":
        torch.cuda.empty_cache()
    while True:
        try:
            inference_rate, inference_peak = measure_score(score_batch)
            break
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or score_batch <= 1:
                raise
        torch.cuda.empty_cache()
        score_batch = max(1, score_batch // 2)
    return {
        "training_pairs_per_second": train_rate, "inference_pairs_per_second": inference_rate,
        "training_peak_cuda_bytes": train_peak, "inference_peak_cuda_bytes": inference_peak,
        "effective_query_batch": group_batch, "training_microbatch": microbatch,
        "inference_batch": score_batch,
        **({"warmup_seconds": warmup_seconds} if warmup else {}),
        **({"diagnostics": diagnostics} if diagnose else {}),
    }


def v61_report(output_dir, expected_split, *, required):
    report_file = Path(settings.V62_V61_REPORT).expanduser()
    if not report_file.is_file():
        if required:
            raise ValueError("V6.2 needs V6.1's report or latest.json to verify the same proxy")
        return {}
    report = json.loads(report_file.read_text())
    if "report" in report and "proxy" not in report:
        location = Path(report["report"])
        if not location.is_absolute() and not location.is_file():
            location = output_dir / "V6" / location.parent.name / location.name
        report = json.loads(location.read_text())
    if report.get("split_id") != expected_split or not report.get("proxy"):
        raise ValueError("V6.1 report does not contain a matching validation proxy")
    return report


def retrieval_cache(data_dir, output_dir, base, retriever, split, device):
    # The original V6 cache identity, excluding reranker precision and settings.
    identity = {
        "version": 1, "split": split, "device": str(device), "seed": settings.SEED,
        "catalog": auto_digest(data_dir / "catalog.json"), "labels": auto_digest(data_dir / "train_gold.json"),
        "retriever": auto_digest(retriever), "fields": settings.FIELDS,
        "retrieve_tokens": settings.BERT_MAX_LENGTH,
        "base": {file.name: auto_digest(file) for file in sorted(base.iterdir())
                 if file.is_file() and file.suffix in {".json", ".txt", ".safetensors", ".bin"}},
        "torch": str(torch.__version__), "transformers": version("transformers"),
    }
    path = output_dir / "V6" / "cache" / fingerprint(identity)[:16]
    path.mkdir(parents=True, exist_ok=True)
    return identity, path


def frozen_candidates(folder, name, rows, depth, data, retriever, source, base, device, deadline):
    size = len(data["documents"])
    depth = min(depth, size)
    existing = sorted(
        (int(path.stem.rsplit("-", 1)[-1]), path) for path in folder.glob(f"{name}-*.npy")
        if path.stem.rsplit("-", 1)[-1].isdigit()
    )
    for width, path in existing:
        if width < depth:
            continue
        try:
            result = np.load(path, allow_pickle=False)
            if (result.shape == (len(rows), width) and result.dtype.kind in "iu"
                    and not np.any(result < 0) and not np.any(result >= size)
                    and not np.any(np.diff(np.sort(result, axis=1), axis=1) == 0)):
                print(f"Reusing V5.1 candidates: {path.name}, depth {depth}.", flush=True)
                return np.ascontiguousarray(result[:, :depth])
        except (ValueError, OSError, EOFError):
            pass

    auto_guard(deadline)
    saved = torch.load(retriever, map_location="cpu", weights_only=True)
    if saved["fingerprint"] != source["fingerprint"] or saved["epoch"] != source["best_epoch"]:
        raise ValueError("V5.1 checkpoint does not match its report")
    _, tokenizer, model = load_offline_bert(base, device)
    model.load_state_dict(saved["model"])
    del saved
    model.eval().requires_grad_(False)
    vectors = auto_cache_array(
        folder / "catalog.npy",
        lambda: encode_bert(data["documents"], tokenizer, model, device, "Frozen V5.1 catalog"),
        lambda a: (a.shape == (size, model.config.hidden_size) and a.dtype == np.float32
                   and np.isfinite(a).all()),
    )
    return neural_candidates(folder, name, rows, depth, vectors, tokenizer, model, device)


def matching_v61_metrics(report):
    full = report.get("reranked_full_validation", {})
    row = full.get("result", {})
    results = {"200": {"Recall@10": .50000, "source": "reported V6.1 full validation"}}
    if full.get("stage") == "V6.1" and row.get("depth") in (100, 200):
        results[str(row["depth"])] = {**row, "source": "V6.1 full-validation report"}
    return results


def smoke(output_dir, base, device, bf16):
    started = time.monotonic()
    tokenizer, model = load_reranker(base, device)
    review_rows = [{"reviews": [{"text": f"review {i} " * 130} for i in range(5)]}]
    metadata = [[f"model {i}", "feature " * 180, "description " * 100, ""]
                for i in range(12)]
    queries = tokenize_reviews(tokenizer, review_rows, "Synthetic reviews")
    products = tokenize_products(tokenizer, metadata)
    batch = balanced_batch(tokenizer, queries, products[:1], MAX_TOKENS, device)
    assert int(batch["attention_mask"].sum()) == MAX_TOKENS
    assert int((batch["input_ids"] == tokenizer.sep_token_id).sum()) == 6
    candidates = np.arange(len(products)).reshape(1, -1)
    negatives = choose_negatives(candidates, np.array([0]), settings.SEED)
    optimizer, scheduler = v5_optimizer(model, PEAK_LR, 1)
    loss = training_step(queries, np.column_stack(([0], negatives)), products, tokenizer, model,
                         device, bf16, optimizer, scheduler, 1)
    scores = score_pairs(queries, candidates, products, tokenizer, model, device, bf16, 4, float("inf"))
    report = {"experiment_id": "V6.2", "mode": "SMOKE", "status": "complete", "synthetic_only": True,
              "loss": loss, "sequence_tokens": MAX_TOKENS, "scored_pairs": int(scores.size),
              "runtime_seconds": time.monotonic() - started, "device": str(device)}
    write_json(output_dir / "V6.2" / "smoke.json", report)
    return report


def run_v62(data_dir, output_dir, mode, checkpoint, device_setting, *, verify_course_sizes=True):
    if mode not in {"SMOKE", "EXPERIMENT", "FINAL"}:
        raise ValueError("Choose SMOKE, EXPERIMENT, or FINAL for V6.2")
    device = bert_device(device_setting)
    bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    base = Path(checkpoint).expanduser().resolve() if checkpoint else None
    if base is None or not base.is_dir():
        raise ValueError("Set BERT_MODEL_DIR to the approved local BERT directory")
    if mode == "SMOKE":
        return smoke(output_dir, base, device, bf16)
    limit = settings.V62_FINAL_MINUTES if mode == "FINAL" else settings.V62_EXPERIMENT_MINUTES
    if limit <= 0 or min(settings.V6_SCORE_BATCH, settings.V6_TRAIN_BATCH, settings.V6_RECOVERY_STEPS) < 1:
        raise ValueError("V6.2 budgets and batch sizes must be positive")
    if tuple(settings.FIELDS) != FIELDS:
        raise ValueError("Balanced-384 requires title, features, description and store in audit order")
    started = time.monotonic()
    deadline = started + 60 * limit
    data = load_data(data_dir, include_product_fields=True)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, validation, split = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if verify_course_sizes and (split != V5_SPLIT or (len(train), len(validation)) != (16000, 4000)):
        raise ValueError("V6.2 requires the existing 16,000/4,000 split")
    previous = v61_report(output_dir, split, required=verify_course_sizes)
    proxy_count = previous.get("proxy", {}).get("queries", settings.V6_PROXY_QUERIES)
    proxy = np.sort(np.random.default_rng(settings.SEED).choice(
        len(validation), min(proxy_count, len(validation)), replace=False
    ))
    proxy_hash = hashlib.sha256(proxy.astype("<i8").tobytes()).hexdigest()
    if previous and proxy_hash != previous["proxy"].get("query_hash"):
        raise ValueError("V6.2 could not reproduce V6.1's validation proxy")
    retriever = Path(settings.V6_RETRIEVER).expanduser()
    source = json.loads((retriever.parent / "report.json").read_text())
    if (source["split_id"] != split or source["status"] != "complete"
            or source["configuration"]["max_tokens"] != settings.BERT_MAX_LENGTH
            or source["configuration"]["base_checkpoint"] != base.name):
        raise ValueError("V5.1 checkpoint report is incompatible")
    frozen_identity, cache = retrieval_cache(data_dir, output_dir, base, retriever, split, device)
    config = {
        "base": base.name, "max_tokens": MAX_TOKENS, "epochs": EPOCHS, "peak_learning_rate": PEAK_LR,
        "negative_count": NEGATIVES, "negative_rank_bands": RANK_BANDS, "mining_depth": MINE_DEPTH,
        "objective": "listwise cross-entropy", "optimizer": "AdamW, V5 warmup/decay, clipping at 1",
        "schedule_horizon": "two epochs", "effective_query_batch": settings.V6_TRAIN_BATCH,
        "requested_score_batch": settings.V6_SCORE_BATCH, "seed": settings.SEED,
        "training_precision": "bfloat16" if bf16 else "float32", "proxy_hash": proxy_hash,
        "preprocessing": "audited balanced 60/40, equal water-filled review quotas, four review separators",
        "score_fusion": "0.75 cross and 0.25 dense reciprocal ranks, offset 20",
        "checkpoint_selection": "highest fused proxy Recall@10 at depth 200, earliest epoch on ties",
    }
    key = fingerprint({"version": 1, "frozen": frozen_identity, "configuration": config})
    folder = output_dir / "V6.2" / key[:16]
    report_path = folder / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    if mode == "FINAL":
        if report.get("status") != "complete" or report.get("fingerprint") != key:
            raise ValueError("Complete matching V6.2 EXPERIMENT before FINAL")
        return final_v62(data, data_dir, output_dir, folder, report, cache, source, retriever,
                         base, device, bf16, deadline, started)
    if report.get("status") == "complete":
        return report
    size = len(data["documents"])
    depths = tuple(sorted({min(size, depth) for depth in DEPTHS}))
    full_depths = tuple(sorted({min(size, depth) for depth in (100, 200)}))
    if size < max(settings.TOP_K, NEGATIVES + 1):
        raise ValueError("Catalog is too small for V6.2")
    elapsed_prior = report.get("runtime_seconds", 0.0)
    report = report or {
        "experiment_id": "V6.2", "method": "Frozen V5.1 + Balanced-384 BERT cross-encoder",
        "mode": mode, "fingerprint": key, "split_id": split, "seed": settings.SEED,
        "configuration": config, "training_queries": len(train), "validation_queries": len(validation),
        "proxy": {"queries": len(proxy), "query_hash": proxy_hash},
        "artifacts": {"report": str(report_path), "retrieval_cache": str(cache),
                      "retriever": str(retriever), "recovery": str(folder / "resume.pt")},
        "epochs": [], "training_seconds": 0.0, "validation_inference_seconds": 0.0,
        "metrics": None, "kaggle_public_recall_at_10": None, "submission": None,
        "v61_full_validation": matching_v61_metrics(previous),
        "v61_proxy": {"epochs": previous.get("epochs", []), "V6.0": previous.get("V6.0")},
    }

    def publish(status="running"):
        report.update(status=status, runtime_seconds=elapsed_prior + time.monotonic() - started)
        write_json(report_path, report)
        write_json(output_dir / "V6.2" / "latest.json", {"status": status, "report": str(report_path)})

    try:
        publish()
        training_records = [data["train"][i] for i in train]
        validation_records = [data["train"][i] for i in validation]
        candidates_train = frozen_candidates(
            cache, "train", training_records, MINE_DEPTH, data, retriever, source, base, device, deadline
        )
        candidates_val = frozen_candidates(
            cache, "validation", validation_records, max(full_depths),
            data, retriever, source, base, device, deadline
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        tokenizer, model = load_reranker(base, device)
        product_tokens = tokenize_products(tokenizer, data["product_fields"])
        validation_tokens = tokenize_reviews(tokenizer, validation_records, "V6.2 validation WordPieces")
        proxy_tokens = [validation_tokens[i] for i in proxy]
        proxy_items = candidates_val[proxy, :max(depths)]
        gold_val = data["labels"][validation]
        if "benchmark" not in report:
            group_count = min(len(train), settings.V6_TRAIN_BATCH)
            sample_rows = np.random.default_rng(settings.SEED).permutation(len(train))[:group_count]
            sample_gold = data["labels"][train[sample_rows]]
            sample_neg = choose_negatives(candidates_train[sample_rows], sample_gold, settings.SEED + 100)
            group = np.column_stack((sample_gold, sample_neg))
            sample_reviews = tokenize_reviews(tokenizer, [training_records[i] for i in sample_rows],
                                              "V6.2 benchmark reviews")
            del model
            infer_queries = min(8, len(proxy))
            report["benchmark"] = benchmark(
                base, device, bf16, sample_reviews, group, product_tokens,
                proxy_tokens[:infer_queries], proxy_items[:infer_queries, :50], deadline,
            )
            inference_rate = report["benchmark"]["inference_pairs_per_second"]
            report["estimated_seconds"] = {
                "training_two_epochs": EPOCHS * len(train) * (NEGATIVES + 1)
                / report["benchmark"]["training_pairs_per_second"],
                "proxy_all_epochs": EPOCHS * proxy_items.size / inference_rate * INFERENCE_MARGIN,
                "full_validation": len(validation) * max(full_depths) / inference_rate * INFERENCE_MARGIN,
                "final_at_100": len(data["test"]) * 100 / inference_rate * INFERENCE_MARGIN,
            }
            print(f"V6.2 benchmark and runtime estimates: {report['estimated_seconds']}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            tokenizer, model = load_reranker(base, device)
            publish()
        runtime = report["benchmark"]
        if len(report["epochs"]) < EPOCHS:
            training_tokens = tokenize_reviews(tokenizer, training_records, "V6.2 training WordPieces")
            train_epochs(data["labels"][train], candidates_train, training_tokens, product_tokens,
                         proxy_tokens, proxy_items, gold_val[proxy], depths,
                         tokenizer, model, device, bf16, runtime, folder, key, report, deadline, publish)
            del training_tokens

        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if best["fingerprint"] != key or best["epoch"] != report["best_epoch"]:
            raise ValueError("V6.2 best checkpoint does not match the report")
        model.load_state_dict(best["model"])
        del best
        score_folder = folder / f"full-epoch-{report['best_epoch']}"
        if not score_folder.is_dir():
            auto_guard(deadline, report["estimated_seconds"]["full_validation"] if verify_course_sizes else 0)
        scores, timing = score_cache(
            score_folder, validation_tokens, candidates_val[:, :max(full_depths)], product_tokens,
            tokenizer, model, device, bf16, runtime["inference_batch"], deadline,
        )
        results = compare_depths(candidates_val, scores, gold_val, size, full_depths)
        report["full_validation"] = results
        report["full_validation_throughput"] = timing
        report["validation_inference_seconds"] = timing["seconds"] + sum(
            epoch["throughput"]["seconds"] for epoch in report["epochs"]
        )
        fused = {row["depth"]: row for row in results if row["method"] == "fusion"}
        default = fused[min(100, size)]
        report["metrics"] = {name: default[name] for name in ("Recall@10", "MRR@10")}
        report["comparison_vs_v61"] = {}
        for previous_depth, reference in report["v61_full_validation"].items():
            row = fused.get(int(previous_depth))
            if row is not None:
                report["comparison_vs_v61"][previous_depth] = {
                    "v61_recall_at_10": reference["Recall@10"],
                    "v61_method": reference.get("method", "unverified"),
                    "v62_fused_recall_at_10": row["Recall@10"],
                    "delta": row["Recall@10"] - reference["Recall@10"],
                }
        if device.type == "cuda":
            report["peak_cuda_allocated_bytes"] = max(report.get("peak_cuda_allocated_bytes", 0),
                                                     torch.cuda.max_memory_allocated(device))
        report["recommendation"] = "Compare full-validation results and the inference budget before selecting FINAL."
        publish("complete")
        register_experiment(output_dir / "experiment_registry.json", report)
        publish("complete")
    except AutoBudgetReached:
        publish("budget_paused")
    except Exception as error:
        report["error_type"] = type(error).__name__
        publish("error")
        raise
    return report


def train_epochs(labels, candidates, reviews, products, proxy_reviews, proxy_candidates,
                 proxy_gold, depths, tokenizer, model, device, bf16, runtime, folder,
                 key, report, deadline, publish, *, forward=cross_scores, stage="V6.2",
                 start_epoch=0, optimizer_schedule=None, build_groups=None, epochs=EPOCHS):
    batch_size = runtime["effective_query_batch"]
    steps = (len(labels) + batch_size - 1) // batch_size
    optimizer, scheduler = (v5_optimizer(model, PEAK_LR, epochs * steps)
                            if optimizer_schedule is None else optimizer_schedule)
    resume = folder / "resume.pt"
    state = {"epoch": start_epoch, "step": 0, "loss": 0.0, "seen": 0, "training_seconds": 0.0}
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != key:
            raise ValueError("V6.2 recovery checkpoint is incompatible")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        report.update(saved["progress"])
        if report.get("best_epoch", start_epoch) > start_epoch:
            report["artifacts"]["checkpoint"] = str(folder / "best.pt")
        del saved
        print(f"Resuming {stage} epoch {state['epoch'] + 1}, batch {state['step']}.", flush=True)

    def persist():
        parts = ("epochs", "best_epoch", "best_proxy_recall_at_10", "training_seconds",
                 "peak_cuda_allocated_bytes")
        auto_checkpoint(resume, {"fingerprint": key, "model": model.state_dict(),
                                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                 "state": state, "progress": {k: report[k] for k in parts if k in report}})
        publish()

    try:
        while state["epoch"] < start_epoch + epochs:
            epoch = state["epoch"]
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            order = np.random.default_rng(settings.SEED + epoch).permutation(len(labels))
            groups = (np.column_stack((labels, choose_negatives(candidates, labels, settings.SEED + 100 + epoch)))
                      if build_groups is None else build_groups(epoch))
            for step in tqdm(range(state["step"], steps), desc=f"{stage} epoch {epoch + 1}"):
                auto_guard(deadline)
                selected = order[step * batch_size:(step + 1) * batch_size]
                torch.manual_seed(settings.SEED + epoch * steps + step)
                lr = optimizer.param_groups[0]["lr"]
                started = time.monotonic()
                loss = training_step([reviews[i] for i in selected], groups[selected], products,
                                     tokenizer, model, device, bf16, optimizer, scheduler,
                                     runtime["training_microbatch"], forward=forward)
                elapsed = time.monotonic() - started
                if optimizer_schedule is not None:
                    state.setdefault("first_lr", lr)
                    state["last_lr"] = lr
                    state["sum_lr"] = state.get("sum_lr", 0.) + lr
                state["loss"] += loss * len(selected)
                state["seen"] += len(selected)
                state["training_seconds"] += elapsed
                state["step"] = step + 1
                report["training_seconds"] += elapsed
                if state["step"] % settings.V6_RECOVERY_STEPS == 0:
                    persist()

            optimizer.zero_grad(set_to_none=True)
            persist()
            inference, timing = score_cache(
                folder / f"proxy-epoch-{epoch + 1}", proxy_reviews, proxy_candidates, products, tokenizer,
                model, device, bf16, runtime["inference_batch"], deadline, forward=forward,
            )
            rows = compare_depths(proxy_candidates, inference, proxy_gold, len(products), depths)
            fused = next(row for row in rows if row["depth"] == max(depths) and row["method"] == "fusion")
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            if peak is not None:
                report["peak_cuda_allocated_bytes"] = max(report.get("peak_cuda_allocated_bytes", 0), peak)
            epoch_path = folder / f"epoch-{epoch + 1}.pt"
            report["epochs"].append({
                "epoch": epoch + 1, "checkpoint": str(epoch_path), "loss": state["loss"] / state["seen"], "results": rows,
                "training_seconds": state["training_seconds"],
                "training_pairs_per_second": state["seen"] * groups.shape[1] / state["training_seconds"],
                "peak_cuda_allocated_bytes": peak, "throughput": timing,
            })
            if optimizer_schedule is not None:
                report["epochs"][-1]["learning_rate"] = {
                    "first_update": state["first_lr"], "last_update": state["last_lr"],
                    "mean_update": state["sum_lr"] / steps, "after_epoch": optimizer.param_groups[0]["lr"],
                }
                for key_name in ("first_lr", "last_lr", "sum_lr"):
                    del state[key_name]
            checkpoint = {"fingerprint": key, "epoch": epoch + 1, "model": model.state_dict()}
            auto_checkpoint(epoch_path, checkpoint)
            if fused["Recall@10"] > report.get("best_proxy_recall_at_10", -1):
                auto_checkpoint(folder / "best.pt", checkpoint)
                report.update(best_epoch=epoch + 1, best_proxy_recall_at_10=fused["Recall@10"])
                report["artifacts"]["checkpoint"] = str(folder / "best.pt")
            print(f"{stage} epoch {epoch + 1}, fused proxy Recall@10: {fused['Recall@10']:.5f}", flush=True)
            state.update(epoch=epoch + 1, step=0, loss=0.0, seen=0, training_seconds=0.0)
            persist()
    except AutoBudgetReached:
        persist()
        raise


def final_v62(data, data_dir, output_dir, folder, report, cache, source, retriever, base,
               device, bf16, deadline, started):
    requested = settings.V62_FINAL_DEPTH
    if requested not in DEPTHS:
        raise ValueError("V62_FINAL_DEPTH must be 50, 100, or 200")
    depth = min(requested, len(data["documents"]))
    test_key = auto_digest(data_dir / "test_queries.json")[:16]
    score_folder = folder / f"test-{test_key}-depth-{depth}"
    budget_estimate = (len(data["test"]) * depth / report["benchmark"]["inference_pairs_per_second"]
                       * INFERENCE_MARGIN)
    output = folder / f"final-depth-{requested}"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        if not score_folder.is_dir():
            auto_guard(deadline, budget_estimate)
        candidates = frozen_candidates(cache, f"test-{test_key}", data["test"], depth,
                                       data, retriever, source, base, device, deadline)
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        if saved["fingerprint"] != report["fingerprint"] or saved["epoch"] != report["best_epoch"]:
            raise ValueError("V6.2 best checkpoint does not match the selected epoch")
        tokenizer, model = load_reranker(base, device, saved["model"])
        del saved
        products = tokenize_products(tokenizer, data["product_fields"])
        reviews = tokenize_reviews(tokenizer, data["test"], "V6.2 test WordPieces")
        scores, timing = score_cache(score_folder, reviews, candidates, products, tokenizer, model,
                                     device, bf16, report["benchmark"]["inference_batch"], deadline)
    except AutoBudgetReached:
        result = {"experiment_id": "V6.2", "mode": "FINAL", "status": "budget_paused",
                  "depth": requested, "runtime_seconds": time.monotonic() - started}
        write_json(output / "final.json", result)
        return result
    predictions = rerank(candidates, scores, "fusion")
    path = output / settings.SUBMISSION_NAME
    write_submission(path, data["test_ids"], predictions[:, :settings.TOP_K], data["item_ids"])
    result = {"experiment_id": "V6.2", "mode": "FINAL", "status": "complete", "depth": requested,
              "best_epoch": report["best_epoch"], "checkpoint": str(folder / "best.pt"),
              "submission": str(path), "runtime_seconds": time.monotonic() - started,
              "throughput": timing, "peak_cuda_allocated_bytes":
              torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    write_json(output / "final.json", result)
    return result
