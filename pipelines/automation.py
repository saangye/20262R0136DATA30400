"""Bounded V5 sweeps, resume, experiment selection, and final inference."""

from pathlib import Path
from importlib.metadata import version
import hashlib
import json
import time

import numpy as np
import torch

from .audits import run_v2_audit
from .bert import bert_device, encode_bert, encode_bert_queries, load_offline_bert, rank_bert
from .bm25 import build_bm25, rank_queries
from .common import (
    check_course_counts,
    check_rankings,
    evaluate,
    load_data,
    query_text,
    settings,
    top_k,
    validation_split,
    write_json,
    write_submission,
)
from .v3 import BertReranker, rerank_v3
from .v5 import (
    dense_negative_pool, sample_random_negatives, v5_group_columns, v5_group_logits, v5_monitor,
)


NEURAL_CUTOFFS = (10, 50, 100, 200, 500)


class AutoBudgetReached(RuntimeError):
    pass


def auto_guard(deadline, reserve=0):
    if time.monotonic() + reserve > deadline:
        raise AutoBudgetReached("The remaining budget is too small for the next stage.")


def auto_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def auto_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def auto_check():
    if top_k(np.array([0.3, 0.1, 0.3, 0.5]), 3).tolist() != [3, 0, 2]:
        raise AssertionError("Unexpected deterministic top-k order")
    check_rankings(np.array([[2, 0, 1]]), 1, 3, 4)
    products = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    queries = products[[1, 0]]
    ranked = rank_bert(queries, products, 2, torch.device("cpu"), "Synthetic ranking check")
    if ranked[:, 0].tolist() != [1, 0]:
        raise AssertionError("Known nearest-neighbor IDs do not align with catalog rows")
    gold = np.array([3, 1, 3])
    negatives = np.array([[1, 2], [0, 3], [0, 1]])
    items, targets, allowed = v5_group_columns(gold, negatives, True)
    expected = np.array([[False, True, True, True], [True, True, False, True],
                         [True, True, False, True]])
    if not np.array_equal(items[targets], gold) or not np.array_equal(allowed, expected):
        raise AssertionError("Contrastive label or negative mask is misaligned")
    sampled = sample_random_negatives(gold, 8, 4, settings.SEED)
    if np.any(sampled == gold[:, None]) or np.any(np.diff(np.sort(sampled, axis=1)) == 0):
        raise AssertionError("Random sampling produced invalid negatives")


def auto_cache_array(path, build, valid):
    """Reuse compatible inputs, replacing invalid caches atomically."""
    if path.is_file():
        try:
            array = np.load(path, allow_pickle=False)
            if valid(array):
                return array
        except (ValueError, OSError, EOFError):
            pass
        print(f"Rebuilding invalid cache: {path.name}")
    array = build()
    if not valid(array):
        raise ValueError(f"Invalid generated cache: {path.name}")
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    temporary.replace(path)
    return array


def cached_negative_pool(path, data, rows, count, build):
    def valid(arr):
        return (arr.shape == (len(rows), count) and arr.dtype.kind in "iu"
                and arr.min() >= 0 and arr.max() < len(data["documents"])
                and not np.any(arr == data["labels"][rows, None])
                and not np.any(np.diff(np.sort(arr, axis=1), axis=1) == 0))
    return auto_cache_array(path, build, valid)


def auto_smoke(output_dir, checkpoint, device, deadline):
    # No course records are loaded for SMOKE, including on a fresh Mac checkout.
    size = 16
    data = {
        "documents": [f"synthetic instrument model {i}" for i in range(size)],
        "train": [{"reviews": [{"text": f"synthetic model {i} review {j}"} for j in range(5)]}
                  for i in range(size)],
        "labels": np.arange(size),
    }
    rows = np.arange(12)
    monitor = np.arange(12, 16)
    negatives = sample_random_negatives(data["labels"][rows], size, 4, settings.SEED)
    report_root = output_dir / "auto"
    started = time.perf_counter()
    state = auto_train_trial(data, rows, monitor, negatives, None, checkpoint, device,
                             ("random", 1e-5, 4), report_root / "smoke", "synthetic",
                             None, deadline, 0, smoke=True)
    report = {"mode": "SMOKE", "status": state["status"], "synthetic_only": True,
              "device": str(device), "training": state, "runtime_seconds": time.perf_counter() - started,
              "mean_training_loss": state["loss_sum"] / state["window"] if state["window"] else None}
    write_json(report_root / "smoke.json", report)
    return report


def auto_trial_score(point):
    metrics = point["metrics"]
    return tuple(metrics[f"Recall@{k}"] for k in (200, 100, 50, 10))


def auto_detect_degradation(point, baseline):
    q = point["query_embeddings"]
    p = point["catalog_embeddings"]
    q_base = baseline["query_embeddings"]
    p_base = baseline["catalog_embeddings"]
    concentration = point["most_frequent_top1_share"]
    flags = []
    for name, current, original in (("query", q, q_base), ("product", p, p_base)):
        cosine = current["mean_off_diagonal_cosine"]
        if (cosine is not None and cosine >= 0.98
                and current["mean_coordinate_variance"] < 0.25 * original["mean_coordinate_variance"]):
            flags.append(f"{name} embedding variance collapsed")
    if (concentration >= 0.6
            and point["distinct_top1"] <= baseline["distinct_top1"] / 3):
        flags.append("top-1 predictions concentrated on fewer products")
    return flags


def auto_train_trial(data, train, monitor, negatives, monitor_negatives, checkpoint,
                     device, config, folder, fingerprint, baseline, deadline,
                     reserve, smoke=False, *, epochs=1, initial_path=None):
    source, lr, count = config
    torch.manual_seed(settings.SEED)
    _, tokenizer, model = load_offline_bert(checkpoint, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    if initial_path is not None:
        initial = torch.load(initial_path, map_location="cpu", weights_only=True)
        model.load_state_dict(initial["model"])
        del initial
    order = np.concatenate([
        np.random.default_rng(settings.SEED + epoch).permutation(len(train))
        for epoch in range(epochs)
    ])
    steps = (len(order) + settings.V5_BATCH - 1) // settings.V5_BATCH
    mixed_precision = (settings.AUTO_BF16 and device.type == "cuda"
                       and torch.cuda.is_bf16_supported())
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / max(1, round(steps * .06)),
                                    max(0, (steps - step) / max(1, round(steps * .94))))
    )
    recent = folder / "resume.pt"
    best_path = folder / "best.pt"
    state = {"step": 0, "trajectory": [], "no_progress": 0, "bad_checks": 0,
             "loss_sum": 0.0, "grad_sum": 0.0, "window": 0, "training_seconds": 0.0,
             "status": "running", "precision": "bfloat16" if mixed_precision else "float32"}
    if not smoke and recent.is_file():
        saved = torch.load(recent, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Recovery checkpoint is incompatible with this experiment")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        state = saved["state"]
        del saved
        print(f"Resumed {folder.name} at batch {state['step']}.")

    def persist():
        if not smoke:
            auto_checkpoint(recent, {"fingerprint": fingerprint, "state": state,
                                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                    "schedule": schedule.state_dict()})
            write_json(folder / "progress.json", state)

    def monitor_now():
        nonlocal reserve
        auto_guard(deadline, reserve)
        point = v5_monitor(data, monitor, monitor_negatives, tokenizer, model, device,
                           cutoffs=NEURAL_CUTOFFS)
        reserve = max(reserve, point["evaluation_seconds"] * 1.2)
        point.update(step=state["step"], training_loss=state["loss_sum"] / state["window"],
                     mean_gradient_norm=state["grad_sum"] / state["window"])
        point["flags"] = auto_detect_degradation(point, baseline)
        scores = auto_trial_score(point)
        original = auto_trial_score(baseline)
        # A candidate must improve Recall@200 while keeping both practical cutoffs.
        eligible = scores[0] >= original[0] + 1.5 / len(monitor) and scores[2] >= original[2]
        prior = [auto_trial_score(p) for p in state["trajectory"] if p["eligible"]]
        improved = eligible and not point["flags"] and (not prior or scores > max(prior))
        point["eligible"] = eligible and not point["flags"]
        if improved:
            auto_checkpoint(best_path, {"fingerprint": fingerprint, "point": point,
                                        "model": model.state_dict(), "config": [source, lr, count]})
        state["no_progress"] = 0 if improved else state["no_progress"] + 1
        degraded = bool(point["flags"]) or scores[0] < original[0] - 0.05
        state["bad_checks"] = state["bad_checks"] + 1 if degraded else 0
        state["trajectory"].append(point)
        state.update(loss_sum=0.0, grad_sum=0.0, window=0)
        print(f"{folder.name} step {state['step']}/{steps}: "
              f"R@200={scores[0]:.4f}, R@50={scores[2]:.4f}, flags={point['flags']}", flush=True)
        if state["bad_checks"] >= settings.AUTO_PATIENCE or state["no_progress"] >= settings.AUTO_PATIENCE + 1:
            state["status"] = "early_stopped"
        persist()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    interval = max(1, (steps + 2) // 3)
    if smoke:
        steps = min(steps, 3)
    try:
        # A budget pause can happen immediately before an evaluation.
        if (not smoke and state["status"] == "running" and state["window"]
                and (state["step"] % interval == 0 or state["step"] == steps)):
            monitor_now()
        for step in range(state["step"], steps):
            if state["status"] != "running":
                break
            auto_guard(deadline)
            started = time.perf_counter()
            selected = order[step * settings.V5_BATCH:(step + 1) * settings.V5_BATCH]
            torch.manual_seed(settings.SEED + step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                logits, targets = v5_group_logits(
                    data, train[selected], negatives[selected], tokenizer, model,
                    device, count=count, in_batch=True,
                )
            loss = torch.nn.functional.cross_entropy(logits, targets)
            loss_value = float(loss.detach())
            if not np.isfinite(loss_value):
                state["status"] = "rejected_nonfinite_loss"
                break
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            norm_value = float(norm)
            if not np.isfinite(norm_value):
                state["status"] = "rejected_nonfinite_gradients"
                break
            if norm_value == 0:
                state["status"] = "rejected_zero_gradient"
                break
            optimizer.step()
            schedule.step()
            state["step"] = step + 1
            state["loss_sum"] += loss_value
            state["grad_sum"] += norm_value
            state["window"] += 1
            state["training_seconds"] += time.perf_counter() - started
            if not smoke and (state["step"] % interval == 0 or state["step"] == steps):
                optimizer.zero_grad(set_to_none=True)
                monitor_now()
            elif not smoke and state["step"] % settings.AUTO_RECOVERY_STEPS == 0:
                persist()
        if state["status"] == "running":
            state["status"] = "complete"
    except AutoBudgetReached:
        persist()
        raise
    if device.type == "cuda":
        state["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    persist()
    del optimizer, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return state


def auto_final_models(output_dir, split_id, dense_metrics, dense_path, v0_metrics):
    # Select among methods with comparable full-fold scores and usable inference artifacts.
    saved = output_dir / "experiment_registry.json"
    registry = json.loads(saved.read_text()) if saved.is_file() else {}
    choices = {"V0": {"recall_at_10": v0_metrics["Recall@10"]}}
    v3 = registry.get("V3", {})
    v3_path = output_dir / "V3" / "training.pt"
    if (v3.get("split_id") == split_id and (v3.get("metrics") or {}).get("Recall@10") is not None
            and v3_path.is_file()):
        choices["V3"] = {"recall_at_10": v3["metrics"]["Recall@10"], "checkpoint": str(v3_path),
                         "configuration": v3.get("configuration", {})}
    if dense_metrics is not None:
        choices["V5-auto"] = {"recall_at_10": dense_metrics["Recall@10"], "checkpoint": str(dense_path)}
    return choices, max(choices, key=lambda method: choices[method]["recall_at_10"]), {
        name: row.get("metrics") for name, row in registry.items()
        if isinstance(row, dict) and row.get("split_id") == split_id and row.get("metrics")
    }


def run_auto(data_dir, output_dir, mode, checkpoint, device_setting, *, verify_course_sizes=True):
    if mode not in {"SMOKE", "EXPERIMENT", "FINAL"}:
        raise ValueError("Choose SMOKE, EXPERIMENT, or FINAL")
    configs = settings.AUTO_CONFIGS
    if not (settings.AUTO_BUDGET_MINUTES > 0 and configs and settings.AUTO_TRAIN_QUERIES > 0
            and settings.AUTO_MONITOR_QUERIES > 0 and settings.AUTO_RECOVERY_STEPS > 0
            and settings.AUTO_PATIENCE > 0 and settings.AUTO_PROMOTION_EPOCHS > 0
            and settings.AUTO_PROMOTION_QUERIES >= settings.AUTO_TRAIN_QUERIES
            and all(source in {"random", "semantic"} and lr > 0 and count >= 2
                    for source, lr, count in configs)):
        raise ValueError("Invalid V5 automated experiment settings")
    started = time.monotonic()
    deadline = started + settings.AUTO_BUDGET_MINUTES * 60
    auto_check()
    device = bert_device(device_setting)
    checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint else None
    if checkpoint is None or not checkpoint.is_dir():
        raise ValueError("Set BERT_MODEL_DIR to the approved local BERT folder")
    if mode == "SMOKE":
        return auto_smoke(output_dir, checkpoint, device, deadline)
    data = load_data(data_dir)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, validation, split_id = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if len(train) < 2:
        raise ValueError("V5 needs separate training and inner-monitor queries")
    rng = np.random.default_rng(settings.SEED)
    permuted = rng.permutation(train)
    inner_size = min(settings.AUTO_MONITOR_QUERIES, max(1, len(train) // 3))
    monitor = np.sort(permuted[:inner_size])
    training_pool = permuted[inner_size:]
    screen = training_pool[:settings.AUTO_TRAIN_QUERIES]
    promotion = training_pool[:settings.AUTO_PROMOTION_QUERIES]
    count = max(config[2] for config in configs)
    signature = {
        "version": 2, "split": split_id, "seed": settings.SEED,
        "data": {name: auto_digest(data_dir / name) for name in
                 ("catalog.json", "train_gold.json", "category_taxonomy.txt")},
        "model": {file.name: auto_digest(file) for file in sorted(checkpoint.iterdir())
                  if file.is_file() and file.suffix in {".json", ".txt", ".safetensors", ".bin"}},
        "device": str(device), "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "configuration": [configs, settings.AUTO_TRAIN_QUERIES, settings.AUTO_MONITOR_QUERIES,
                          settings.AUTO_PROMOTION_QUERIES, settings.AUTO_PROMOTION_EPOCHS,
                          settings.V5_BATCH, settings.V5_TEMPERATURE, settings.BERT_MAX_LENGTH,
                          settings.AUTO_PATIENCE, settings.AUTO_BF16, settings.K1, settings.B,
                          settings.EPSILON],
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    folder = output_dir / "auto" / key[:16]
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / "report.json"
    previous = json.loads(report_path.read_text()) if report_path.is_file() else {}
    complete = previous.get("status") == "complete" and previous.get("fingerprint") == key
    if mode == "FINAL":
        if not complete:
            raise ValueError("Complete V5 EXPERIMENT with the same settings before FINAL")
        return auto_submit(data, folder, previous, checkpoint, device)
    if complete:
        print(f"Reusing completed experiment report: {report_path}")
        return previous

    report = {
        "experiment_id": "V5", "mode": mode, "fingerprint": key, "split_id": split_id,
        "seed": settings.SEED, "status": "running", "dataset_statistics": data["stats"],
        "synthetic_correctness_checks": "passed",
        "architecture": "shared BERT bi-encoder, masked mean pooling, mean of five reviews, cosine",
        "objective": "listwise cross-entropy with distinct in-batch and explicit negatives",
        "base_checkpoint": checkpoint.name, "device": str(device),
        "pretrained_model": "google-bert/bert-base-uncased (approved project checkpoint)",
        "approved_revision": "26c976dcb042f61e05f27fe2d9836a2c5237bfb3",
        "input_signature": signature,
        "trials": previous.get("trials", {}), "problems": previous.get("problems", []),
        "screen_training_queries": len(screen), "inner_monitor_queries": len(monitor),
        "outer_validation_queries": len(validation), "runtime_seconds": 0.0,
        "v2_findings": {
            "confirmed": "Historical paired AWS test found a large held-out ranking drop after V2 training.",
            "checks": "Synthetic targets, distinct negative columns, alignment and deterministic ranking checked.",
            "unresolved": "Embedding degeneration is a hypothesis. No indexing defect or precise training cause was confirmed.",
        },
    }
    reserve = settings.AUTO_MONITOR_RESERVE_SECONDS
    monitor_negative = sample_random_negatives(data["labels"][monitor], len(data["documents"]),
                                                min(8, count), settings.SEED + 1)
    active_trial = None

    def publish():
        report["runtime_seconds"] = previous.get("runtime_seconds", 0) + time.monotonic() - started
        write_json(report_path, report)
        write_json(output_dir / "auto" / "latest.json",
                   {"report": str(report_path), "status": report["status"]})

    def frozen_catalog(tokenizer, model):
        shape = (len(data["documents"]), model.config.hidden_size)
        return auto_cache_array(
            folder / "frozen_catalog.npy",
            lambda: encode_bert(data["documents"], tokenizer, model, device, "Frozen catalog"),
            lambda arr: arr.shape == shape and arr.dtype == np.float32 and np.isfinite(arr).all(),
        )

    def run_trial(name, config, rows, negatives, baseline, *, epochs=1, initial_path=None):
        nonlocal active_trial
        if report["trials"].get(name, {}).get("status") in {
                "complete", "early_stopped", "rejected_nonfinite_loss",
                "rejected_nonfinite_gradients", "rejected_zero_gradient"}:
            return
        auto_guard(deadline, reserve)
        active_trial = name
        report["trials"][name] = {"configuration": list(config), "status": "running",
                                  "epochs": epochs, "training_queries": len(rows)}
        publish()
        print(f"Starting {name}: {config[0]}, LR={config[1]:g}, negatives={config[2]}.", flush=True)
        state = auto_train_trial(
            data, rows, monitor, negatives, monitor_negative, checkpoint, device,
            config, folder / name, key + name, baseline, deadline, reserve,
            epochs=epochs, initial_path=initial_path,
        )
        report["trials"][name].update(state)
        active_trial = None
        publish()

    def best_trial():
        eligible = []
        for name, trial in report["trials"].items():
            points = [point for point in trial.get("trajectory", []) if point["eligible"]]
            if points and trial["status"] in {"complete", "early_stopped"}:
                eligible.append((max(map(auto_trial_score, points)), name))
        return max(eligible, key=lambda entry: entry[0])[1] if eligible else None

    try:
        if previous.get("best_dense"):
            report["best_dense"] = previous["best_dense"]
        publish()
        audit_path = Path(settings.V2_AUDIT_CHECKPOINT)
        if settings.AUTO_RUN_V2_AUDIT and audit_path.is_file():
            audit_file = folder / f"v2-audit-{auto_digest(audit_path)[:16]}.json"
            if not audit_file.is_file():
                auto_guard(deadline, 2 * reserve)
                try:
                    audit = run_v2_audit(data_dir, folder, checkpoint, audit_path, str(device))
                except (ValueError, RuntimeError, OSError) as error:
                    audit = {"status": "incompatible_or_failed", "error_type": type(error).__name__}
                write_json(audit_file, audit)
            report["v2_audit"] = json.loads(audit_file.read_text())
        else:
            report["v2_audit"] = "V2 checkpoint unavailable or endpoint audit disabled"
        if device.type == "cuda":
            torch.cuda.empty_cache()

        baseline_file = folder / "frozen.json"
        if baseline_file.is_file():
            baseline = json.loads(baseline_file.read_text())
        else:
            auto_guard(deadline, reserve)
            _, tokenizer, model = load_offline_bert(checkpoint, device)
            started_eval = time.perf_counter()
            products = frozen_catalog(tokenizer, model)
            baseline = v5_monitor(data, monitor, monitor_negative, tokenizer, model, device,
                                  products=products, cutoffs=NEURAL_CUTOFFS)
            baseline["evaluation_seconds"] = time.perf_counter() - started_eval
            del model, products
            write_json(baseline_file, baseline)
        reserve = max(reserve, baseline["evaluation_seconds"] * 1.2)
        report["frozen_monitor"] = baseline

        def mine_frozen():
            auto_guard(deadline, reserve)
            _, tokenizer, model = load_offline_bert(checkpoint, device)
            return dense_negative_pool(data, screen, tokenizer, model, device, count,
                                       frozen_catalog(tokenizer, model))

        for i, config in enumerate(configs, 1):
            name = f"trial-{i}"
            source, _, num = config
            if source == "random":
                negatives = sample_random_negatives(data["labels"][screen], len(data["documents"]),
                                                     num, settings.SEED)
            else:
                negatives = cached_negative_pool(folder / "frozen_negatives.npy", data, screen, count,
                                                 mine_frozen)[:, :num]
            run_trial(name, config, screen, negatives, baseline)
            del negatives

        winner = best_trial()
        promotion_state = report["trials"].get("promotion")
        if (winner and promotion_state is None) or (
                promotion_state and promotion_state["status"] == "running"
        ):
            screening_winner = report.get("promotion_source") or winner
            report["promotion_source"] = screening_winner
            publish()
            initial = folder / screening_winner / "best.pt"
            initial_id = auto_digest(initial)
            _, lr, num = report["trials"][screening_winner]["configuration"]

            def remine():
                auto_guard(deadline, 2 * reserve)
                _, tokenizer, model = load_offline_bert(checkpoint, device)
                saved = torch.load(initial, map_location="cpu", weights_only=True)
                model.load_state_dict(saved["model"])
                del saved
                return dense_negative_pool(data, promotion, tokenizer, model, device, num)

            negatives = cached_negative_pool(folder / f"promotion-{initial_id[:16]}.npy",
                                             data, promotion, num, remine)
            run_trial("promotion", ("remine", lr, num), promotion, negatives, baseline,
                      epochs=settings.AUTO_PROMOTION_EPOCHS, initial_path=initial)
            del negatives, remine

        winner = best_trial()
        dense_metrics = dense_path = None
        if winner:
            dense_path = folder / winner / "best.pt"
            evaluated = previous.get("best_dense")
            if evaluated and evaluated["trial"] == winner:
                report["best_dense"] = evaluated
                dense_metrics = evaluated["metrics"]
            else:
                auto_guard(deadline, reserve)
                saved = torch.load(dense_path, map_location="cpu", weights_only=True)
                if saved["fingerprint"] != key + winner:
                    raise ValueError("Selected checkpoint belongs to another experiment")
                _, tokenizer, model = load_offline_bert(checkpoint, device)
                model.load_state_dict(saved["model"])
                del saved
                started_eval = time.perf_counter()
                model.eval()
                products = encode_bert(data["documents"], tokenizer, model, device, "V5 final catalog")
                queries = encode_bert_queries(data["train"], validation, tokenizer, model, device,
                                              "V5 outer validation")
                ranked = rank_bert(queries, products, max(NEURAL_CUTOFFS), device, "V5 outer ranking")
                dense_metrics = evaluate(ranked, data["labels"][validation], len(products), NEURAL_CUTOFFS)
                report["best_dense"] = {"trial": winner, "checkpoint": str(dense_path),
                                        "metrics": dense_metrics,
                                        "inference_seconds": time.perf_counter() - started_eval}
                del products, queries, model
                publish()

            outer_frozen_file = folder / "frozen_outer.json"
            if outer_frozen_file.is_file():
                report["frozen_outer"] = json.loads(outer_frozen_file.read_text())
            else:
                auto_guard(deadline, reserve)
                started_eval = time.perf_counter()
                _, tokenizer, model = load_offline_bert(checkpoint, device)
                products = frozen_catalog(tokenizer, model)
                queries = encode_bert_queries(data["train"], validation, tokenizer, model, device,
                                              "Frozen outer validation")
                ranked = rank_bert(queries, products, max(NEURAL_CUTOFFS), device, "Frozen outer ranking")
                report["frozen_outer"] = {
                    "metrics": evaluate(ranked, data["labels"][validation], len(products), NEURAL_CUTOFFS),
                    "inference_seconds": time.perf_counter() - started_eval,
                }
                del products, queries, model
                write_json(outer_frozen_file, report["frozen_outer"])
                publish()

        auto_guard(deadline)
        vectorizer, _, index = build_bm25(data["documents"])
        rows = vectorizer.transform(query_text(data["train"][i]) for i in validation)
        ranked = rank_queries(rows, index, max(NEURAL_CUTOFFS), "V0 reference validation")
        v0_metrics = evaluate(ranked, data["labels"][validation], len(data["documents"]), NEURAL_CUTOFFS)
        choices, selected, historical = auto_final_models(output_dir, split_id, dense_metrics,
                                                         dense_path, v0_metrics)
        report.update(status="complete", final_selection=selected, final_choices=choices,
                      previous_validation=historical, v0_validation=v0_metrics,
                      recommendation=(
                          "Measure candidate coverage and apply the existing V3 reranker to the neural shortlist."
                          if dense_metrics and dense_metrics["Recall@10"] >= 0.10
                          else "Dense retrieval has not cleared the 10% threshold. Inspect representation "
                               "and negative-mining diagnostics before choosing a different neural architecture."
                      ))
    except AutoBudgetReached as error:
        if active_trial is not None:
            progress = folder / active_trial / "progress.json"
            if progress.is_file():
                report["trials"][active_trial].update(json.loads(progress.read_text()))
        report.update(status="budget_paused", recommendation="Rerun EXPERIMENT to resume.")
        report["problems"].append(str(error))
    except Exception as error:
        report.update(status="error", recommendation="Inspect the exception and retained checkpoints.")
        report["problems"].append(type(error).__name__)
        publish()
        raise
    publish()
    return report


def auto_submit(data, folder, report, checkpoint, device):
    method = report["final_selection"]
    choice = report["final_choices"][method]
    records = data["test"]
    documents = data["documents"]
    print(f"Generating FINAL predictions using {method}.", flush=True)
    if method in {"V0", "V3"}:
        vectorizer, _, index = build_bm25(documents)
        texts = vectorizer.transform(query_text(record) for record in records)
        if method == "V0":
            ranked = rank_queries(texts, index, settings.TOP_K, "Final BM25 test")
        else:
            trained = torch.load(choice["checkpoint"], map_location="cpu", weights_only=True)
            config = trained["signature"]["configuration"]
            if (trained["signature"]["split_id"] != report["split_id"]
                    or config["checkpoint"] != checkpoint.name
                    or config != choice["configuration"]
                    or trained["state"]["epoch"] < config["epochs"]
                    or config["max_length"] != settings.V3_MAX_LENGTH
                    or config["bm25"] != {"k1": settings.K1, "b": settings.B, "epsilon": settings.EPSILON}):
                raise ValueError("V3 checkpoint does not match the validated configuration")
            _, tokenizer, encoder = load_offline_bert(checkpoint, device)
            model = BertReranker(encoder).to(device)
            model.load_state_dict(trained["model"])
            del trained
            shortlist = rank_queries(texts, index, config["candidates"], "Final V3 candidates")
            ranked = rerank_v3(records, shortlist, documents, tokenizer, model, device,
                               "Final V3 reranking")
    else:
        trained = torch.load(choice["checkpoint"], map_location="cpu", weights_only=True)
        if not trained["fingerprint"].startswith(report["fingerprint"]):
            raise ValueError("V5 checkpoint does not match the selected experiment")
        _, tokenizer, model = load_offline_bert(checkpoint, device)
        model.load_state_dict(trained["model"])
        del trained
        model.eval()
        products = encode_bert(documents, tokenizer, model, device, "Final V5 catalog")
        queries = encode_bert_queries(records, np.arange(len(records)), tokenizer, model,
                                      device, "Final V5 test reviews")
        ranked = rank_bert(queries, products, settings.TOP_K, device, "Final V5 ranking")
    submission = folder / "final" / settings.SUBMISSION_NAME
    write_submission(submission, data["test_ids"], ranked[:, :settings.TOP_K], data["item_ids"])
    result = {"mode": "FINAL", "status": "complete", "method": method,
              "validation_recall_at_10": choice["recall_at_10"], "submission": str(submission)}
    write_json(folder / "final.json", result)
    return result
