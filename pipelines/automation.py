"""Bounded V5 sweeps, resume, experiment selection, and final inference."""

from pathlib import Path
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
from .v5 import mine_v5_negatives, v5_group_logits, v5_monitor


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
    scores = np.array([0.3, 0.1, 0.3, 0.5])
    assert top_k(scores, 3).tolist() == [3, 0, 2]
    check_rankings(np.array([[2, 0, 1]]), 1, 3, 4)
    try:
        check_rankings(np.array([[0, 0, 1]]), 1, 3, 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate product accepted")


def auto_cache_negatives(path, data, train, monitor):
    from zipfile import BadZipFile

    count = max(config[1] for config in settings.AUTO_CONFIGS)
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as cached:
                arrays = cached["training"], cached["monitor"]
            for rows, arr in zip((train, monitor), arrays):
                if (arr.shape != (len(rows), count) or arr.dtype.kind not in "iu"
                        or np.any(arr < 0) or np.any(arr >= len(data["documents"]))
                        or np.any(arr == data["labels"][rows, None])
                        or np.any(np.diff(np.sort(arr, axis=1), axis=1) == 0)):
                    raise ValueError("Invalid cached negatives")
            return arrays
        except (ValueError, KeyError, OSError, EOFError, BadZipFile):
            print("Rebuilding invalid candidate cache.")
    vectorizer, _, index = build_bm25(data["documents"])
    arrays = (
        mine_v5_negatives(data, train, vectorizer, index, "Automation training negatives", count),
        mine_v5_negatives(data, monitor, vectorizer, index, "Automation monitor negatives", count),
    )
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, training=arrays[0], monitor=arrays[1])
    temporary.replace(path)
    return arrays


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
                     reserve, smoke=False):
    lr, count = config
    torch.manual_seed(settings.SEED)
    _, tokenizer, model = load_offline_bert(checkpoint, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    order = np.random.default_rng(settings.SEED).permutation(len(train))
    steps = (len(order) + settings.V5_BATCH - 1) // settings.V5_BATCH
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / max(1, round(steps * .06)),
                                    max(0, (steps - step) / max(1, round(steps * .94))))
    )
    recent = folder / "resume.pt"
    best_path = folder / "best.pt"
    state = {"step": 0, "trajectory": [], "no_progress": 0, "bad_checks": 0,
             "loss_sum": 0.0, "grad_sum": 0.0, "window": 0, "training_seconds": 0.0,
             "status": "running"}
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
        point = v5_monitor(data, monitor, monitor_negatives, tokenizer, model, device)
        reserve = max(reserve, point["evaluation_seconds"] * 1.2)
        point.update(step=state["step"], training_loss=state["loss_sum"] / state["window"],
                     mean_gradient_norm=state["grad_sum"] / state["window"])
        point["flags"] = auto_detect_degradation(point, baseline)
        scores = auto_trial_score(point)
        original = auto_trial_score(baseline)
        # A candidate must improve Recall@200 while keeping both practical cutoffs.
        eligible = scores[0] > original[0] and scores[1] >= original[1] and scores[2] >= original[2]
        prior = [auto_trial_score(p) for p in state["trajectory"] if p["eligible"]]
        improved = eligible and not point["flags"] and (not prior or scores > max(prior))
        point["eligible"] = eligible and not point["flags"]
        if improved:
            auto_checkpoint(best_path, {"fingerprint": fingerprint, "point": point,
                                        "model": model.state_dict(), "config": [lr, count]})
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
            logits = v5_group_logits(data, train[selected], negatives[selected], tokenizer, model,
                                     device, count=count)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(len(selected), dtype=torch.long, device=device)
            )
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
        raise ValueError("Choose SMOKE, EXPERIMENT, or FINAL for AUTO")
    if not (settings.AUTO_BUDGET_MINUTES > 0 and settings.AUTO_CONFIGS and settings.AUTO_TRAIN_QUERIES > 0
            and settings.AUTO_MONITOR_QUERIES > 0 and settings.AUTO_RECOVERY_STEPS > 0 and settings.AUTO_PATIENCE > 0
            and all(lr > 0 and count >= 2 for lr, count in settings.AUTO_CONFIGS)):
        raise ValueError("Invalid AUTO configuration")
    started = time.monotonic()
    deadline = started + settings.AUTO_BUDGET_MINUTES * 60
    auto_check()
    device = bert_device(device_setting)
    checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint else None
    if checkpoint is None or not checkpoint.is_dir():
        raise ValueError("Set BERT_MODEL_DIR to the approved local BERT folder")
    data = load_data(data_dir)
    train, validation, split_id = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if mode == "FINAL" and verify_course_sizes:
        check_course_counts(data["stats"])
    rng = np.random.default_rng(settings.SEED)
    all_train = rng.permutation(train)[:settings.AUTO_TRAIN_QUERIES]
    monitor = np.sort(rng.choice(validation, min(settings.AUTO_MONITOR_QUERIES, len(validation)),
                                 replace=False))
    model_files = {file.name: auto_digest(file) for file in sorted(checkpoint.iterdir())
                   if file.is_file() and file.suffix in {".json", ".txt", ".safetensors", ".bin"}}
    signature = {"version": 1, "split": split_id, "seed": settings.SEED,
                 "data": {name: auto_digest(data_dir / name) for name in
                          ("catalog.json", "train_gold.json", "category_taxonomy.txt")},
                 "model": model_files, "device": str(device),
                 "configuration": [settings.AUTO_CONFIGS, settings.AUTO_TRAIN_QUERIES, settings.AUTO_MONITOR_QUERIES,
                                   settings.V5_BATCH, settings.V5_TEMPERATURE, settings.BERT_MAX_LENGTH, settings.AUTO_PATIENCE,
                                   settings.K1, settings.B, settings.EPSILON]}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    folder = output_dir / "auto" / key[:16]
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / "report.json"
    if mode == "FINAL":
        if not report_path.is_file():
            raise ValueError("Run AUTO EXPERIMENT with the same settings before FINAL")
        previous = json.loads(report_path.read_text())
        if previous.get("status") != "complete" or previous.get("fingerprint") != key:
            raise ValueError("AUTO EXPERIMENT has not completed for these inputs")
        return auto_submit(data, folder, previous, checkpoint, device)

    if mode == "SMOKE":
        train_rows = all_train[:3 * settings.V5_BATCH]
        negative, held_out = auto_cache_negatives(folder / "smoke_candidates.npz", data,
                                                 train_rows, monitor[:8])
        state = auto_train_trial(data, train_rows, monitor[:8], negative[:, :settings.AUTO_CONFIGS[0][1]],
                                 held_out, checkpoint, device, settings.AUTO_CONFIGS[0], folder / "smoke",
                                 key, None, deadline, 0, smoke=True)
        report = {"mode": mode, "status": state["status"], "split_id": split_id,
                  "dataset_statistics": data["stats"], "training": state,
                  "runtime_seconds": time.monotonic() - started}
        write_json(folder / "smoke.json", report)
        return report

    previous = json.loads(report_path.read_text()) if report_path.is_file() else {}
    if previous.get("status") == "complete" and previous.get("fingerprint") == key:
        print(f"Reusing completed experiment report: {report_path}")
        return previous
    report = {"mode": mode, "fingerprint": key, "split_id": split_id, "status": "running",
              "dataset_statistics": data["stats"], "trials": previous.get("trials", {}),
              "problems": previous.get("problems", []), "training_queries": len(all_train),
              "monitor_queries": len(monitor), "runtime_seconds": 0.0}
    reserve = settings.AUTO_MONITOR_RESERVE_SECONDS

    def publish():
        report["runtime_seconds"] = previous.get("runtime_seconds", 0) + time.monotonic() - started
        write_json(report_path, report)

    try:
        publish()
        audit_path = settings.V2_AUDIT_CHECKPOINT
        audit_status = previous.get("v2_audit")
        if settings.AUTO_RUN_V2_AUDIT and audit_path.is_file():
            audit_key = auto_digest(audit_path)
            audit_file = folder / f"v2-audit-{audit_key[:16]}.json"
            if not audit_file.is_file():
                auto_guard(deadline, 2 * reserve)
                try:
                    audit = run_v2_audit(data_dir, folder, checkpoint, audit_path, str(device))
                    write_json(audit_file, audit)
                except (ValueError, RuntimeError, OSError) as error:
                    if isinstance(error, AutoBudgetReached):
                        raise
                    write_json(audit_file, {"status": "incompatible_or_failed",
                                            "error_type": type(error).__name__})
            audit_status = str(audit_file)
        report["v2_audit"] = audit_status or "V2 checkpoint unavailable or audit disabled"
        auto_guard(deadline)
        negatives, held_out = auto_cache_negatives(folder / "candidates.npz", data, all_train, monitor)
        baseline_file = folder / "frozen.json"
        if baseline_file.is_file():
            baseline = json.loads(baseline_file.read_text())
        else:
            auto_guard(deadline, reserve)
            _, tokenizer, model = load_offline_bert(checkpoint, device)
            baseline = v5_monitor(data, monitor, held_out[:, :settings.AUTO_CONFIGS[0][1]],
                                  tokenizer, model, device)
            del model
            write_json(baseline_file, baseline)
        reserve = max(reserve, baseline["evaluation_seconds"] * 1.2)
        report["frozen_monitor"] = baseline
        for i, config in enumerate(settings.AUTO_CONFIGS, 1):
            name = f"trial-{i}"
            target = folder / name
            if report["trials"].get(name, {}).get("status") not in {
                "complete", "early_stopped", "rejected_nonfinite_loss",
                "rejected_nonfinite_gradients", "rejected_zero_gradient"
            }:
                auto_guard(deadline, reserve)
                print(f"Starting {name}: LR={config[0]:g}, hard negatives={config[1]}.", flush=True)
                report["trials"][name] = {"configuration": list(config), "status": "running"}
                publish()
                state = auto_train_trial(data, all_train, monitor, negatives[:, :config[1]],
                                         held_out[:, :config[1]], checkpoint, device, config, target,
                                         key + name, baseline, deadline, reserve)
                report["trials"][name] = {"configuration": list(config), **state}
                publish()

        eligible = []
        for name, trial in report["trials"].items():
            points = [point for point in trial["trajectory"] if point["eligible"]]
            if points and trial["status"] in {"complete", "early_stopped"}:
                eligible.append((max(map(auto_trial_score, points)), name))
        dense_metrics = dense_path = None
        if eligible:
            auto_guard(deadline, reserve)
            _, winner = max(eligible, key=lambda entry: entry[0])
            dense_path = folder / winner / "best.pt"
            saved = torch.load(dense_path, map_location="cpu", weights_only=True)
            if saved["fingerprint"] != key + winner:
                raise ValueError("Selected checkpoint belongs to another experiment")
            _, tokenizer, model = load_offline_bert(checkpoint, device)
            model.load_state_dict(saved["model"])
            del saved
            model.eval()
            products = encode_bert(data["documents"], tokenizer, model, device, "Best dense catalog")
            queries = encode_bert_queries(data["train"], validation, tokenizer, model, device,
                                          "Best dense full validation")
            ranked = rank_bert(queries, products, max(settings.CUTOFFS), device, "Best dense ranking")
            dense_metrics = evaluate(ranked, data["labels"][validation], len(products))
            report["best_dense"] = {"trial": winner, "checkpoint": str(dense_path),
                                    "metrics": dense_metrics}

        auto_guard(deadline)
        vectorizer, _, index = build_bm25(data["documents"])
        rows = vectorizer.transform(query_text(data["train"][i]) for i in validation)
        ranked = rank_queries(rows, index, max(settings.CUTOFFS), "V0 full validation comparison")
        v0_metrics = evaluate(ranked, data["labels"][validation], len(data["documents"]))
        choices, winner, historical = auto_final_models(output_dir, split_id, dense_metrics,
                                                       dense_path, v0_metrics)
        report.update(status="complete", final_selection=winner, final_choices=choices,
                      previous_validation=historical, v0_validation=v0_metrics,
                      recommendation=(
                          "Measure unique dense positives and hybrid shortlist coverage before reranking."
                          if dense_metrics and dense_metrics["Recall@200"] > v0_metrics["Recall@200"]
                          else "Prioritize V6 field-weighted BM25 and character TF-IDF. "
                               "Advance dense retrieval only if it adds complementary correct candidates."
                      ))
    except AutoBudgetReached as error:
        if 'name' in locals():
            progress = folder / name / "progress.json"
            if report["trials"].get(name, {}).get("status") == "running" and progress.is_file():
                report["trials"][name].update(json.loads(progress.read_text()))
        report.update(status="budget_paused", recommendation="Rerun EXPERIMENT to resume.")
        report["problems"].append(str(error))
    except Exception as error:
        report.update(status="error", recommendation="Inspect the exception and retained checkpoints.")
        report["problems"].append(type(error).__name__)
        publish()
        raise
    publish()
    write_json(output_dir / "auto" / "latest.json", {"report": str(report_path), "status": report["status"]})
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
