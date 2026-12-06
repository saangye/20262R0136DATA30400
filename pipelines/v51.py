"""Single, resumable V5.1 run with full-fold, epoch-level checkpoint selection."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from .automation import AutoBudgetReached, auto_check, auto_checkpoint, auto_digest, auto_guard, auto_smoke
from .bert import bert_device, encode_bert, encode_bert_queries, load_offline_bert, rank_bert
from .common import (
    check_course_counts, load_data, register_experiment, settings, validation_split, write_json,
    write_submission,
)
from .v5 import sample_random_negatives, v5_monitor, v5_optimizer, v5_update


CUTOFFS = (10, 50, 100, 200, 500, 1000)
PEAK_LR = 2e-5
NEGATIVES = 8
EPOCHS = 3
V5_SPLIT = "product-grouped-42-65da12723c06f9e17362cfed8149b0336a89f231ceeacf6d2621d0d9ad5934d4"
V5_REFERENCE = {"Recall@10": 0.24775, "Recall@50": 0.5065, "Recall@100": 0.6385,
                "Recall@200": 0.7625, "Recall@500": 0.8925}
CONFIRMED_SCORES = {
    "V0": (0.12325, 0.12800),
    "V1": (0.01500, 0.01822),
    "V3": (0.18150, None),
    "V5": (V5_REFERENCE["Recall@10"], 0.27092),
    "V5.1": (0.40750, 0.44707),
}


def record_v5_result(path):
    """Retain unrelated registry rows and preserve any existing V5 metadata."""
    registry = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    entry = registry.setdefault("V5", {})
    entry.setdefault("experiment_id", "V5")
    entry.setdefault("method", "Supervised BERT dense retrieval")
    entry.setdefault("seed", 42)
    entry.setdefault("split_id", V5_SPLIT)
    entry.setdefault("validation_queries", 4000)
    entry["metrics"] = {**(entry.get("metrics") or {}), **V5_REFERENCE}
    entry["kaggle_public_recall_at_10"] = CONFIRMED_SCORES["V5"][1]
    write_json(path, registry)


def selection_key(metrics):
    return tuple(metrics[k] for k in ("Recall@10", "Recall@200", "Recall@500"))


def allow_epoch_three(first, second):
    r10, r200, r500 = (b - a for a, b in zip(selection_key(first), selection_key(second)))
    # At 4,000 queries: +20 top-10 hits, or +40 candidate hits with small loss tolerances.
    tolerance = 1e-12
    top10_gain = (r10 >= 0.005 - tolerance and min(r200, r500) >= -0.005 - tolerance)
    coverage_gain = (max(r200, r500) >= 0.01 - tolerance
                     and min(r200, r500) >= -0.005 - tolerance and r10 >= -0.0025 - tolerance)
    return top10_gain or coverage_gain


def collapse_detected(point):
    if point["metrics"]["Recall@200"] >= 0.02:
        return False
    tight = any(
        (features["mean_off_diagonal_cosine"] or 0) >= 0.995
        and features["mean_coordinate_variance"] <= 1e-5
        for features in (point["query_embeddings"], point["catalog_embeddings"])
    )
    return tight or point["most_frequent_top1_share"] >= 0.5


def run_v51(data_dir, output_dir, mode, checkpoint, device_setting, *, verify_course_sizes=True):
    if mode not in {"SMOKE", "EXPERIMENT", "FINAL"}:
        raise ValueError("Choose SMOKE, EXPERIMENT, or FINAL for V5.1")
    if settings.V51_BUDGET_MINUTES <= 0 or settings.AUTO_RECOVERY_STEPS < 1 or settings.V5_BATCH < 1:
        raise ValueError("V5.1 requires a positive budget, batch size, and recovery interval")
    started = time.monotonic()
    deadline = started + settings.V51_BUDGET_MINUTES * 60
    auto_check()
    device = bert_device(device_setting)
    checkpoint = Path(checkpoint).expanduser().resolve() if checkpoint else None
    if checkpoint is None or not checkpoint.is_dir():
        raise ValueError("Set BERT_MODEL_DIR to the approved local BERT directory")
    if mode == "SMOKE":
        return auto_smoke(output_dir, checkpoint, device, deadline,
                          config=("random", PEAK_LR, NEGATIVES), report_root=output_dir / "V5.1")

    data = load_data(data_dir)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, validation, split_id = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if verify_course_sizes and (split_id != V5_SPLIT or len(train) != 16000 or len(validation) != 4000):
        raise ValueError("V5.1 requires the existing 16,000/4,000 validation split")
    use_bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    config = {
        "base_checkpoint": checkpoint.name, "device": str(device),
        "training_precision": "bfloat16" if use_bf16 else "float32",
        "seed": settings.SEED, "peak_learning_rate": PEAK_LR, "max_epochs": EPOCHS,
        "batch_size": settings.V5_BATCH, "temperature": settings.V5_TEMPERATURE,
        "max_tokens": settings.BERT_MAX_LENGTH, "random_negatives": NEGATIVES,
        "objective": "V5 listwise cross-entropy with distinct in-batch products",
        "optimizer": "AdamW, gradient clipping at 1.0",
        "schedule": "V5 linear warmup (~6%) and decay over the three-epoch horizon",
        "checkpoint_order": ["Recall@10", "Recall@200", "Recall@500"],
        "epoch_three_rule": {
            "recall_at_10_gain": 0.005, "candidate_gain": 0.01,
            "max_candidate_drop": 0.005, "max_top10_drop_for_candidate_gain": 0.0025,
        },
    }
    identity = {
        "version": 1, "configuration": config, "split_id": split_id, "fields": settings.FIELDS,
        "data": {name: auto_digest(data_dir / name)
                 for name in ("catalog.json", "train_gold.json", "category_taxonomy.txt")},
        "weights": {file.name: auto_digest(file) for file in sorted(checkpoint.iterdir())
                    if file.is_file() and file.suffix in {".json", ".txt", ".safetensors", ".bin"}},
        "torch": str(torch.__version__), "transformers": version("transformers"),
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = output_dir / "V5.1" / fingerprint[:16]
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    registry_path = output_dir / "experiment_registry.json"
    record_v5_result(registry_path)
    best_path = folder / "best.pt"
    if mode == "FINAL":
        if report.get("status") != "complete" or not report.get("best_epoch"):
            raise ValueError("Complete V5.1 EXPERIMENT before generating predictions")
        return final_v51(data, checkpoint, device, folder, fingerprint, report, registry_path)
    if report.get("status") == "complete":
        register_experiment(registry_path, report)
        return report

    steps_per_epoch = (len(train) + settings.V5_BATCH - 1) // settings.V5_BATCH
    _, tokenizer, model = load_offline_bert(checkpoint, device)
    optimizer, schedule = v5_optimizer(model, PEAK_LR, EPOCHS * steps_per_epoch)
    resume = folder / "resume.pt"
    epoch = {"index": 0, "next_batch": 0, "loss": 0.0, "norm": 0.0,
             "examples": 0, "seconds": 0.0, "peak_bytes": None}
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Incompatible V5.1 recovery checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["scheduler"])
        epoch, report = saved["epoch"], saved["report"]
        del saved
        print(f"Resuming V5.1 epoch {epoch['index'] + 1}, batch {epoch['next_batch']}.")
    else:
        report = {
            "experiment_id": "V5.1", "method": "Full-scale BERT learning to rank",
            "mode": "EXPERIMENT", "fingerprint": fingerprint, "configuration": config,
            "split_id": split_id, "seed": settings.SEED, "training_queries": len(train),
            "validation_queries": len(validation), "epochs": [], "metrics": None,
            "best_epoch": None, "kaggle_public_recall_at_10": None, "submission": None,
            "training_seconds": 0.0, "validation_inference_seconds": 0.0,
            "test_inference_seconds": None, "peak_cuda_allocated_bytes": None,
            "artifacts": {"report": str(report_path), "recovery": str(resume)},
            "v5_reference": V5_REFERENCE,
        }

    report.update(status="running", decision="Training or full-fold validation in progress.")
    write_json(report_path, report)
    write_json(output_dir / "V5.1" / "latest.json", {"report": str(report_path)})
    print(f"V5.1: {len(train):,} training queries, {len(validation):,} validation queries. "
          f"Report: {report_path}", flush=True)

    def checkpoint_progress():
        if device.type == "cuda":
            epoch["peak_bytes"] = max(epoch["peak_bytes"] or 0, torch.cuda.max_memory_allocated(device))
            report["peak_cuda_allocated_bytes"] = max(report["peak_cuda_allocated_bytes"] or 0,
                                                     epoch["peak_bytes"])
        auto_checkpoint(resume, {"fingerprint": fingerprint, "model": model.state_dict(),
                                 "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
                                 "epoch": epoch, "report": report})
        write_json(report_path, report)

    negatives_val = sample_random_negatives(data["labels"][validation], len(data["documents"]),
                                            NEGATIVES, settings.SEED + EPOCHS)
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        while epoch["index"] < EPOCHS:
            auto_guard(deadline)
            index = epoch["index"]
            rows = np.random.default_rng(settings.SEED + index).permutation(train)
            negatives = sample_random_negatives(data["labels"][rows], len(data["documents"]),
                                                NEGATIVES, settings.SEED + 100 + index)
            failed = None
            for batch in tqdm(range(epoch["next_batch"], steps_per_epoch), desc=f"V5.1 epoch {index + 1}"):
                auto_guard(deadline)
                start = batch * settings.V5_BATCH
                finish = start + settings.V5_BATCH
                torch.manual_seed(settings.SEED + index * steps_per_epoch + batch)
                begin = time.perf_counter()
                loss, norm, failed = v5_update(data, rows[start:finish], negatives[start:finish],
                                              tokenizer, model, device, optimizer, schedule,
                                              use_bf16=use_bf16)
                duration = time.perf_counter() - begin
                report["training_seconds"] += duration
                epoch["seconds"] += duration
                if failed:
                    break
                count = len(rows[start:finish])
                epoch["loss"] += loss * count
                epoch["norm"] += norm * count
                epoch["examples"] += count
                epoch["next_batch"] = batch + 1
                if epoch["next_batch"] % settings.AUTO_RECOVERY_STEPS == 0:
                    checkpoint_progress()
            if failed:
                report["decision"] = f"Stopped in epoch {index + 1}: {failed}."
                break

            optimizer.zero_grad(set_to_none=True)
            checkpoint_progress()
            reserve = max(300, (report["epochs"][-1]["evaluation_seconds"] * 1.2
                                if report["epochs"] else 0))
            if not verify_course_sizes:
                reserve = 0
            auto_guard(deadline, reserve)
            point = v5_monitor(data, validation, negatives_val, tokenizer, model, device, cutoffs=CUTOFFS)
            point.update(epoch=index + 1, training_loss=epoch["loss"] / epoch["examples"],
                         mean_gradient_norm=epoch["norm"] / epoch["examples"],
                         training_seconds=epoch["seconds"], peak_cuda_allocated_bytes=epoch["peak_bytes"])
            report["validation_inference_seconds"] += point["evaluation_seconds"]
            point["collapse_detected"] = collapse_detected(point)
            report["epochs"].append(point)
            metrics = point["metrics"]
            if not point["collapse_detected"] and (
                    report["metrics"] is None or selection_key(metrics) > selection_key(report["metrics"])):
                auto_checkpoint(best_path, {"fingerprint": fingerprint, "epoch": index + 1,
                                            "model": model.state_dict()})
                report["metrics"], report["best_epoch"] = metrics, index + 1
                report["artifacts"]["checkpoint"] = str(best_path)
            print(f"Epoch {index + 1}: {metrics}", flush=True)

            if point["collapse_detected"]:
                report["decision"] = f"Stopped after epoch {index + 1}: clear retrieval and embedding collapse."
                break
            if index == 1 and not allow_epoch_three(report["epochs"][0]["metrics"], metrics):
                report["decision"] = "Stopped after epoch 2: improvement did not meet the predeclared thresholds."
                break
            if index == 1:
                report["decision"] = "Epoch 2 met the predeclared improvement thresholds. Continuing to epoch 3."
            epoch = {"index": index + 1, "next_batch": 0, "loss": 0.0, "norm": 0.0,
                     "examples": 0, "seconds": 0.0, "peak_bytes": None}
            checkpoint_progress()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
        else:
            report["decision"] = "Completed all three epochs after epoch 2 met the advancement criteria."
        report["status"] = "complete" if report["best_epoch"] else "failed"
    except AutoBudgetReached:
        report.update(status="budget_paused", decision="Budget reached. Resume EXPERIMENT with the same settings.")
    if report["metrics"] is not None:
        report["delta_vs_v5"] = {key: report["metrics"][key] - value for key, value in V5_REFERENCE.items()}
        report["remaining_bottlenecks"] = {
            "gold_missing_at_200": 1 - report["metrics"]["Recall@200"],
            "gold_missing_at_500": 1 - report["metrics"]["Recall@500"],
            "gold_in_top_200_but_outside_top_10":
                report["metrics"]["Recall@200"] - report["metrics"]["Recall@10"],
        }
        report["recommendation"] = (
            "Test the existing reranker on V6 neural candidates and measure conditional Recall@10."
            if report["metrics"]["Recall@200"] > V5_REFERENCE["Recall@200"]
            else "Compare the V5 and V5.1 shortlists before selecting the neural candidate generator for V6."
        )
    checkpoint_progress()
    if report["status"] == "complete":
        register_experiment(registry_path, report)
        write_json(report_path, report)
    return report


def final_v51(data, checkpoint, device, folder, fingerprint, report, registry_path):
    started = time.perf_counter()
    saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if saved["fingerprint"] != fingerprint or saved["epoch"] != report["best_epoch"]:
        raise ValueError("V5.1 best checkpoint does not match the completed report")
    _, tokenizer, model = load_offline_bert(checkpoint, device)
    model.load_state_dict(saved["model"])
    del saved
    model.eval()
    products = encode_bert(data["documents"], tokenizer, model, device, "V5.1 final catalog")
    queries = encode_bert_queries(data["test"], np.arange(len(data["test_ids"])),
                                  tokenizer, model, device, "V5.1 test reviews")
    ranked = rank_bert(queries, products, settings.TOP_K, device, "V5.1 final ranking")
    submission = folder / "final" / settings.SUBMISSION_NAME
    write_submission(submission, data["test_ids"], ranked, data["item_ids"])
    report.update(submission=str(submission), test_inference_seconds=time.perf_counter() - started)
    register_experiment(registry_path, report)
    write_json(folder / "report.json", report)
    result = {"experiment_id": "V5.1", "mode": "FINAL", "status": "complete",
              "best_epoch": report["best_epoch"], "metrics": report["metrics"],
              "submission": str(submission), "test_inference_seconds": report["test_inference_seconds"]}
    write_json(folder / "final.json", result)
    return result
