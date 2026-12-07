"""Continue the V6.3 epoch-2 cross-encoder with a conservative new LR schedule."""

import hashlib
import json
import math
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .automation import AutoBudgetReached, auto_digest, auto_guard
from .balanced import tokenize_products
from .bert import bert_device, encode_bert, load_offline_bert
from .common import check_course_counts, load_data, settings, validation_split, write_json
from .semantic_reviews import SemanticForward, prepare_sentences, split_reviews
from .v6 import compare_depths, load_reranker
from .v62 import DEPTHS, fingerprint, frozen_candidates, retrieval_cache, score_cache, train_epochs, training_step
from .v63 import final, frozen_encoder, load_cross, semantic_products
from .v51 import V5_SPLIT


V63_KAGGLE_AT_100 = .66351


def read_json(path):
    return json.loads(path.read_text())


def continuation_optimizer(model, recovery, source, checkpoint, learning_rate, steps):
    """Reuse matching AdamW moments, then start a dedicated continuation decay."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, foreach=False)
    audit = {"optimizer_moments_reused": False, "source_end_lr": None, "source_scheduler_step": None,
             "recovery_file": str(recovery), "initial_lr": learning_rate,
             "schedule": "linear decay to zero over epochs 3 and 4, without warm-up"}
    saved = None
    if recovery is not None and recovery.is_file():
        try:
            saved = torch.load(recovery, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            audit["recovery_error"] = type(error).__name__
    if saved is not None:
        saved_state = saved.get("state", {})
        old_scheduler = saved.get("scheduler") or {}
        old_optimizer = saved.get("optimizer") or {}
        if saved.get("fingerprint") == source["fingerprint"]:
            audit["source_scheduler_step"] = old_scheduler.get("last_epoch")
            if old_optimizer.get("param_groups"):
                audit["source_end_lr"] = old_optimizer["param_groups"][0]["lr"]
            old_weights = saved.get("model", {})
            target = checkpoint["model"]
            aligned = (saved_state.get("epoch") == 2 and saved_state.get("step") == 0
                       and old_scheduler.get("last_epoch") == steps
                       and old_weights.keys() == target.keys()
                       and all(torch.equal(old_weights[k], weight) for k, weight in target.items()))
            if aligned and old_optimizer.get("state"):
                optimizer.load_state_dict(old_optimizer)
                audit["optimizer_moments_reused"] = True
        del saved
    audit["method"] = ("matched AdamW moments with a new continuation schedule"
                       if audit["optimizer_moments_reused"] else
                       "checkpoint-based continued fine-tuning with fresh AdamW moments")
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] = learning_rate
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0., 1. - step / steps))
    return (optimizer, scheduler), audit


def run_v64(data_dir, output_dir, mode, checkpoint, device_setting, *, verify_course_sizes=True):
    if mode not in {"SMOKE", "EXPERIMENT", "FINAL"}:
        raise ValueError("Choose SMOKE, EXPERIMENT, or FINAL for V6.4")
    base = Path(checkpoint).expanduser().resolve()
    device = bert_device(device_setting)
    bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    lr = float(settings.V64_LEARNING_RATE)
    depth = settings.V64_FINAL_DEPTH
    if not math.isfinite(lr) or lr <= 0 or settings.V64_BUDGET_MINUTES <= 0 or depth not in DEPTHS:
        raise ValueError("V6.4 requires a positive learning rate and budget, and a supported FINAL depth")
    if mode == "SMOKE":
        return continuation_smoke(output_dir, base, device, bf16, lr)

    started = time.monotonic()
    deadline = started + 60 * settings.V64_BUDGET_MINUTES
    parent_checkpoint = Path(settings.V64_SOURCE_CHECKPOINT).expanduser()
    if parent_checkpoint.name != "best.pt":
        raise ValueError("V64_SOURCE_CHECKPOINT must point to the V6.3 cross/best.pt")
    parent = parent_checkpoint.parent.parent
    source = read_json(parent / "report.json")
    if source.get("status") != "complete" or source.get("best_epoch") != 2:
        raise ValueError("V6.4 requires the completed V6.3 epoch-2 best checkpoint")
    if source["v7"]["selection"]["generator"] != "V5.1":
        raise ValueError("V6.4 requires V6.3 to have selected frozen V5.1")
    config = source["configuration"]
    runtime = source["benchmark"]["v63"]
    forward = SemanticForward(config["prefix_fraction"])
    retriever = Path(settings.V6_RETRIEVER).expanduser()
    retriever_report = read_json(retriever.parent / "report.json")
    data = load_data(data_dir, include_product_fields=True)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, val, split = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if split != source["split_id"] or (verify_course_sizes and
            (split != V5_SPLIT or settings.SEED != 42 or (len(train), len(val)) != (16000, 4000))):
        raise ValueError("V6.4 requires V6.3's original split and seed")
    proxy = np.sort(np.random.default_rng(settings.SEED).choice(len(val), min(256, len(val)), replace=False))
    proxy_hash = hashlib.sha256(proxy.astype("<i8").tobytes()).hexdigest()
    identity, cache = retrieval_cache(data_dir, output_dir, base, retriever, split, device)
    if (proxy_hash != config["proxy_hash"] or bf16 != config["bf16"]
            or fingerprint({"retrieval": identity, "configuration": config}) != source["fingerprint"]):
        raise ValueError("V6.4 needs the source environment, retriever, precision and validation proxy")
    baseline = next(epoch for epoch in source["epochs"] if epoch["epoch"] == 2)
    size = len(data["documents"])
    width = min(config["initial_depth"], size)
    depths = tuple(sorted({min(size, k) for k in DEPTHS}))
    full_depths = tuple(sorted({min(size, k) for k in (100, 200)}))
    baseline_fused = next(row for row in baseline["results"] if
                          row["method"] == "fusion" and row["depth"] == max(depths))
    key = fingerprint({"version": 1, "source": source["fingerprint"], "weights": auto_digest(parent_checkpoint),
                       "schedule": "linear", "initial_lr": lr, "epochs": [3, 4]})
    folder = output_dir / "V6.4" / key[:16]
    path = folder / "report.json"
    report = read_json(path) if path.is_file() else {
        "experiment_id": "V6.4", "mode": "EXPERIMENT", "fingerprint": key, "split_id": split,
        "configuration": {**config, "continuation_epochs": [3, 4], "continuation_initial_lr": lr,
                          "checkpoint_selection": "Highest fused proxy Recall@10 at depth 200; earliest wins ties"},
        "source_epoch_2": baseline, "v63_full_validation": source["full_validation"],
        "v63_public_kaggle_recall_at_10_depth_100": V63_KAGGLE_AT_100, "v7": source["v7"],
        "benchmark": source["benchmark"], "epochs": [], "best_epoch": 2, "training_seconds": 0.,
        "best_proxy_recall_at_10": baseline_fused["Recall@10"],
        "artifacts": {"checkpoint": str(parent_checkpoint), "source": str(parent_checkpoint),
                      "report": str(path), "resume": str(folder / "cross" / "resume.pt")},
    }
    cross = folder / "cross"
    if mode == "FINAL":
        if report.get("status") != "complete":
            raise ValueError("Complete V6.4 EXPERIMENT before FINAL")
        selected = (parent_checkpoint.parent, source) if report["best_epoch"] == 2 else (cross, report)
        return final(folder, report, data, data_dir, cache, base, retriever, retriever_report, device,
                     bf16, width, depth, forward, deadline, started, parent_folder=parent, model_report=selected)
    if report.get("status") == "complete":
        return report
    elapsed = report.get("runtime_seconds", 0.)

    def publish(status="running"):
        report.update(status=status, runtime_seconds=elapsed + time.monotonic() - started)
        write_json(path, report)
        write_json(output_dir / "V6.4" / "latest.json", {"status": status, "report": str(path)})

    try:
        train_rate = baseline["training_pairs_per_second"]
        proxy_rate = baseline["throughput"]["pairs_per_second"]
        full_rate = source["full_validation_throughput"]["pairs_per_second"]
        report["estimated_seconds"] = {
            "training": 2 * len(train) * 9 / train_rate,
            "proxy": 2 * len(proxy) * max(depths) / proxy_rate,
            "full_validation_if_improved": len(val) * max(full_depths) / full_rate,
        }
        estimates = report["estimated_seconds"]
        estimates["total_without_full_validation"] = estimates["training"] + estimates["proxy"]
        estimates["total_if_improved"] = (estimates["total_without_full_validation"]
                                          + estimates["full_validation_if_improved"])
        print(f"V6.4 runtime estimates (seconds): {estimates}", flush=True)
        publish()
        val_records = [data["train"][i] for i in val]
        needs_training = len(report["epochs"]) < 2
        if needs_training:
            train_records = [data["train"][i] for i in train]
            training_ranks = frozen_candidates(cache, "train", train_records, width, data, retriever,
                                               retriever_report, base, device, deadline)
        ranks = frozen_candidates(cache, "validation", val_records, width, data, retriever,
                                  retriever_report, base, device, deadline)
        tokenizer, encoder = frozen_encoder(base, retriever, retriever_report, device)
        products = semantic_products(cache, tokenizer, encoder, data, device)

        def features(name, records):
            return prepare_sentences(folder / "sentences" / name, split_reviews(records), tokenizer,
                                     encoder, device, deadline, reuse_from=parent / "sentences" / name)

        validation = features("validation", val_records)
        training = features("train", train_records) if needs_training else None
        del encoder
        tokenizer, model = load_reranker(base, device)
        if needs_training:
            weights = torch.load(parent_checkpoint, map_location="cpu", weights_only=True)
            if weights["fingerprint"] != source["fingerprint"] or weights["epoch"] != 2:
                raise ValueError("V6.3 weights do not match the epoch-2 report")
            model.load_state_dict(weights["model"])
            steps = 2 * math.ceil(len(train) / runtime["effective_query_batch"])
            if (cross / "resume.pt").exists():
                optimizer_schedule, _ = continuation_optimizer(
                    model, None, source, weights, lr, steps)
            else:
                optimizer_schedule, audit = continuation_optimizer(
                    model, parent_checkpoint.with_name("resume.pt"), source, weights, lr, steps)
                report["optimizer_recovery"] = audit
                print(f"V6.4 schedule: {audit}", flush=True)
                publish()
            del weights
            train_epochs(data["labels"][train], training_ranks[:, :128], training, products,
                         [validation[i] for i in proxy], ranks[proxy, :max(depths)], data["labels"][val][proxy],
                         depths, tokenizer, model, device, bf16, runtime, cross, key, report,
                         deadline, publish, forward=forward, stage="V6.4", start_epoch=2,
                         optimizer_schedule=optimizer_schedule)
            del training, optimizer_schedule
        if report["best_epoch"] == 2:
            report["full_validation"] = source["full_validation"]
            report["full_validation_source"] = "reused V6.3 epoch 2"
        else:
            load_cross(cross, report, model)
            scores, timing = score_cache(cross / f"full-epoch-{report['best_epoch']}", validation,
                                         ranks[:, :max(full_depths)], products, tokenizer, model, device,
                                         bf16, runtime["inference_batch"], deadline, forward=forward)
            report["full_validation"] = compare_depths(ranks, scores, data["labels"][val], size, full_depths)
            report["full_validation_throughput"] = timing
            report["full_validation_source"] = f"V6.4 epoch {report['best_epoch']}"
        reference = {row["depth"]: row["Recall@10"] for row in source["full_validation"] if row["method"] == "fusion"}
        report["delta_vs_v63"] = {str(row["depth"]): row["Recall@10"] - reference[row["depth"]]
                                 for row in report["full_validation"] if row["method"] == "fusion"}
        publish("complete")
    except AutoBudgetReached:
        publish("budget_paused")
    except Exception as error:
        report["error_type"] = type(error).__name__
        publish("error")
        raise
    return report


def continuation_smoke(output_dir, base, device, bf16, lr):
    """Verify Balanced-512 collation and both updates with synthetic reviews."""
    torch.manual_seed(settings.SEED)
    _, tokenizer, encoder = load_offline_bert(base, device)
    records = [{"reviews": [{"text": "Synthetic context. " + "This is relevant. " * 60} for _ in range(5)]}]
    metadata = [["Synthetic product", "Useful feature", "", ""], ["Different product", "", "", ""]]
    with tempfile.TemporaryDirectory() as tmp:
        query = prepare_sentences(Path(tmp), split_reviews(records), tokenizer, encoder, device, float("inf"))
        vectors = encode_bert([" ".join(fields) for fields in metadata], tokenizer, encoder, device, "Synthetic products")
    del encoder
    products = list(zip(tokenize_products(tokenizer, metadata), vectors))
    tokenizer, model = load_reranker(base, device)
    forward = SemanticForward(.25)
    batch = forward.collate(query, products[:1], tokenizer, device)
    assert batch["input_ids"].shape == (1, 512)
    assert int((batch["input_ids"] == tokenizer.sep_token_id).sum()) == 6
    schedule, audit = continuation_optimizer(model, None, {}, {}, lr, 2)
    optimizer, scheduler = schedule
    assert optimizer.param_groups[0]["lr"] == lr
    losses = []
    for expected in (lr / 2, 0.):
        losses.append(training_step(query, np.array([[0, 1]]), products, tokenizer, model,
                                    device, bf16, optimizer, scheduler, 1, forward=forward))
        assert optimizer.param_groups[0]["lr"] == expected
    result = {"experiment_id": "V6.4", "mode": "SMOKE", "status": "complete", "synthetic_only": True,
              "sequence_tokens": 512, "training_losses": losses, "continuation_schedule": audit["schedule"],
              "continuation_initial_lr": lr}
    write_json(output_dir / "V6.4" / "smoke.json", result)
    return result
