"""Balanced-512 head-tail ablation with fresh BERT weights and frozen V5.1."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .automation import AutoBudgetReached
from .balanced import FIELDS, balanced_inputs, pad_examples, tokenize_products, tokenize_reviews
from .bert import bert_device
from .common import check_course_counts, load_data, settings, validation_split, write_json
from .v6 import MINE_DEPTH, choose_negatives, compare_depths, load_reranker
from .v51 import V5_SPLIT
from .v62 import DEPTHS, benchmark, fingerprint, frozen_candidates, retrieval_cache, score_cache, train_epochs
from .v63 import REFERENCE, final, load_cross


MAX_TOKENS = 512


def head_tail(tokens, quota):
    if len(tokens) <= quota:
        return tokens
    head = (quota + 1) // 2
    tail = quota // 2
    return np.concatenate((tokens[:head], tokens[len(tokens) - tail:]))


def pack(tokenizer, reviews, products, device):
    examples = [
        balanced_inputs((*review, *product), MAX_TOKENS, tokenizer,
                        select=lambda i, quota: head_tail(review[i], quota))
        for review, product in zip(reviews, products)
    ]
    return pad_examples(tokenizer, examples, device)


def forward(reviews, products, tokenizer, model, device, bf16):
    inputs = pack(tokenizer, reviews, products, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        return model(inputs).float()


def test_inputs(data, tokenizer):
    return (tokenize_reviews(tokenizer, data["test"], "V6.5 test WordPieces"),
            tokenize_products(tokenizer, data["product_fields"]))


def run_v65(data_dir, output_dir, mode, checkpoint, device_setting, *, verify_course_sizes=True):
    if mode not in {"SMOKE", "EXPERIMENT", "FINAL"}:
        raise ValueError("Choose SMOKE, EXPERIMENT, or FINAL for V6.5")
    base = Path(checkpoint).expanduser().resolve()
    device = bert_device(device_setting)
    bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    if mode == "SMOKE":
        return smoke(output_dir, base, device, bf16)
    started = time.monotonic()
    if settings.V65_BUDGET_MINUTES <= 0 or settings.V65_FINAL_DEPTH not in DEPTHS or tuple(settings.FIELDS) != FIELDS:
        raise ValueError("Invalid V6.5 runtime budget, FINAL depth or metadata field order")
    print(f"V6.5 {mode}: checking the V6.3 reference, data split and retrieval cache.", flush=True)
    deadline = started + 60 * settings.V65_BUDGET_MINUTES
    reference = json.loads(Path(settings.V65_V63_REPORT).expanduser().read_text())
    cfg = reference["configuration"]
    if reference["status"] != "complete" or reference["v7"]["selection"]["generator"] != "V5.1":
        raise ValueError("Use the completed V6.3 report with frozen V5.1 candidates")
    data = load_data(data_dir, include_product_fields=True)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, val, split = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if split != reference["split_id"] or (verify_course_sizes and
            (split != V5_SPLIT or settings.SEED != 42 or (len(train), len(val)) != (16000, 4000))):
        raise ValueError("V6.5 requires the original split and seed")
    proxy = np.sort(np.random.default_rng(settings.SEED).choice(len(val), min(256, len(val)), replace=False))
    proxy_hash = hashlib.sha256(proxy.astype("<i8").tobytes()).hexdigest()
    retriever = Path(settings.V6_RETRIEVER).expanduser()
    source = json.loads((retriever.parent / "report.json").read_text())
    identity, cache = retrieval_cache(data_dir, output_dir, base, retriever, split, device)
    if (proxy_hash != cfg["proxy_hash"] or cfg["bf16"] != bf16
            or fingerprint({"retrieval": identity, "configuration": cfg}) != reference["fingerprint"]):
        raise ValueError("Use V6.3's original environment, approved BERT, retriever and precision")
    if (settings.V6_TRAIN_BATCH != cfg["effective_query_batch"]
            or settings.V6_SCORE_BATCH != cfg["score_batch"] or settings.V6_RECOVERY_STEPS <= 0):
        raise ValueError("Match V6.3's training and scoring batch settings")
    size = len(data["documents"])
    width = min(cfg["initial_depth"], size)
    if width < settings.TOP_K:
        raise ValueError("V6.5 catalog has fewer than ten candidates")
    depths = tuple(sorted({min(width, n) for n in DEPTHS}))
    full_depths = tuple(sorted({min(width, n) for n in (100, 200)}))
    configuration = {k: cfg[k] for k in (
        "proxy_hash", "bf16", "effective_query_batch", "score_batch", "learning_rate",
        "initial_depth", "v63_negatives", "fusion",
    )}
    configuration.update(max_tokens=MAX_TOKENS, review_ratio=.6, head_ratio=.5, epochs=2,
                         initialization="fresh approved BERT-base-uncased", seed=settings.SEED,
                         scheduler="original V6.3 AdamW with linear warmup and decay")
    key = fingerprint({"version": 1, "source_run": reference["fingerprint"], "configuration": configuration})
    folder = output_dir / "V6.5" / key[:16]
    cross = folder / "cross"
    path = folder / "report.json"
    report = json.loads(path.read_text()) if path.is_file() else dict(
        experiment_id="V6.5", configuration=configuration, fingerprint=key, mode="EXPERIMENT",
        split_id=split, epochs=[], training_seconds=0., v7={"selection": {"generator": "V5.1"}},
        artifacts={"report": str(path), "resume": str(cross / "resume.pt"), "retrieval_cache": str(cache)},
    )
    if mode == "FINAL":
        if report.get("status") != "complete":
            raise ValueError("Complete the matching V6.5 EXPERIMENT before FINAL")
        return final(folder, report, data, data_dir, cache, base, retriever, source, device, bf16,
                     width, settings.V65_FINAL_DEPTH, forward, deadline, started, tokenize_inputs=test_inputs)
    if report.get("status") == "complete":
        return report
    elapsed = report.get("runtime_seconds", 0.)

    def publish(status="running"):
        report.update(status=status, runtime_seconds=elapsed + time.monotonic() - started)
        write_json(path, report)
        write_json(output_dir / "V6.5" / "latest.json", {"status": status, "report": str(path)})

    try:
        publish()
        val_rows = [data["train"][i] for i in val]
        val_ranks = frozen_candidates(cache, "validation", val_rows, width, data, retriever, source,
                                      base, device, deadline)
        proxy_ranks = val_ranks[proxy, :max(depths)]
        tokenizer, model = load_reranker(base, device)
        products = tokenize_products(tokenizer, data["product_fields"])
        val_tokens = tokenize_reviews(tokenizer, val_rows, "V6.5 validation WordPieces")
        proxy_tokens = [val_tokens[i] for i in proxy]
        if len(report["epochs"]) < 2:
            train_rows = [data["train"][i] for i in train]
            train_ranks = frozen_candidates(cache, "train", train_rows, width, data, retriever, source,
                                            base, device, deadline)[:, :MINE_DEPTH]
            train_tokens = tokenize_reviews(tokenizer, train_rows, "V6.5 training WordPieces")
            labels = data["labels"][train]
            if "benchmark" not in report:
                rng = np.random.default_rng(settings.SEED)
                sample = rng.permutation(len(train))[:settings.V6_TRAIN_BATCH]
                groups = np.column_stack((labels[sample], choose_negatives(
                    train_ranks[sample], labels[sample], settings.SEED + 100)))
                del model
                rates = benchmark(base, device, bf16, [train_tokens[i] for i in sample], groups, products,
                                  proxy_tokens[:8], proxy_ranks[:8, :50], deadline, forward=forward, warmup=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                tokenizer, model = load_reranker(base, device)
                old = reference["benchmark"]["v63"]
                for setting in ("training_microbatch", "inference_batch"):
                    rates[setting] = min(rates[setting], old[setting])
                report["benchmark"] = {"v63": rates}
                timings = {
                    "training": 2 * len(train) * 9 / rates["training_pairs_per_second"],
                    "proxy": 2 * proxy_ranks.size / rates["inference_pairs_per_second"],
                    "full_validation": len(val) * max(full_depths) / rates["inference_pairs_per_second"],
                }
                report["estimated_seconds"] = {**timings, "total": sum(timings.values())}
                print(f"V6.5 runtime estimates (seconds): {report['estimated_seconds']}", flush=True)
                publish()
            train_epochs(labels, train_ranks, train_tokens, products, proxy_tokens, proxy_ranks,
                         data["labels"][val][proxy], depths, tokenizer, model, device, bf16,
                         report["benchmark"]["v63"], cross, key, report, deadline, publish,
                         forward=forward, stage="V6.5")
            del train_tokens
        load_cross(cross, report, model)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        scores, timing = score_cache(cross / f"full-epoch-{report['best_epoch']}", val_tokens,
                                     val_ranks[:, :max(full_depths)], products, tokenizer, model, device,
                                     bf16, report["benchmark"]["v63"]["inference_batch"],
                                     deadline, forward=forward)
        report["full_validation"] = compare_depths(val_ranks, scores, data["labels"][val], size, full_depths)
        report["full_validation_throughput"] = timing
        report["full_validation_peak_cuda_bytes"] = (torch.cuda.max_memory_allocated(device)
                                                      if device.type == "cuda" else None)
        previous = {row["depth"]: row["Recall@10"] for row in reference["full_validation"]
                    if row["method"] == "fusion"}
        report["comparison"] = {
            str(row["depth"]): {"V6.5": row["Recall@10"], "V6.3": previous[row["depth"]],
                               "V6.2": REFERENCE.get(row["depth"])}
            for row in report["full_validation"] if row["method"] == "fusion"
        }
        publish("complete")
    except AutoBudgetReached:
        publish("budget_paused")
    except Exception as error:
        report["error_type"] = type(error).__name__
        publish("error")
        raise
    return report


def smoke(output_dir, base, device, bf16):
    from .v5 import v5_optimizer
    from .v62 import training_step

    assert head_tail(np.arange(10), 5).tolist() == [0, 1, 2, 8, 9]
    assert head_tail(np.arange(10), 0).size == 0
    assert head_tail(np.arange(4), 5).tolist() == [0, 1, 2, 3]
    tokenizer, model = load_reranker(base, device)
    fixture = [{"reviews": [{"text": "Synthetic beginning. " + ("Middle word. " * 150) + "Different ending."}
                            for _ in range(5)]}]
    reviews = tokenize_reviews(tokenizer, fixture, "Synthetic head-tail reviews")
    products = tokenize_products(tokenizer, [["Product A", "", "", ""], ["Product B", "", "", ""]])
    batch = pack(tokenizer, reviews, products[:1], device)
    ids = batch["input_ids"][0]
    separators = torch.where(ids == tokenizer.sep_token_id)[0].tolist()
    assert ids.numel() == MAX_TOKENS and len(separators) == 6
    assert all(b > a + 1 for a, b in zip([-1] + separators[:4], separators[:5]))
    for i, (a, b) in enumerate(zip([0] + separators[:4], separators[:5])):
        quota = b - a - 1
        assert ids[a + 1:b].tolist() == head_tail(reviews[0][i], quota).tolist()
    optimizer, scheduler = v5_optimizer(model, 2e-5, 1)
    loss = training_step(reviews, np.array([[0, 1]]), products, tokenizer, model, device, bf16,
                         optimizer, scheduler, 1, forward=forward)
    result = dict(experiment_id="V6.5", mode="SMOKE", status="complete", synthetic_only=True,
                  sequence_tokens=MAX_TOKENS, reviews_represented=5, training_loss=loss)
    write_json(output_dir / "V6.5" / "smoke.json", result)
    return result
