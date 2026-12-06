"""Frozen V5.1 retrieval and a single neural-hard-negative BERT reranking run."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from .automation import AutoBudgetReached, auto_cache_array, auto_checkpoint, auto_digest, auto_guard
from .bert import bert_device, encode_bert, encode_bert_queries, load_offline_bert, rank_bert
from .common import (
    check_course_counts, evaluate, load_data, query_text, register_experiment, settings,
    validation_split, write_json, write_submission,
)
from .v3 import BertReranker, score_v3_pairs
from .v5 import v5_optimizer
from .v51 import V5_SPLIT, record_v5_result


NEGATIVES = 8
EPOCHS = 3
PEAK_LR = 2e-5
MINE_DEPTH = 128
RANK_BANDS = ((0, 8), (8, 24), (24, 64), (64, 128))
INFERENCE_MARGIN = 1.2
RETRIEVAL_RESERVE_SECONDS = 600


class TrainingInstability(RuntimeError):
    """A non-finite or unusable gradient makes further training unsafe."""


def choose_negatives(ranked, labels, seed):
    """Take two wrong products per rank band, backfilling when a band is sparse."""
    rng = np.random.default_rng(seed)
    output = np.empty((len(labels), NEGATIVES), dtype=np.int64)
    for i, (row, gold) in enumerate(zip(ranked, labels)):
        valid = row[row != gold]
        if len(valid) < NEGATIVES or len(np.unique(row)) != len(row):
            raise ValueError("V6 needs enough distinct non-gold neural candidates")
        picked = []
        for a, b in RANK_BANDS:
            band = row[a:b]
            band = band[band != gold]
            picked.extend(rng.choice(band, min(2, len(band)), replace=False))
        if len(picked) < NEGATIVES:
            remaining = valid[~np.isin(valid, picked)]
            picked.extend(rng.choice(remaining, NEGATIVES - len(picked), replace=False))
        output[i] = picked
    return output


def load_reranker(checkpoint, device, weights=None):
    torch.manual_seed(settings.SEED)
    _, tokenizer, encoder = load_offline_bert(checkpoint, device)
    model = BertReranker(encoder).to(device)
    if weights is not None:
        model.load_state_dict(weights)
    return tokenizer, model.eval()


def train_batch(texts, groups, documents, tokenizer, model, device, optimizer, scheduler, bf16):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = score_v3_pairs(
            [text for text in texts for _ in range(NEGATIVES + 1)],
            [documents[item] for item in groups.ravel()], tokenizer, model, device,
        ).float().reshape(len(groups), NEGATIVES + 1)
    target = torch.zeros(len(groups), dtype=torch.long, device=device)
    loss = torch.nn.functional.cross_entropy(logits, target)
    value = float(loss.detach())
    if not np.isfinite(value):
        raise TrainingInstability("V6 non-finite training loss")
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    if not np.isfinite(norm) or norm == 0:
        raise TrainingInstability("V6 invalid training gradient")
    optimizer.step()
    scheduler.step()
    return value, norm


@torch.inference_mode()
def score_pairs(texts, candidates, documents, tokenizer, model, device, bf16):
    """Dynamic padding within each batch. Preserve candidate column order."""
    model.eval()
    result = np.empty(candidates.shape, dtype=np.float32)
    flat = candidates.ravel()
    width = candidates.shape[1]
    for start in range(0, len(flat), settings.V6_SCORE_BATCH):
        stop = min(start + settings.V6_SCORE_BATCH, len(flat))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
            values = score_v3_pairs(
                [texts[position // width] for position in range(start, stop)],
                [documents[item] for item in flat[start:stop]], tokenizer, model, device,
            )
        result.ravel()[start:stop] = values.float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("V6 reranker returned non-finite scores")
    return result


def cached_scores(folder, texts, candidates, documents, tokenizer, model, device, bf16, deadline):
    """Save small row blocks so a budget pause does not discard completed scores."""
    folder.mkdir(parents=True, exist_ok=True)
    blocks = []
    pairs = 0
    seconds = 0.0
    timing_file = folder / "timing.json"
    prior = json.loads(timing_file.read_text()) if timing_file.is_file() else {"pairs": 0, "seconds": 0.0}
    for start in tqdm(range(0, len(texts), 32), desc=folder.name, unit="block"):
        stop = min(start + 32, len(texts))
        block = candidates[start:stop]

        def build():
            nonlocal pairs, seconds
            auto_guard(deadline)
            begin = time.perf_counter()
            values = score_pairs(texts[start:stop], block, documents, tokenizer, model, device, bf16)
            seconds += time.perf_counter() - begin
            pairs += block.size
            return values

        previous_pairs = pairs
        blocks.append(auto_cache_array(
            folder / f"{start:06d}.npy", build,
            lambda values: (values.dtype == np.float32 and values.shape == block.shape
                            and np.isfinite(values).all()),
        ))
        if pairs != previous_pairs:
            write_json(timing_file, {"pairs": prior["pairs"] + pairs, "seconds": prior["seconds"] + seconds})
    total_seconds = prior["seconds"] + seconds
    return np.vstack(blocks), {"new_pairs": pairs, "total_pairs": candidates.size,
                               "scoring_seconds": total_seconds,
                               "pairs_per_second": (prior["pairs"] + pairs) / total_seconds
                               if total_seconds else None}


def rerank(candidates, scores, method):
    order = np.argsort(-scores, axis=1, kind="stable")
    if method == "fusion":
        cross_rank = np.argsort(order, axis=1) + 1
        dense_rank = np.arange(1, scores.shape[1] + 1)
        fused = 0.75 / (20 + cross_rank) + 0.25 / (20 + dense_rank)
        order = np.argsort(-fused, axis=1, kind="stable")
    return np.take_along_axis(candidates, order, axis=1)


def compare_depths(candidates, scores, labels, size, depths):
    results = []
    for depth in depths:
        prefix = candidates[:, :depth]
        coverage = float((prefix == labels[:, None]).any(axis=1).mean())
        for method in ("cross", "fusion"):
            ranks = rerank(prefix, scores[:, :depth], method)
            metrics = evaluate(ranks[:, :settings.TOP_K], labels, size, (10,))
            results.append({"depth": depth, "method": method, "candidate_recall": coverage,
                            "conditional_recall_at_10": metrics["Recall@10"] / coverage if coverage else None,
                            **metrics})
    return results


def best_choice(results, depths):
    eligible = [row for row in results if row["depth"] in depths]
    return max(eligible, key=lambda row: (row["Recall@10"], -row["depth"],
                                          row["method"] == "cross")) if eligible else None


def neural_candidates(folder, name, records, depth, catalog, tokenizer, model, device):
    # Cache stores catalog row indices, tied to content fingerprints by the caller.
    width = min(depth, len(catalog))
    def build():
        queries = encode_bert_queries(records, np.arange(len(records)), tokenizer, model, device,
                                      f"V6 {name} neural queries")
        return rank_bert(queries, catalog, width, device, f"V6 {name} neural ranking")

    def valid(array):
        return (array.shape == (len(records), width) and array.dtype.kind in "iu"
                and not np.any(array < 0) and not np.any(array >= len(catalog))
                and not np.any(np.diff(np.sort(array, axis=1), axis=1) == 0))

    return auto_cache_array(folder / f"{name}-{width}.npy", build, valid)


def v6_smoke(output_dir, checkpoint, device, bf16):
    """Check listwise training and one-pass prefix scoring with generated text."""
    begin = time.perf_counter()
    tokenizer, model = load_reranker(checkpoint, device)
    docs = [f"Synthetic product {i}" for i in range(12)]
    texts = ["Synthetic query zero", "Synthetic query one"]
    candidates = np.tile(np.arange(len(docs)), (len(texts), 1))
    gold = np.array([0, 1])
    negatives = choose_negatives(candidates, gold, settings.SEED)
    assert not (negatives == gold[:, None]).any()
    optimizer, scheduler = v5_optimizer(model, PEAK_LR, 1)
    loss, norm = train_batch(texts, np.column_stack((gold, negatives)), docs, tokenizer, model,
                            device, optimizer, scheduler, bf16)
    scores = score_pairs(texts, candidates, docs, tokenizer, model, device, bf16)
    report = {"experiment_id": "V6", "mode": "SMOKE", "status": "complete", "synthetic_only": True,
              "loss": loss, "gradient_norm": norm, "device": str(device),
              "runtime_seconds": time.perf_counter() - begin,
              "synthetic_metrics": compare_depths(candidates, scores, gold, len(docs), (10, 12))}
    write_json(output_dir / "V6" / "smoke.json", report)
    return report


def record_previous_score(path):
    record_v5_result(path)
    registry = json.loads(path.read_text(encoding="utf-8"))
    entry = registry.setdefault("V5.1", {})
    entry.setdefault("experiment_id", "V5.1")
    entry.setdefault("method", "Full-scale BERT learning to rank")
    entry.setdefault("split_id", V5_SPLIT)
    entry.setdefault("best_epoch", 3)
    entry["metrics"] = {**(entry.get("metrics") or {}), "Recall@10": .40750, "Recall@50": .72025,
                        "Recall@100": .83875, "Recall@200": .92675,
                        "Recall@500": .978, "Recall@1000": .98975}
    entry["kaggle_public_recall_at_10"] = .44707
    write_json(path, registry)


def final_depth_override(previous, folder, test_queries, depth_text, epoch_text):
    """Apply an inference-only override without changing the experiment selection."""
    if not (depth_text or epoch_text):
        return previous["selection"], None
    original = previous["selection"]
    if original["method"] not in {"cross", "fusion"}:
        raise ValueError("V6 FINAL override requires a saved cross-encoder or fusion selection")
    depth = int(depth_text) if depth_text else original["depth"]
    if depth not in {50, 100, 200}:
        raise ValueError("V6_FINAL_DEPTH must be 50, 100, or 200")
    if epoch_text:
        epoch = int(epoch_text)
        if not 1 <= epoch <= EPOCHS:
            raise ValueError("V6_FINAL_RERANKER_EPOCH must be 1, 2, or 3")
        checkpoint = folder / f"best-epoch-{epoch}.pt"
        if not checkpoint.is_file():
            raise ValueError(f"Missing trained V6 reranker: {checkpoint}")
        stage = "V6.1"
    else:
        epoch = None
        checkpoint = Path(original["checkpoint"])
        stage = original["stage"]
    choice = {
        "depth": depth, "checkpoint": str(checkpoint), "stage": stage,
        "method": original["method"], "checkpoint_epoch_override": epoch,
        "estimated_final_rerank_seconds":
            test_queries * depth / previous["benchmark"]["pairs_per_second"] * INFERENCE_MARGIN,
    }
    variant = f"final-depth-{depth}" + (f"-epoch-{epoch}" if epoch else "")
    return choice, variant


def run_v6(data_dir, output_dir, mode, checkpoint, device_setting, *, verify_course_sizes=True,
           final_depth=None, final_reranker_epoch=None):
    if mode not in {"SMOKE", "EXPERIMENT", "FINAL"}:
        raise ValueError("Choose SMOKE, EXPERIMENT, or FINAL for V6")
    if min(settings.V6_TRAIN_BATCH, settings.V6_SCORE_BATCH, settings.V6_PROXY_QUERIES,
           settings.V6_PROXY_PAIR_LIMIT, settings.V6_EXPERIMENT_MINUTES,
           settings.V6_FINAL_MINUTES, settings.V6_RECOVERY_STEPS) <= 0:
        raise ValueError("V6 settings and budgets must be positive")
    device = bert_device(device_setting)
    bf16 = settings.AUTO_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    base = Path(checkpoint).expanduser().resolve() if checkpoint else None
    if base is None or not base.is_dir():
        raise ValueError("Set BERT_MODEL_DIR to the approved local BERT checkpoint directory")
    if mode == "SMOKE":
        return v6_smoke(output_dir, base, device, bf16)
    started = time.monotonic()
    deadline = started + 60 * (settings.V6_FINAL_MINUTES if mode == "FINAL"
                               else settings.V6_EXPERIMENT_MINUTES)
    data = load_data(data_dir)
    if verify_course_sizes:
        check_course_counts(data["stats"])
    train, validation, split = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    if verify_course_sizes and split != V5_SPLIT:
        raise ValueError("V6 requires the existing 16,000/4,000 validation split")
    gold = data["labels"][validation]
    documents = data["documents"]
    size = len(documents)
    retriever = Path(settings.V6_RETRIEVER).expanduser()
    source = json.loads((retriever.parent / "report.json").read_text(encoding="utf-8"))
    if (source["split_id"] != split or source["status"] != "complete"
            or source["configuration"]["max_tokens"] != settings.BERT_MAX_LENGTH
            or source["configuration"]["base_checkpoint"] != base.name):
        raise ValueError("V5.1 report is incompatible with the current split and preprocessing")
    identity = {
        "version": 1, "split": split, "device": str(device), "seed": settings.SEED,
        "catalog": auto_digest(data_dir / "catalog.json"), "labels": auto_digest(data_dir / "train_gold.json"),
        "retriever": auto_digest(retriever), "fields": settings.FIELDS,
        "retrieve_tokens": settings.BERT_MAX_LENGTH,
        "base": {file.name: auto_digest(file) for file in sorted(base.iterdir())
                 if file.is_file() and file.suffix in {".json", ".txt", ".safetensors", ".bin"}},
        "precision": "bfloat16" if bf16 else "float32",
        "torch": str(torch.__version__), "transformers": version("transformers"),
    }
    # Keep the retrieval cache independent of reranker settings and training runs.
    cache_key = hashlib.sha256(json.dumps({k: v for k, v in identity.items() if k != "precision"},
                                          sort_keys=True).encode()).hexdigest()
    cache = output_dir / "V6" / "cache" / cache_key[:16]
    cache.mkdir(parents=True, exist_ok=True)
    v3_checkpoint = Path(settings.V6_V3_CHECKPOINT).expanduser()
    identity["reranker"] = [settings.V3_MAX_LENGTH, settings.V6_TRAIN_BATCH, settings.V6_SCORE_BATCH,
                            settings.V6_PROXY_QUERIES, settings.V6_PROXY_PAIR_LIMIT, settings.V6_DEPTHS,
                            NEGATIVES, PEAK_LR, EPOCHS,
                            auto_digest(v3_checkpoint) if v3_checkpoint.is_file() else None]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = output_dir / "V6" / fingerprint[:16]
    report_path = folder / "report.json"
    previous = json.loads(report_path.read_text()) if report_path.is_file() else {}
    registry = output_dir / "experiment_registry.json"
    depth_override = epoch_override = None
    if mode == "FINAL":
        depth_override = final_depth if final_depth is not None else os.environ.get("V6_FINAL_DEPTH")
        epoch_override = (final_reranker_epoch if final_reranker_epoch is not None
                          else os.environ.get("V6_FINAL_RERANKER_EPOCH"))
    if not (depth_override or epoch_override):
        record_previous_score(registry)

    def candidates(name, records, depth):
        path = cache / f"{name}-{min(depth, size)}.npy"
        if path.is_file():
            try:
                values = np.load(path, allow_pickle=False)
                if (values.shape == (len(records), min(depth, size)) and values.dtype.kind in "iu"
                        and not np.any(values < 0) and not np.any(values >= size)
                        and not np.any(np.diff(np.sort(values, axis=1), axis=1) == 0)):
                    return values
            except (ValueError, OSError, EOFError):
                pass
        reserve = RETRIEVAL_RESERVE_SECONDS if verify_course_sizes else 0
        auto_guard(deadline, reserve)
        saved = torch.load(retriever, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != source["fingerprint"] or saved["epoch"] != source["best_epoch"]:
            raise ValueError("V5.1 checkpoint does not match the selected retriever report")
        _, tokenizer, model = load_offline_bert(base, device)
        model.load_state_dict(saved["model"])
        del saved
        model.eval().requires_grad_(False)
        products = auto_cache_array(
            cache / "catalog.npy",
            lambda: encode_bert(documents, tokenizer, model, device, "V6 frozen V5.1 catalog"),
            lambda a: (a.shape == (size, model.config.hidden_size) and a.dtype == np.float32
                       and np.isfinite(a).all()),
        )
        return neural_candidates(cache, name, records, depth, products, tokenizer, model, device)

    if mode == "FINAL":
        if previous.get("status") != "complete" or previous.get("fingerprint") != fingerprint:
            raise ValueError("Complete a matching V6 EXPERIMENT before FINAL")
        choice, variant = final_depth_override(
            previous, folder, len(data["test"]), depth_override, epoch_override
        )
        if choice["estimated_final_rerank_seconds"] + (
                RETRIEVAL_RESERVE_SECONDS if verify_course_sizes else 0
        ) > deadline - time.monotonic():
            raise ValueError("Projected final inference exceeds V6_FINAL_MINUTES")
        test_key = auto_digest(data_dir / "test_queries.json")[:16]
        ranked = candidates(f"test-{test_key}", data["test"], choice["depth"])
        if choice["stage"] != "dense":
            saved = torch.load(choice["checkpoint"], map_location="cpu", weights_only=True)
            epoch = choice.get("checkpoint_epoch_override")
            if epoch is not None and (saved.get("fingerprint") != fingerprint or saved.get("epoch") != epoch):
                raise ValueError("Requested V6 reranker does not match this run and epoch")
            tokenizer, model = load_reranker(base, device, saved["model"])
            del saved
            cache_stage = choice["stage"]
            if variant and Path(choice["checkpoint"]).resolve() != Path(
                    previous["selection"]["checkpoint"]).resolve():
                cache_stage += f"-{auto_digest(choice['checkpoint'])[:16]}"
            scores, timing = cached_scores(
                folder / f"test-{test_key}-{cache_stage}-{choice['depth']}",
                [query_text(row) for row in data["test"]], ranked, documents,
                tokenizer, model, device, bf16, deadline,
            )
            ranked = rerank(ranked, scores, choice["method"])
        else:
            timing = {}
        destination = folder / (variant or "final") / settings.SUBMISSION_NAME
        write_submission(destination, data["test_ids"], ranked[:, :settings.TOP_K], data["item_ids"])
        if variant is None:
            previous.update(submission=str(destination), test_inference_seconds=time.monotonic() - started)
            register_experiment(registry, previous)
            write_json(report_path, previous)
        result = {"experiment_id": "V6", "mode": mode, "status": "complete",
                  "submission": str(destination), "selection": choice,
                  "runtime_seconds": time.monotonic() - started, **timing}
        write_json(destination.parent / "final.json" if variant else folder / "final.json", result)
        return result

    if previous.get("status") == "complete":
        return previous
    elapsed_prior = previous.get("runtime_seconds", 0.0)
    report = previous or {
        "experiment_id": "V6", "method": "V5.1 neural candidates with BERT cross-encoder evaluation",
        "mode": mode, "fingerprint": fingerprint, "split_id": split, "seed": settings.SEED,
        "configuration": {"retriever": str(retriever), "base": base.name, "epochs": EPOCHS,
                          "learning_rate": PEAK_LR, "negatives": NEGATIVES, "rank_bands": RANK_BANDS,
                          "max_tokens": settings.V3_MAX_LENGTH, "training_batch": settings.V6_TRAIN_BATCH,
                          "score_batch": settings.V6_SCORE_BATCH, "precision": identity["precision"]},
        "identity": identity, "training_queries": len(train), "validation_queries": len(validation),
        "metrics": None, "epochs": [], "submission": None, "test_inference_seconds": None,
        "kaggle_public_recall_at_10": None, "training_seconds": 0.0, "validation_inference_seconds": 0.0,
        "artifacts": {"report": str(report_path), "retrieval_cache": str(cache)},
    }

    def publish(status="running"):
        report.update(status=status, runtime_seconds=elapsed_prior + time.monotonic() - started)
        write_json(report_path, report)
        write_json(output_dir / "V6" / "latest.json", {"status": status, "report": str(report_path)})

    try:
        publish()
        records = [data["train"][i] for i in validation]
        depths = tuple(sorted({min(k, size) for k in settings.V6_DEPTHS if k >= settings.TOP_K}))
        if not depths:
            raise ValueError("Set at least one V6 candidate depth >= 10")
        validation_candidates = candidates("validation", records, max(depths))
        rng = np.random.default_rng(settings.SEED)
        proxy = np.sort(rng.choice(len(validation), min(settings.V6_PROXY_QUERIES, len(validation)),
                                   replace=False))
        proxy_depths = tuple(k for k in depths if k * len(proxy) <= settings.V6_PROXY_PAIR_LIMIT)
        if not proxy_depths:
            raise ValueError("V6_PROXY_PAIR_LIMIT is too small for even the smallest depth")
        proxy_texts = [query_text(records[i]) for i in proxy]
        proxy_items = validation_candidates[proxy, :max(proxy_depths)]
        report["proxy"] = {"queries": len(proxy), "depths": proxy_depths,
                           "query_hash": hashlib.sha256(proxy.astype("<i8").tobytes()).hexdigest()}

        tokenizer, model = load_reranker(base, device)
        if "benchmark" not in report:
            count = min(8, len(proxy))
            score_pairs(proxy_texts[:1], proxy_items[:1, :min(32, proxy_items.shape[1])],
                        documents, tokenizer, model, device, bf16)
            begin = time.perf_counter()
            score_pairs(proxy_texts[:count], proxy_items[:count, :min(100, proxy_items.shape[1])],
                        documents, tokenizer, model, device, bf16)
            elapsed = time.perf_counter() - begin
            report["benchmark"] = {"pairs": count * min(100, proxy_items.shape[1]), "seconds": elapsed,
                                   "pairs_per_second": count * min(100, proxy_items.shape[1]) / elapsed}
            publish()
        speed = report["benchmark"]["pairs_per_second"]
        def predicted(rows, depth):
            return rows * depth / speed * INFERENCE_MARGIN

        reserve = RETRIEVAL_RESERVE_SECONDS if verify_course_sizes else 0
        if "final_feasible_depths" not in report:
            report["final_feasible_depths"] = [k for k in proxy_depths
                                               if predicted(len(data["test"]), k) + reserve
                                               <= settings.V6_FINAL_MINUTES * 60]
        feasible = report["final_feasible_depths"]
        report["projected_costs"] = {
            str(k): {"validation_rerank_seconds": predicted(len(validation), k),
                     "final_rerank_seconds": predicted(len(data["test"]), k)}
            for k in depths
        }

        if "V6.0" not in report and v3_checkpoint.is_file():
            saved = torch.load(v3_checkpoint, map_location="cpu", weights_only=True)
            signature = saved["signature"]
            if (signature["split_id"] == split
                    and signature["configuration"]["max_length"] == settings.V3_MAX_LENGTH
                    and signature["configuration"]["checkpoint"] == base.name
                    and saved["state"]["epoch"] >= signature["configuration"]["epochs"]):
                model.load_state_dict(saved["model"])
                del saved
                if not (folder / "V6.0-proxy").is_dir():
                    auto_guard(deadline, predicted(len(proxy), max(proxy_depths)))
                score, timing = cached_scores(folder / "V6.0-proxy", proxy_texts, proxy_items,
                                              documents, tokenizer, model, device, bf16, deadline)
                report["V6.0"] = {
                    "status": "complete", "checkpoint": str(v3_checkpoint), "throughput": timing,
                    "results": compare_depths(proxy_items, score, gold[proxy], size, proxy_depths),
                }
                # Reinitialize the V6.1 model from the approved base weights.
                del model
                tokenizer, model = load_reranker(base, device)
            else:
                report["V6.0"] = {"status": "incompatible_checkpoint"}
                del saved
            publish()
        elif "V6.0" not in report:
            report["V6.0"] = {"status": "checkpoint_unavailable"}

        if feasible:
            training_records = [data["train"][i] for i in train]
            resume = folder / "resume.pt"
            if not report.get("training_decision"):
                training_candidates = candidates("train", training_records, MINE_DEPTH)
                train_v6(data, train, training_records, training_candidates, gold[proxy], proxy_texts,
                         proxy_items, proxy_depths, feasible, tokenizer, model, device, bf16,
                         folder, report, fingerprint, deadline, predicted, publish)
            best = report.get("best_trained")
            baseline = best_choice(report["V6.0"].get("results", []), feasible)
            if baseline and (best is None or baseline["Recall@10"] > best["choice"]["Recall@10"]):
                selected = {"stage": "V6.0", "checkpoint": str(v3_checkpoint), **baseline}
            elif best:
                selected = {"stage": "V6.1", "checkpoint": best["checkpoint"], **best["choice"]}
            else:
                selected = None
            report["artifacts"]["recovery"] = str(resume)
        else:
            selected = None
            report["training_decision"] = "Skipped: no screened depth fits the FINAL budget."

        dense_metrics = evaluate(validation_candidates[:, :settings.TOP_K], gold, size, (10,))
        report["dense_validation"] = dense_metrics
        report["dense_coverage"] = {
            f"Recall@{k}": float((validation_candidates[:, :k] == gold[:, None]).any(axis=1).mean())
            for k in depths
        }
        report["metrics"] = dense_metrics
        report["selection"] = {"stage": "dense", "depth": settings.TOP_K, "method": "dense",
                               "estimated_final_rerank_seconds": 0}
        if selected:
            k = selected["depth"]
            if not (folder / f"full-{selected['stage']}-{k}").is_dir():
                auto_guard(deadline, predicted(len(validation), k))
            saved = torch.load(selected["checkpoint"], map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"])
            del saved
            before = time.monotonic()
            scores, timing = cached_scores(
                folder / f"full-{selected['stage']}-{k}", [query_text(r) for r in records],
                validation_candidates[:, :k], documents, tokenizer, model, device, bf16, deadline,
            )
            full = compare_depths(validation_candidates[:, :k], scores, gold, size, (k,))
            chosen = next(row for row in full if row["method"] == selected["method"])
            report["reranked_full_validation"] = {"stage": selected["stage"], "result": chosen,
                                                  "throughput": timing}
            report["validation_inference_seconds"] += time.monotonic() - before
            report["remaining_bottlenecks"] = {
                "shortlist_depth": k, "gold_missing_from_shortlist": 1 - chosen["candidate_recall"],
                "gold_in_shortlist_but_outside_top_10": chosen["candidate_recall"] - chosen["Recall@10"],
            }
            if chosen["Recall@10"] > dense_metrics["Recall@10"]:
                report["metrics"] = {name: chosen[name] for name in ("Recall@10", "MRR@10")}
                report["selection"] = {**selected, "validation": chosen,
                                       "estimated_final_rerank_seconds": predicted(len(data["test"]), k)}
        if device.type == "cuda":
            report["peak_cuda_allocated_bytes"] = max(report.get("peak_cuda_allocated_bytes", 0),
                                                     torch.cuda.max_memory_allocated(device))
        report["recommendation"] = (
            "Assess truncation and hard-negative diversity for V7 if the shortlist has room to improve."
            if report["selection"]["stage"] != "dense"
            else "Retain V5.1 for this budget. Inspect the proxy and full validation before expanding reranking."
        )
        publish("complete")
        register_experiment(registry, report)
        publish("complete")
    except AutoBudgetReached:
        publish("budget_paused")
    except Exception as error:
        report["error_type"] = type(error).__name__
        publish("error")
        raise
    return report


def train_v6(data, train, records, rankings, proxy_gold, proxy_texts, proxy_items, depths, feasible,
             tokenizer, model, device, bf16, folder, report, fingerprint, deadline, predicted, publish):
    batch_size = settings.V6_TRAIN_BATCH
    steps = (len(train) + batch_size - 1) // batch_size
    optimizer, scheduler = v5_optimizer(model, PEAK_LR, EPOCHS * steps)
    state = {"epoch": 0, "batch": 0, "loss": 0.0, "examples": 0, "seconds": 0.0}
    resume = folder / "resume.pt"
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Incompatible V6 recovery checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        # The checkpoint and progress are written together. The public report can lag a write.
        for key, value in saved["training_report"].items():
            report[key] = value
        del saved

    def persist():
        keys = ("epochs", "training_seconds", "best_trained", "training_decision",
                "peak_cuda_allocated_bytes", "validation_inference_seconds")
        auto_checkpoint(resume, {"fingerprint": fingerprint, "model": model.state_dict(),
                                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                 "state": state, "training_report": {k: report[k] for k in keys if k in report}})
        publish()

    texts = [query_text(record) for record in records]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if report.get("training_decision"):
        return
    try:
        while state["epoch"] < EPOCHS:
            index = state["epoch"]
            order = np.random.default_rng(settings.SEED + index).permutation(len(train))
            negatives = choose_negatives(rankings, data["labels"][train], settings.SEED + 100 + index)
            groups = np.column_stack((data["labels"][train], negatives))
            if state["examples"]:
                auto_guard(deadline, (len(train) - state["examples"]) * state["seconds"] / state["examples"]
                           + predicted(len(proxy_texts), proxy_items.shape[1]))
            for step in tqdm(range(state["batch"], steps), desc=f"V6.1 epoch {index + 1}"):
                auto_guard(deadline)
                selection = order[step * batch_size:(step + 1) * batch_size]
                torch.manual_seed(settings.SEED + index * steps + step)
                started = time.monotonic()
                loss, _ = train_batch([texts[i] for i in selection], groups[selection],
                                      data["documents"], tokenizer, model, device, optimizer, scheduler, bf16)
                elapsed = time.monotonic() - started
                state["batch"] = step + 1
                state["loss"] += loss * len(selection)
                state["examples"] += len(selection)
                state["seconds"] += elapsed
                report["training_seconds"] += elapsed
                if device.type == "cuda":
                    report["peak_cuda_allocated_bytes"] = max(report.get("peak_cuda_allocated_bytes", 0),
                                                             torch.cuda.max_memory_allocated(device))
                if step == 7:
                    seconds_per_query = state["seconds"] / state["examples"]
                    report["epoch_training_estimate_seconds"] = len(train) * seconds_per_query
                    auto_guard(deadline, (len(train) - state["examples"]) * seconds_per_query
                               + predicted(len(proxy_texts), proxy_items.shape[1]))
                if state["batch"] % settings.V6_RECOVERY_STEPS == 0:
                    persist()
            optimizer.zero_grad(set_to_none=True)
            persist()
            prefix = folder / f"V6.1-epoch-{index + 1}-proxy"
            if not prefix.is_dir():
                auto_guard(deadline, predicted(len(proxy_texts), proxy_items.shape[1]))
            started = time.monotonic()
            scores, timing = cached_scores(prefix, proxy_texts, proxy_items, data["documents"],
                                           tokenizer, model, device, bf16, deadline)
            report["validation_inference_seconds"] += time.monotonic() - started
            results = compare_depths(proxy_items, scores, proxy_gold, len(data["documents"]), depths)
            choice = best_choice(results, feasible)
            report["epochs"].append({
                "epoch": index + 1, "loss": state["loss"] / state["examples"],
                "training_seconds": state["seconds"],
                "training_pairs_per_second": state["examples"] * (NEGATIVES + 1) / state["seconds"],
                "throughput": timing, "results": results, "best_feasible": choice,
            })
            incumbent = report.get("best_trained")
            if incumbent is None or choice["Recall@10"] > incumbent["choice"]["Recall@10"]:
                best_path = folder / f"best-epoch-{index + 1}.pt"
                auto_checkpoint(best_path, {"model": model.state_dict(), "epoch": index + 1,
                                            "fingerprint": fingerprint, "configuration": report["configuration"]})
                report["best_trained"] = {"epoch": index + 1, "checkpoint": str(best_path), "choice": choice}
            print(f"V6.1 epoch {index + 1}: {choice}", flush=True)
            if index == 1:
                first = report["epochs"][0]["best_feasible"]["Recall@10"]
                if choice["Recall@10"] - first + 1e-12 < 2 / len(proxy_gold):
                    report["training_decision"] = "Stopped after epoch 2: fewer than two net proxy hits gained."
            if index == EPOCHS - 1:
                report["training_decision"] = "Completed epoch 3 after epoch 2 gained at least two proxy hits."
            state.update(epoch=index + 1, batch=0, loss=0.0, examples=0, seconds=0.0)
            persist()
            if report.get("training_decision"):
                break
    except TrainingInstability as error:
        report["training_decision"] = str(error)
        persist()
    except AutoBudgetReached:
        persist()
        raise
