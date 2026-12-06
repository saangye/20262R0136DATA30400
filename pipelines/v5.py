"""V5 hard-negative bi-encoder and its shared training and evaluation steps."""

import hashlib
import json
import time

from tqdm.auto import tqdm
import numpy as np
import torch

from .bert import (
    bert_batch_vectors,
    bert_device,
    embedding_diagnostics,
    encode_bert,
    encode_bert_queries,
    load_offline_bert,
    rank_bert,
)
from .bm25 import build_bm25, rank_queries
from .common import evaluate, load_data, query_text, settings, validation_split, write_json


def mine_v5_negatives(data, rows, vectorizer, index, label, count=None):
    count = settings.V5_NEGATIVES if count is None else count
    if len(data["documents"]) <= count:
        raise ValueError("Catalog is too small for the requested hard negatives")
    matrix = vectorizer.transform(query_text(data["train"][i]) for i in rows)
    ranked = rank_queries(matrix, index, count + 1, label)
    return np.stack([items[items != gold][:count]
                     for items, gold in zip(ranked, data["labels"][rows])])


def sample_random_negatives(gold, catalog_size, count, seed):
    """Uniform distinct product IDs, with the positive index removed."""
    if not 1 <= count < catalog_size:
        raise ValueError("Not enough catalog products for distinct negatives")
    rng = np.random.default_rng(seed)
    sampled = np.stack([rng.choice(catalog_size - 1, count, replace=False) for _ in gold])
    return sampled + (sampled >= np.asarray(gold)[:, None])


def dense_negative_pool(data, rows, tokenizer, model, device, count, products=None):
    """Mine the training queries against the full catalog in catalog order."""
    if count >= len(data["documents"]):
        raise ValueError("Not enough catalog products for dense negatives")
    model.eval()
    if products is None:
        products = encode_bert(data["documents"], tokenizer, model, device, "Mine dense catalog")
    queries = encode_bert_queries(data["train"], rows, tokenizer, model, device, "Mine training reviews")
    ranked = rank_bert(queries, products, count + 1, device, "Mine semantic negatives")
    return np.stack([items[items != gold][:count]
                     for items, gold in zip(ranked, data["labels"][rows])])


def v5_group_columns(gold, negative_items, in_batch):
    if (negative_items.ndim != 2 or len(negative_items) != len(gold)
            or np.any(negative_items == gold[:, None])
            or np.any(np.diff(np.sort(negative_items, axis=1), axis=1) == 0)):
        raise ValueError("V5 negative groups contain a positive or duplicate")
    groups = np.column_stack((gold, negative_items))
    items, inverse = np.unique(groups, return_inverse=True)
    indexed = inverse.reshape(groups.shape)
    if not in_batch:
        return items, indexed, None
    # One global column per product. Each row can score its explicit group and
    # all batch positives. Duplicate positives never become negative columns.
    allowed = np.zeros((len(gold), len(items)), dtype=bool)
    allowed[:, np.unique(indexed[:, 0])] = True
    np.put_along_axis(allowed, indexed, True, axis=1)
    return items, indexed[:, 0], allowed


def v5_group_logits(data, rows, negative_items, tokenizer, model, device, count=None, *,
                    in_batch=False):
    count = settings.V5_NEGATIVES if count is None else count
    gold = data["labels"][rows]
    if (negative_items.shape != (len(rows), count)
            or np.any(negative_items < 0) or np.any(negative_items >= len(data["documents"]))):
        raise ValueError("V5 negative groups are misaligned or out of range")
    items, columns, allowed = v5_group_columns(gold, negative_items, in_batch)
    texts = [r["text"] for i in rows for r in data["train"][i]["reviews"]]
    vectors = bert_batch_vectors(texts + [data["documents"][i] for i in items],
                                 tokenizer, model, device)
    queries = torch.nn.functional.normalize(vectors[:len(texts)].reshape(len(rows), 5, -1).mean(1))
    products = vectors[len(texts):]
    if in_batch:
        scores = (queries @ products.T).float() / settings.V5_TEMPERATURE
        logits = scores.masked_fill(~torch.as_tensor(allowed, device=device), -torch.inf)
        return logits, torch.as_tensor(columns, dtype=torch.long, device=device)
    products = products[torch.as_tensor(columns, device=device)]
    return (queries[:, None, :] * products).sum(-1) / settings.V5_TEMPERATURE


def v5_optimizer(model, learning_rate, steps):
    """Match the successful automated V5 trial's AdamW and linear schedule."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, foreach=False)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / max(1, round(steps * .06)),
                                    max(0, (steps - step) / max(1, round(steps * .94))))
    )
    return optimizer, schedule


def v5_update(data, rows, negatives, tokenizer, model, device, optimizer, schedule,
              *, use_bf16):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits, targets = v5_group_logits(data, rows, negatives, tokenizer, model,
                                         device, count=negatives.shape[1], in_batch=True)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    value = float(loss.detach())
    if not np.isfinite(value):
        return None, None, "nonfinite_loss"
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    if not np.isfinite(norm):
        return value, None, "nonfinite_gradients"
    if norm == 0:
        return value, norm, "zero_gradient"
    optimizer.step()
    schedule.step()
    return value, norm, None


def v5_monitor(data, rows, negatives, tokenizer, model, device, *, products=None,
               cutoffs=None):
    start = time.perf_counter()
    model.eval()
    cutoffs = settings.CUTOFFS if cutoffs is None else cutoffs
    if products is None:
        products = encode_bert(data["documents"], tokenizer, model, device, "V5 catalog")
    queries = encode_bert_queries(data["train"], rows, tokenizer, model, device, "V5 validation")
    ranked = rank_bert(queries, products, max(cutoffs), device, "V5 rankings")
    gold = data["labels"][rows]
    groups = np.column_stack((gold, negatives))
    logits = torch.from_numpy((queries[:, None, :] * products[groups]).sum(-1) / settings.V5_TEMPERATURE)
    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long))
    return {
        "metrics": evaluate(ranked, gold, len(products), cutoffs), "held_out_loss": float(loss),
        "evaluation_seconds": time.perf_counter() - start,
        **embedding_diagnostics(queries, products, gold, negatives[:, 0], ranked),
    }


def run_v5(data_dir, output_dir, mode, checkpoint, device_setting):
    if mode not in {"smoke", "controlled", "validation"}:
        raise ValueError("V5 supports smoke, controlled, and validation")
    if min(settings.V5_BATCH, settings.V5_NEGATIVES, settings.V5_EPOCHS, settings.V5_MONITOR_EVERY, settings.V5_MONITOR_QUERIES) < 1:
        raise ValueError("V5 settings must be positive")
    torch.manual_seed(settings.SEED)
    device = bert_device(device_setting)
    path, tokenizer, model = load_offline_bert(checkpoint, device)
    data = load_data(data_dir)
    train, validation, split_id = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    rng = np.random.default_rng(settings.SEED)
    monitor_size = 8 if mode == "smoke" else settings.V5_MONITOR_QUERIES
    monitor = np.sort(rng.choice(validation, min(monitor_size, len(validation)), replace=False))
    if mode != "validation":
        limit = 3 * settings.V5_BATCH if mode == "smoke" else settings.V5_CONTROLLED_TRAIN
        train = rng.permutation(train)[:limit]
    train_steps = (len(train) + settings.V5_BATCH - 1) // settings.V5_BATCH
    epochs = settings.V5_EPOCHS if mode == "validation" else 1
    total_steps = epochs * train_steps
    interval = min(settings.V5_MONITOR_EVERY, max(1, total_steps // 2)) if mode == "controlled" else settings.V5_MONITOR_EVERY
    folder = output_dir / "V5" / mode
    report_path = folder / "metrics.json"
    best_path = folder / "best.pt"
    vectorizer, _, index = build_bm25(data["documents"])
    train_negative = mine_v5_negatives(data, train, vectorizer, index, "V5 training negatives")
    monitor_negative = mine_v5_negatives(data, monitor, vectorizer, index, "V5 monitor negatives")
    del vectorizer, index
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.V5_LR, foreach=False)
    warmup = min(max(1, round(total_steps * 0.06)), max(1, total_steps - 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: (step + 1) / warmup if step < warmup
        else max(0.0, (total_steps - step) / max(1, total_steps - warmup))
    )
    report = {
        "experiment_id": "V5", "mode": mode, "split_id": split_id, "seed": settings.SEED,
        "configuration": {"checkpoint": path.name, "device": str(device), "epochs": epochs,
                          "batch": settings.V5_BATCH, "negatives": settings.V5_NEGATIVES, "learning_rate": settings.V5_LR,
                          "temperature": settings.V5_TEMPERATURE, "warmup_steps": warmup,
                          "max_length": settings.BERT_MAX_LENGTH, "precision": "float32",
                          "checkpoint_selection": ["Recall@200", "Recall@10"]},
        "training_queries": len(train), "monitor_queries": len(monitor),
        "monitor_id": hashlib.sha256(json.dumps([data["train_ids"][i] for i in monitor])
                                     .encode()).hexdigest(),
        "steps": total_steps, "trajectory": [], "training_seconds": 0.0,
        "best_step": None, "metrics": None,
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    report["trajectory"].append({"step": 0, **v5_monitor(data, monitor, monitor_negative,
                                                         tokenizer, model, device)})
    print("V5 frozen baseline:", report["trajectory"][0]["metrics"])
    write_json(report_path, report)
    best_score = (-1.0, -1.0)
    step = 0
    loss_sum = grad_sum = 0.0
    window = 0
    for epoch in range(epochs):
        order = np.random.default_rng(settings.SEED + epoch).permutation(len(train))
        for start in tqdm(range(0, len(order), settings.V5_BATCH), desc=f"V5 epoch {epoch + 1}"):
            selected = order[start:start + settings.V5_BATCH]
            model.train()
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            logits = v5_group_logits(data, train[selected], train_negative[selected], tokenizer, model, device)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(len(selected), dtype=torch.long, device=device)
            )
            value = float(loss.detach())
            if not np.isfinite(value):
                raise ValueError("V5 loss became non-finite")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            loss_sum += value
            grad_sum += float(norm)
            window += 1
            step += 1
            report["training_seconds"] += time.perf_counter() - started
            if step == total_steps or (mode != "smoke" and step % interval == 0):
                probe = v5_monitor(data, monitor, monitor_negative, tokenizer, model, device)
                report["trajectory"].append({"step": step, "training_loss": loss_sum / window,
                                             "mean_gradient_norm": grad_sum / window, **probe})
                loss_sum = grad_sum = 0.0
                window = 0
                print(f"V5 step {step}: {probe['metrics']}, held-out loss {probe['held_out_loss']:.4f}")
                score = tuple(probe["metrics"][key] for key in ("Recall@200", "Recall@10"))
                if score > best_score:
                    best_score = score
                    report["best_step"] = step
                    if mode != "smoke":
                        tmp = best_path.with_suffix(".tmp")
                        torch.save({"model": model.state_dict(), "split_id": split_id,
                                    "step": step, "configuration": report["configuration"]}, tmp)
                        tmp.replace(best_path)
                write_json(report_path, report)

    if mode == "validation":
        saved = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        del saved
        model.eval()
        products = encode_bert(data["documents"], tokenizer, model, device, "Selected V5 catalog")
        queries = encode_bert_queries(data["train"], validation, tokenizer, model, device,
                                      "V5 full validation")
        ranked = rank_bert(queries, products, max(settings.CUTOFFS), device, "V5 full validation ranks")
        report["metrics"] = evaluate(ranked, data["labels"][validation], len(products))
        report["validation_queries"] = len(validation)
    if device.type == "cuda":
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if mode != "smoke":
        report["best_checkpoint"] = str(best_path)
    write_json(report_path, report)
    return report
