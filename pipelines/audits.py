"""Historical BM25 replay and paired V2 checkpoint diagnostics."""

from collections import Counter
from html import unescape
import random
import re

from tqdm.auto import tqdm
import numpy as np
import torch

from .bert import (
    bert_device,
    embedding_diagnostics,
    encode_bert,
    encode_bert_queries,
    load_offline_bert,
    rank_bert,
)
from .bm25 import build_bm25, rank_queries, tokenize
from .common import (
    check_rankings,
    evaluate,
    load_data,
    metadata_text,
    query_text,
    read_records,
    settings,
    validation_split,
    write_json,
)


def run_bm25_audit(data_dir, output_dir):
    import math
    import sqlite3

    fields = ("title", "store", "features", "description")
    token = re.compile(r"[^\W_]+", re.UNICODE)
    markup = re.compile(r"<[^>]+>|\[\[(?:VIDEO|IMAGE)ID:[^\]]+\]\]", re.I)

    def tokenize_legacy(text):
        return token.findall(markup.sub(" ", unescape(text or "")).lower())

    data = load_data(data_dir)
    catalog, _ = read_records(data_dir / "catalog.json", "item_id")
    size = len(catalog)
    _, val_rows, split_id = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    historical = np.asarray(random.Random(settings.SEED).sample(
        range(len(data["train"])), min(500, len(data["train"]))
    ))
    # Reproduce the legacy SQLite scoring and catalog-order fallback.
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE products USING fts5(title, store, features, "
                   "description, tokenize='unicode61 remove_diacritics 0')")
        db.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?)",
            (tuple(" ".join(tokenize_legacy(metadata_text(item.get(field)))) for field in fields)
             for item in catalog),
        )
        db.execute("CREATE VIRTUAL TABLE vocabulary USING fts5vocab(products, 'row')")
        frequencies = dict(db.execute("SELECT term, doc FROM vocabulary"))

        def legacy_rank(record):
            counts = Counter(t for t in tokenize_legacy(query_text(record)) if t in frequencies)
            terms = sorted(counts, key=lambda t: (
                -math.log1p(counts[t]) * math.log((size + 1) / frequencies[t]), t
            ))[:32]
            selected = []
            if terms:
                match = " OR ".join(f'"{term}"' for term in terms)
                selected = [rowid - 1 for rowid, in db.execute(
                    "SELECT rowid FROM products WHERE products MATCH ? "
                    "ORDER BY bm25(products, 4.0, 2.0, 1.0, 1.0), rowid LIMIT ?",
                    (match, settings.TOP_K),
                )]
            existing = set(selected)
            selected.extend(i for i in range(min(settings.TOP_K, size)) if i not in existing)
            return selected[:settings.TOP_K]

        vectorizer, _, index = build_bm25(data["documents"])
        results = {}
        for label, rows in (("historical_sample", historical), ("shared_validation", val_rows)):
            records = [data["train"][i] for i in rows]
            baseline = rank_queries(vectorizer.transform(query_text(r) for r in records),
                                    index, settings.TOP_K, f"V0 {label}")
            old = np.asarray([legacy_rank(r) for r in tqdm(records, desc=f"Legacy {label}")])
            gold = data["labels"][rows]
            for ranking in (baseline, old):
                check_rankings(ranking, len(rows), min(settings.TOP_K, size), size)
            results[label] = {
                "queries": len(rows),
                "v0_recall_at_10": float((baseline == gold[:, None]).any(axis=1).mean()),
                "legacy_recall_at_10": float((old == gold[:, None]).any(axis=1).mean()),
                "mean_v0_token_count": float(np.mean([len(tokenize(query_text(r))) for r in records])),
            }
    finally:
        db.close()
    result = {
        "split_id": split_id, "catalog_items": size,
        "sample_overlap": len(set(historical).intersection(val_rows)),
        "results": results,
    }
    write_json(output_dir / "diagnostics" / "bm25.json", result)
    return result


def v2_endpoint_loss(queries, products, gold):
    loss_sum, count = 0.0, 0
    for i in range(0, len(gold), settings.V2_TRAIN_BATCH):
        items, targets = np.unique(gold[i:i + settings.V2_TRAIN_BATCH], return_inverse=True)
        if len(items) < 2:
            continue
        logits = torch.from_numpy(queries[i:i + len(targets)] @ products[items].T) / settings.V2_TEMPERATURE
        loss_sum += torch.nn.functional.cross_entropy(
            logits, torch.from_numpy(targets).long(), reduction="sum"
        ).item()
        count += len(targets)
    return loss_sum / count if count else None


def run_v2_audit(data_dir, output_dir, checkpoint, trained_path, device_setting):
    device = bert_device(device_setting)
    path, tokenizer, model = load_offline_bert(checkpoint, device)
    data = load_data(data_dir)
    train, validation, split_id = validation_split(data["labels"], data["item_ids"], data["train_ids"])
    rng = np.random.default_rng(settings.SEED)
    subsets = {
        key: rng.choice(rows, min(settings.V5_MONITOR_QUERIES, len(rows)), replace=False)
        for key, rows in (("training", train), ("held_out", validation))
    }
    negatives = {}
    for key, rows in subsets.items():
        gold = data["labels"][rows]
        draws = rng.integers(0, len(data["documents"]) - 1, size=len(rows))
        negatives[key] = draws + (draws >= gold)
    saved = torch.load(trained_path, map_location="cpu", weights_only=True)
    signature = saved["signature"]
    if (signature["split_id"] != split_id or signature["configuration"]["checkpoint"] != path.name
            or signature["configuration"]["max_length"] != settings.BERT_MAX_LENGTH
            or saved["state"]["epoch"] < signature["configuration"]["epochs"]):
        raise ValueError("V2 checkpoint is incomplete or differs from the audit split or model")
    report = {"split_id": split_id, "fitted_configuration": signature["configuration"],
              "historical_epoch_losses": saved["state"]["losses"], "endpoints": {}}
    for label in ("frozen", "fine_tuned"):
        if label == "fine_tuned":
            # V2 saved a pooler. Neither V1 nor V2 uses it for retrieval.
            state = {key: val for key, val in saved["model"].items() if not key.startswith("pooler.")}
            model.load_state_dict(state)
        products = encode_bert(data["documents"], tokenizer, model, device, f"{label} catalog")
        results = {}
        for key, rows in subsets.items():
            queries = encode_bert_queries(data["train"], rows, tokenizer, model, device,
                                          f"{label} {key}")
            gold = data["labels"][rows]
            ranked = rank_bert(queries, products, max(settings.CUTOFFS), device, f"{label} {key} ranks")
            results[key] = {
                "queries": len(rows), "metrics": evaluate(ranked, gold, len(products)),
                "in_batch_loss": v2_endpoint_loss(queries, products, gold),
                **embedding_diagnostics(queries, products, gold, negatives[key], ranked),
            }
        report["endpoints"][label] = results
    write_json(output_dir / "diagnostics" / "v2.json", report)
    return report
