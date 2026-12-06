"""V1 frozen BERT dense retrieval."""

from pathlib import Path
import time

import numpy as np

from .bert import bert_device, encode_bert, encode_bert_queries, rank_bert
from .common import (
    check_course_counts,
    evaluate,
    load_data,
    register_experiment,
    settings,
    validation_split,
    write_json,
    write_submission,
)


def run_v1(data_dir, output_dir, mode, checkpoint, device_setting="auto", *,
           verify_course_sizes=True):
    if mode not in {"smoke", "validation", "full"}:
        raise ValueError("Choose smoke, validation, or full")
    if not checkpoint or not Path(checkpoint).expanduser().is_dir():
        raise ValueError("Set BERT_MODEL_DIR to an approved local BERT checkpoint directory")

    from transformers import BertModel, BertTokenizerFast

    checkpoint = Path(checkpoint).expanduser().resolve()
    device = bert_device(device_setting)
    tokenizer = BertTokenizerFast.from_pretrained(str(checkpoint), local_files_only=True)
    model = BertModel.from_pretrained(str(checkpoint), local_files_only=True).eval().to(device)
    data = load_data(data_dir)
    stats = data["stats"]
    if mode == "full" and verify_course_sizes:
        check_course_counts(stats)
    if len(data["item_ids"]) < settings.TOP_K:
        raise ValueError("Catalog needs at least ten items")
    train_rows, val_rows, split_id = validation_split(
        data["labels"], data["item_ids"], data["train_ids"]
    )
    test_rows = np.arange(len(data["test_ids"]))
    folder = output_dir / "V1"
    report = {
        "experiment_id": "V1", "method": "Frozen BERT dense retrieval",
        "configuration": {
            "query": "mean of five separately encoded, normalized reviews",
            "product": ", ".join(settings.FIELDS),
            "tokenizer": "local BERT WordPiece",
            "checkpoint": checkpoint.name, "max_length": settings.BERT_MAX_LENGTH,
            "embedding_batch_size": settings.BERT_BATCH_SIZE, "device": str(device),
            "scoring": "cosine similarity", "tie_break": "catalog order",
        },
        "seed": settings.SEED, "split_id": split_id, "training_queries": len(train_rows),
        "validation_queries": len(val_rows), "metrics": None, "training_seconds": None,
        "index_seconds": None, "validation_inference_seconds": None,
        "average_validation_seconds_per_query": None,
        "test_inference_seconds": None, "submission": None,
        "kaggle_public_recall_at_10": None,
        "artifacts": {"dataset_statistics": str(folder / "dataset_statistics.json")},
    }
    write_json(folder / "dataset_statistics.json", stats)

    if mode == "smoke":
        rng = np.random.default_rng(settings.SEED)
        samples = {}
        doc_rows = rng.choice(len(data["documents"]),
                              min(settings.BERT_SMOKE_PRODUCTS, len(data["documents"])), replace=False)
        start = time.perf_counter()
        encode_bert([data["documents"][i] for i in doc_rows],
                    tokenizer, model, device, "Sample products")
        elapsed = time.perf_counter() - start
        samples["catalog"] = {
            "products": len(doc_rows), "seconds": elapsed,
            "estimated_encoding_seconds": elapsed * len(data["documents"]) / len(doc_rows),
        }
        for label, records, rows in (
            ("validation", data["train"], val_rows), ("test", data["test"], test_rows)
        ):
            sample = rng.choice(rows, min(settings.BENCHMARK_QUERIES, len(rows)), replace=False)
            start = time.perf_counter()
            encode_bert_queries(records, sample, tokenizer, model, device, f"Sample {label}")
            elapsed = time.perf_counter() - start
            samples[label] = {"queries": len(sample), "seconds": elapsed,
                              "estimated_encoding_seconds": elapsed * len(rows) / len(sample)}
        report["benchmark"] = samples
        write_json(folder / "smoke.json", report)
        return report

    start = time.perf_counter()
    products = encode_bert(data["documents"], tokenizer, model, device, "Encode catalog")
    report["index_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    queries = encode_bert_queries(data["train"], val_rows, tokenizer, model, device,
                                  "Encode validation reviews")
    ranked = rank_bert(queries, products, max(settings.CUTOFFS), device, "Rank validation")
    elapsed = time.perf_counter() - start
    report["metrics"] = evaluate(ranked, data["labels"][val_rows], len(data["item_ids"]))
    report["validation_inference_seconds"] = elapsed
    report["average_validation_seconds_per_query"] = elapsed / len(val_rows)
    registry = output_dir / "experiment_registry.json"
    report["artifacts"]["registry"] = str(registry)
    register_experiment(registry, report)
    if mode == "full":
        start = time.perf_counter()
        queries = encode_bert_queries(data["test"], test_rows, tokenizer, model, device,
                                      "Encode test reviews")
        ranked = rank_bert(queries, products, settings.TOP_K, device, "Rank test")
        report["test_inference_seconds"] = time.perf_counter() - start
        path = folder / settings.SUBMISSION_NAME
        write_submission(path, data["test_ids"], ranked, data["item_ids"])
        report["submission"] = str(path)
        register_experiment(registry, report)
    return report
