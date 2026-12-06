"""V2 fine-tuned BERT bi-encoder."""

from pathlib import Path
import time

import numpy as np
import torch

from .bert import bert_batch_vectors, bert_device, encode_bert, encode_bert_queries, rank_bert
from .common import (
    check_course_counts,
    check_rankings,
    evaluate,
    load_data,
    register_experiment,
    settings,
    validation_split,
    write_json,
    write_submission,
)
from .training import train_ranker


def v2_training_batch(data, rows, tokenizer, model, device):
    # One column per distinct product keeps repeated positives out of the negatives.
    products, targets = np.unique(data["labels"][rows], return_inverse=True)
    if len(products) < 2:
        return None
    reviews = [review["text"] for row in rows for review in data["train"][row]["reviews"]]
    texts = reviews + [data["documents"][i] for i in products]
    vectors = bert_batch_vectors(texts, tokenizer, model, device)
    reviews = vectors[:len(reviews)].reshape(len(rows), 5, -1)
    queries = torch.nn.functional.normalize(reviews.mean(dim=1))
    logits = (queries @ vectors[len(rows):].T) / settings.V2_TEMPERATURE
    return torch.nn.functional.cross_entropy(logits, torch.from_numpy(targets).long().to(device))


def run_v2(data_dir, output_dir, mode, checkpoint, device_setting="auto", *,
           verify_course_sizes=True):
    if mode not in {"smoke", "validation", "full"}:
        raise ValueError("Choose smoke, validation, or full")
    if not checkpoint or not Path(checkpoint).expanduser().is_dir():
        raise ValueError("Set BERT_MODEL_DIR to the approved local BERT checkpoint directory")
    if settings.V2_EPOCHS < 1 or settings.V2_TRAIN_BATCH < 2 or settings.V2_CHECKPOINT_INTERVAL < 1:
        raise ValueError("V2 requires epochs and checkpoint interval >= 1 and batch size >= 2")

    from transformers import BertModel, BertTokenizerFast

    checkpoint = Path(checkpoint).expanduser().resolve()
    device = bert_device(device_setting)
    tokenizer = BertTokenizerFast.from_pretrained(str(checkpoint), local_files_only=True)
    model = BertModel.from_pretrained(str(checkpoint), local_files_only=True).to(device)
    data = load_data(data_dir)
    if mode == "full" and verify_course_sizes:
        check_course_counts(data["stats"])
    if len(data["item_ids"]) < settings.TOP_K:
        raise ValueError("Catalog needs at least ten items")
    train_rows, val_rows, split_id = validation_split(
        data["labels"], data["item_ids"], data["train_ids"]
    )
    folder = output_dir / "V2"
    checkpoint_path = folder / "training.pt"
    smoke = mode == "smoke"
    config = {
        "checkpoint": checkpoint.name, "device": str(device), "epochs": settings.V2_EPOCHS,
        "training_batch_size": settings.V2_TRAIN_BATCH, "learning_rate": settings.V2_LEARNING_RATE,
        "temperature": settings.V2_TEMPERATURE, "max_length": settings.BERT_MAX_LENGTH,
        "query": "mean of five separately encoded, normalized reviews",
        "product": ", ".join(settings.FIELDS), "scoring": "cosine similarity",
        "objective": "cross-entropy over distinct in-batch products",
    }
    signature = {
        "version": 1, "configuration": config, "split_id": split_id, "seed": settings.SEED,
        "data_files": {name: [info.st_size, info.st_mtime_ns]
                       for name in ("catalog.json", "train_gold.json")
                       for info in [(data_dir / name).stat()]},
        "model_files": {file.name: [file.stat().st_size, file.stat().st_mtime_ns]
                        for file in checkpoint.iterdir() if file.is_file()},
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    state = train_ranker(
        data, train_rows, tokenizer, model, device, signature,
        None if smoke else checkpoint_path, smoke,
        batch_loss=v2_training_batch, learning_rate=settings.V2_LEARNING_RATE,
        num_epochs=settings.V2_EPOCHS, batch_size=settings.V2_TRAIN_BATCH, smoke_steps=settings.V2_SMOKE_STEPS,
        checkpoint_interval=settings.V2_CHECKPOINT_INTERVAL, experiment="V2",
    )
    report = {
        "experiment_id": "V2", "method": "Fine-tuned BERT learning-to-rank",
        "configuration": config, "seed": settings.SEED, "split_id": split_id,
        "training_queries": len(train_rows), "validation_queries": len(val_rows),
        "training_seconds": state["seconds"], "training_losses": state["losses"],
        "metrics": None, "index_seconds": None, "validation_inference_seconds": None,
        "average_validation_seconds_per_query": None, "test_inference_seconds": None,
        "submission": None, "kaggle_public_recall_at_10": None, "artifacts": {},
    }
    if device.type == "cuda":
        report["training_peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if smoke:
        docs = data["documents"][:min(settings.BERT_SMOKE_PRODUCTS, len(data["documents"]))]
        products = encode_bert(docs, tokenizer, model, device, "V2 sample catalog")
        queries = encode_bert_queries(data["train"], val_rows[:1], tokenizer, model, device,
                                      "V2 sample query")
        ranked = rank_bert(queries, products, settings.TOP_K, device, "V2 sample ranking")
        check_rankings(ranked, 1, settings.TOP_K, len(docs))
        write_json(folder / "smoke.json", report)
        return report

    start = time.perf_counter()
    products = encode_bert(data["documents"], tokenizer, model, device, "Encode V2 catalog")
    report["index_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    queries = encode_bert_queries(data["train"], val_rows, tokenizer, model, device,
                                  "Encode V2 validation")
    ranked = rank_bert(queries, products, max(settings.CUTOFFS), device, "Rank V2 validation")
    elapsed = time.perf_counter() - start
    report["metrics"] = evaluate(ranked, data["labels"][val_rows], len(data["item_ids"]))
    report["validation_inference_seconds"] = elapsed
    report["average_validation_seconds_per_query"] = elapsed / len(val_rows)
    registry = output_dir / "experiment_registry.json"
    report["artifacts"] = {"registry": str(registry), "training_checkpoint": str(checkpoint_path)}
    register_experiment(registry, report)
    if mode == "full":
        start = time.perf_counter()
        queries = encode_bert_queries(data["test"], np.arange(len(data["test_ids"])),
                                      tokenizer, model, device, "Encode V2 test")
        ranked = rank_bert(queries, products, settings.TOP_K, device, "Rank V2 test")
        report["test_inference_seconds"] = time.perf_counter() - start
        path = folder / settings.SUBMISSION_NAME
        write_submission(path, data["test_ids"], ranked, data["item_ids"])
        report["submission"] = str(path)
        register_experiment(registry, report)
    return report
