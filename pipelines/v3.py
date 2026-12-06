"""V3 BM25 candidates and BERT cross-encoder reranking."""

from pathlib import Path
import time

from tqdm.auto import tqdm
import numpy as np
import torch

from .bert import bert_device
from .bm25 import build_bm25, rank_queries
from .common import (
    check_course_counts,
    evaluate,
    load_data,
    query_text,
    register_experiment,
    settings,
    validation_split,
    write_json,
    write_submission,
)
from .training import train_ranker


class BertReranker(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.score = torch.nn.Linear(encoder.config.hidden_size, 1)

    def forward(self, tokens):
        hidden = self.encoder(**tokens).last_hidden_state
        return self.score(hidden[:, 0]).squeeze(-1)


def score_v3_pairs(query_texts, product_texts, tokenizer, model, device):
    tokens = tokenizer(
        query_texts, product_texts, padding=True, truncation="longest_first",
        max_length=settings.V3_MAX_LENGTH, return_tensors="pt",
    ).to(device)
    return model(tokens)


def v3_training_batch(data, rows, tokenizer, model, device):
    queries, documents = [], []
    for row in rows:
        products = data["v3_training_candidates"][row]
        queries.extend([query_text(data["train"][row])] * len(products))
        documents.extend(data["documents"][item] for item in products)
    scores = score_v3_pairs(queries, documents, tokenizer, model, device)
    logits = scores.reshape(len(rows), settings.V3_NEGATIVES + 1)
    # The positive is explicitly placed in the first column of each group.
    targets = torch.zeros(len(rows), dtype=torch.long, device=device)
    return torch.nn.functional.cross_entropy(logits, targets)


def v3_candidates(records, vectorizer, index, label):
    counts = vectorizer.transform(query_text(record) for record in records)
    return rank_queries(counts, index, settings.V3_CANDIDATES, label)


@torch.inference_mode()
def rerank_v3(records, candidates, documents, tokenizer, model, device, label):
    model.eval()
    scores = np.empty(candidates.shape, dtype=np.float32)
    flat_items = candidates.ravel()
    flat_scores = scores.ravel()
    width = candidates.shape[1]
    texts = [query_text(record) for record in records]
    for start in tqdm(range(0, len(flat_items), settings.V3_SCORE_BATCH), desc=label, unit="batch"):
        stop = min(start + settings.V3_SCORE_BATCH, len(flat_items))
        query_batch = [texts[position // width] for position in range(start, stop)]
        product_batch = [documents[item] for item in flat_items[start:stop]]
        batch_scores = score_v3_pairs(query_batch, product_batch, tokenizer, model, device)
        flat_scores[start:stop] = batch_scores.float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("V3 reranker returned non-finite scores")
    return np.take_along_axis(candidates, np.argsort(-scores, axis=1, kind="stable"), axis=1)


def run_v3(data_dir, output_dir, mode, checkpoint, device_setting="auto", *,
           verify_course_sizes=True):
    if mode not in {"smoke", "validation", "full"}:
        raise ValueError("Choose smoke, validation, or full")
    if not checkpoint or not Path(checkpoint).expanduser().is_dir():
        raise ValueError("Set BERT_MODEL_DIR to the approved local BERT checkpoint directory")
    if not (settings.TOP_K <= settings.V3_CANDIDATES and 1 <= settings.V3_NEGATIVES < settings.V3_CANDIDATES):
        raise ValueError("V3 requires at least ten candidates and fewer negatives than candidates")

    from transformers import BertModel, BertTokenizerFast

    checkpoint = Path(checkpoint).expanduser().resolve()
    device = bert_device(device_setting)
    tokenizer = BertTokenizerFast.from_pretrained(str(checkpoint), local_files_only=True)
    torch.manual_seed(settings.SEED)
    encoder = BertModel.from_pretrained(str(checkpoint), local_files_only=True,
                                        add_pooling_layer=False)
    model = BertReranker(encoder).to(device)
    data = load_data(data_dir)
    if mode == "full" and verify_course_sizes:
        check_course_counts(data["stats"])
    catalog_size = len(data["item_ids"])
    if catalog_size < max(settings.TOP_K, settings.V3_NEGATIVES + 1):
        raise ValueError("Catalog is too small for V3")
    train_rows, val_rows, split_id = validation_split(
        data["labels"], data["item_ids"], data["train_ids"]
    )
    validation_size = len(val_rows)
    smoke = mode == "smoke"
    if smoke:
        rng = np.random.default_rng(settings.SEED)
        train_rows = rng.permutation(train_rows)[:settings.V3_SMOKE_STEPS * settings.V3_TRAIN_BATCH]
        val_rows = rng.permutation(val_rows)[:16]

    folder = output_dir / "V3"
    checkpoint_path = folder / "training.pt"
    config = {
        "checkpoint": checkpoint.name, "device": str(device), "epochs": settings.V3_EPOCHS,
        "training_batch_size": settings.V3_TRAIN_BATCH, "learning_rate": settings.V3_LEARNING_RATE,
        "max_length": settings.V3_MAX_LENGTH, "candidates": settings.V3_CANDIDATES,
        "hard_negatives": settings.V3_NEGATIVES, "objective": "groupwise cross-entropy",
        "candidate_generator": "V0 BM25", "bm25": {"k1": settings.K1, "b": settings.B, "epsilon": settings.EPSILON},
    }
    signature = {
        "version": 1, "configuration": config, "split_id": split_id, "seed": settings.SEED,
        "data_files": {name: (data_dir / name).stat().st_mtime_ns
                       for name in ("catalog.json", "train_gold.json")},
        "model_files": {file.name: [file.stat().st_size, file.stat().st_mtime_ns]
                        for file in checkpoint.iterdir() if file.is_file()},
    }
    start = time.perf_counter()
    vectorizer, _, index = build_bm25(data["documents"])
    index_seconds = time.perf_counter() - start
    start = time.perf_counter()
    mined = v3_candidates([data["train"][i] for i in train_rows], vectorizer, index,
                          "Mine V3 training negatives")
    data["v3_training_candidates"] = {}
    for row, candidates in zip(train_rows, mined):
        gold = data["labels"][row]
        negatives = candidates[candidates != gold][:settings.V3_NEGATIVES]
        data["v3_training_candidates"][row] = (gold, *negatives)
    mining_seconds = time.perf_counter() - start

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    state = train_ranker(
        data, train_rows, tokenizer, model, device, signature,
        None if smoke else checkpoint_path, smoke,
        batch_loss=v3_training_batch, learning_rate=settings.V3_LEARNING_RATE,
        num_epochs=settings.V3_EPOCHS, batch_size=settings.V3_TRAIN_BATCH, smoke_steps=settings.V3_SMOKE_STEPS,
        checkpoint_interval=settings.V3_CHECKPOINT_INTERVAL, experiment="V3",
    )
    report = {
        "experiment_id": "V3", "method": "BM25 + fine-tuned BERT reranker",
        "configuration": config, "seed": settings.SEED, "split_id": split_id,
        "training_queries": len(train_rows), "validation_queries": len(val_rows),
        "training_seconds": state["seconds"], "training_losses": state["losses"],
        "index_seconds": index_seconds, "negative_mining_seconds": mining_seconds,
        "metrics": None, "validation_inference_seconds": None,
        "average_validation_seconds_per_query": None, "test_inference_seconds": None,
        "submission": None, "kaggle_public_recall_at_10": None, "artifacts": {},
    }
    if device.type == "cuda":
        report["training_peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    validation = [data["train"][i] for i in val_rows]
    start = time.perf_counter()
    candidates = v3_candidates(validation, vectorizer, index, "V3 validation candidates")
    score_start = time.perf_counter()
    ranked = rerank_v3(validation, candidates, data["documents"], tokenizer, model, device,
                       "Rerank V3 validation")
    score_seconds = time.perf_counter() - score_start
    elapsed = time.perf_counter() - start
    if smoke:
        throughput = candidates.size / score_seconds
        report["benchmark"] = {
            "validation_pairs": candidates.size, "rerank_seconds": score_seconds,
            "pairs_per_second": throughput,
            "estimated_validation_rerank_seconds":
                validation_size * candidates.shape[1] / throughput,
            "estimated_test_rerank_seconds": len(data["test"]) * candidates.shape[1] / throughput,
        }
        write_json(folder / "smoke.json", report)
        return report

    cutoffs = tuple(sorted({k for k in settings.CUTOFFS if k <= settings.V3_CANDIDATES} | {settings.V3_CANDIDATES}))
    gold = data["labels"][val_rows]
    baseline = evaluate(candidates, gold, catalog_size, cutoffs)
    report["metrics"] = evaluate(ranked, gold, catalog_size, cutoffs)
    report["bm25_shortlist_metrics"] = baseline
    report["candidate_recall"] = baseline[f"Recall@{settings.V3_CANDIDATES}"]
    report["validation_inference_seconds"] = elapsed
    report["average_validation_seconds_per_query"] = elapsed / len(val_rows)
    registry = output_dir / "experiment_registry.json"
    report["artifacts"] = {"registry": str(registry), "training_checkpoint": str(checkpoint_path)}
    register_experiment(registry, report)
    if mode == "full":
        start = time.perf_counter()
        candidates = v3_candidates(data["test"], vectorizer, index, "V3 test candidates")
        ranked = rerank_v3(data["test"], candidates, data["documents"], tokenizer, model,
                           device, "Rerank V3 test")
        report["test_inference_seconds"] = time.perf_counter() - start
        path = folder / settings.SUBMISSION_NAME
        write_submission(path, data["test_ids"], ranked[:, :settings.TOP_K], data["item_ids"])
        report["submission"] = str(path)
        register_experiment(registry, report)
    return report
