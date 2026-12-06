"""Shared BERT pooling, encoding, dense ranking, and embedding diagnostics."""

from collections import Counter
from pathlib import Path

from tqdm.auto import tqdm
import numpy as np
import torch

from .common import settings, top_k


def bert_device(setting):
    if setting == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(setting)


def bert_batch_vectors(texts, tokenizer, model, device):
    batch = tokenizer(
        texts, padding=True, truncation=True,
        max_length=settings.BERT_MAX_LENGTH, return_tensors="pt",
    ).to(device)
    hidden = model(**batch).last_hidden_state.float()
    mask = batch.attention_mask.unsqueeze(-1)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return torch.nn.functional.normalize(pooled)


@torch.inference_mode()
def encode_bert(texts, tokenizer, model, device, label):
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in tqdm(range(0, len(texts), settings.BERT_BATCH_SIZE), desc=label, unit="batch"):
        pooled = bert_batch_vectors(texts[start:start + settings.BERT_BATCH_SIZE], tokenizer, model, device)
        vectors[start:start + len(pooled)] = pooled.cpu().numpy()
    return vectors


def encode_bert_queries(records, rows, tokenizer, model, device, label):
    texts = [review["text"] for i in rows for review in records[i]["reviews"]]
    vectors = encode_bert(texts, tokenizer, model, device, label)
    pooled = vectors.reshape(len(rows), 5, -1).mean(axis=1)
    return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)


@torch.inference_mode()
def rank_bert(queries, products, k, device, label):
    k = min(k, len(products))
    catalog_vectors = torch.from_numpy(products).to(device).T
    ranked = np.empty((len(queries), k), dtype=np.int64)
    for start in tqdm(range(0, len(queries), settings.BATCH_SIZE), desc=label, unit="batch"):
        batch = torch.from_numpy(queries[start:start + settings.BATCH_SIZE]).to(device)
        block = (batch @ catalog_vectors).cpu().numpy()
        for offset, scores in enumerate(block):
            ranked[start + offset] = top_k(scores, k)
    return ranked


def load_offline_bert(checkpoint, device):
    from transformers import BertModel, BertTokenizerFast

    if not checkpoint or not Path(checkpoint).expanduser().is_dir():
        raise ValueError("Set BERT_MODEL_DIR to the approved local BERT directory")
    path = Path(checkpoint).expanduser().resolve()
    tokenizer = BertTokenizerFast.from_pretrained(str(path), local_files_only=True)
    model = BertModel.from_pretrained(str(path), local_files_only=True, add_pooling_layer=False)
    return path, tokenizer, model.to(device).eval()


def embedding_diagnostics(queries, products, gold, negative_items, ranked):
    def quantiles(values):
        return [float(x) for x in np.quantile(values, [0.1, 0.5, 0.9])]

    def spread(vectors):
        sample = vectors[:min(len(vectors), 256)]
        cosine = sample @ sample.T
        mask = ~np.eye(len(sample), dtype=bool)
        return {"mean_coordinate_variance": float(sample.var(axis=0).mean()),
                "mean_off_diagonal_cosine": float(cosine[mask].mean()) if mask.any() else None}

    top = Counter(ranked[:, 0])
    positive_cosine = (queries * products[gold]).sum(axis=1)
    negative_cosine = (queries * products[negative_items]).sum(axis=1)
    return {
        "query_embeddings": spread(queries),
        "catalog_embeddings": spread(products[np.linspace(0, len(products) - 1,
                                                          min(len(products), 256), dtype=int)]),
        "positive_cosine_p10_p50_p90": quantiles(positive_cosine),
        "negative_cosine_p10_p50_p90": quantiles(negative_cosine),
        "paired_cosine_margin_p10_p50_p90": quantiles(positive_cosine - negative_cosine),
        "distinct_top1": len(top), "most_frequent_top1_share": max(top.values()) / len(queries),
    }
