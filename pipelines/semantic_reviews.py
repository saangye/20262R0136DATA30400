"""Candidate-aware sentence selection for the Balanced-512 cross-encoder."""

import re

import numpy as np
import torch
from tqdm.auto import tqdm

from .automation import auto_cache_array, auto_guard
from .balanced import balanced_inputs, pad_examples
from .bert import bert_batch_vectors
from .common import settings


SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
MAX_TOKENS = 512
SENTENCE_BLOCK = 512


def split_reviews(records):
    return [[[part.strip() for part in SENTENCE_BREAK.split(review["text"]) if part.strip()]
             for review in row["reviews"]] for row in records]


def prepare_sentences(folder, rows, tokenizer, encoder, device, deadline, *, reuse_from=None):
    """Cache normalized sentence vectors in dataset order without writing text to disk."""
    folder.mkdir(parents=True, exist_ok=True)
    texts = [text for row in rows for review in row for text in review]
    starts = [0]
    for row in rows:
        starts.append(starts[-1] + sum(map(len, row)))
    tokens = []
    vectors = np.empty((len(texts), encoder.config.hidden_size), dtype=np.float16)
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), SENTENCE_BLOCK), desc="V6.3 sentences", unit="shard"):
            auto_guard(deadline)
            block = texts[start:start + SENTENCE_BLOCK]
            pieces = tokenizer(block, add_special_tokens=False, verbose=False)["input_ids"]
            tokens.extend(np.asarray(ids, dtype=np.int32) for ids in pieces)

            def build():
                parts = []
                for i in range(0, len(block), settings.BERT_BATCH_SIZE):
                    auto_guard(deadline)
                    batch = bert_batch_vectors(block[i:i + settings.BERT_BATCH_SIZE], tokenizer, encoder, device)
                    parts.append(batch.cpu().numpy().astype(np.float16))
                return np.concatenate(parts)

            name = f"{start:08d}.npy"

            def valid(array):
                return array.shape == (len(block), encoder.config.hidden_size) and array.dtype == np.float16

            if reuse_from is not None and (reuse_from / name).is_file():
                try:
                    previous = np.load(reuse_from / name, allow_pickle=False)
                    if valid(previous) and np.isfinite(previous).all():
                        vectors[start:start + len(block)] = previous
                        continue
                except (ValueError, OSError, EOFError):
                    pass
            vectors[start:start + len(block)] = auto_cache_array(folder / name, build, valid)
    result = []
    for i, row in enumerate(rows):
        a, b = starts[i:i + 2]
        group = tokens[a:b]
        counts = np.cumsum([0, *map(len, row)])
        reviews = [group[lo:hi] for lo, hi in zip(counts, counts[1:])]
        joined = [np.concatenate(parts) if parts else np.empty(0, dtype=np.int32) for parts in reviews]
        result.append((reviews, joined, counts, vectors[a:b]))
    return result


def select_tokens(sentences, scores, budget, fraction):
    total = sum(map(len, sentences))
    if total <= budget:
        return np.concatenate(sentences) if sentences else []
    ranges = np.zeros(len(sentences), dtype=np.int32)
    prefix = min(budget, round(budget * fraction))
    if budget and fraction:
        prefix = max(1, prefix)
    for i, tokens in enumerate(sentences):
        length = len(tokens)
        if prefix and length:
            ranges[i] = min(length, prefix)
            prefix -= ranges[i]
    rest = budget - ranges.sum()
    order = np.argsort(-np.asarray(scores), kind="stable")
    for i in order:
        remaining = len(sentences[i]) - ranges[i]
        if 0 < remaining <= rest:
            ranges[i] += remaining
            rest -= remaining
    for i in order:
        if not rest:
            break
        count = min(rest, len(sentences[i]) - ranges[i])
        ranges[i] += count
        rest -= count
    return np.concatenate([tokens[:count] for tokens, count in zip(sentences, ranges) if count]) if budget else []


class SemanticForward:
    def __init__(self, prefix_fraction):
        self.prefix_fraction = prefix_fraction

    def collate(self, reviews, products, tokenizer, device):
        """Compute one dense similarity matrix per distinct query in a batch."""
        by_query = {}
        for index, row in enumerate(reviews):
            by_query.setdefault(id(row), []).append(index)
        examples = [None] * len(reviews)
        for indices in by_query.values():
            sentences, joined, offsets, vectors = reviews[indices[0]]
            item_vectors = np.stack([products[i][1] for i in indices])
            similarities = item_vectors @ vectors.astype(np.float32).T
            for scores, i in zip(similarities, indices):
                def select(review, quota):
                    return select_tokens(sentences[review], scores[offsets[review]:offsets[review + 1]],
                                         quota, self.prefix_fraction)

                examples[i] = balanced_inputs((*joined, *products[i][0]), MAX_TOKENS, tokenizer, select=select)
        return pad_examples(tokenizer, examples, device)

    def __call__(self, reviews, products, tokenizer, model, device, bf16):
        batch = self.collate(reviews, products, tokenizer, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            return model(batch).float()
