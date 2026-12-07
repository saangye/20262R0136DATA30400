"""Shared WordPiece allocation for the V6 token audit and Balanced-384 reranker."""

from bisect import bisect_right

import numpy as np
import torch
from tqdm.auto import tqdm

FIELDS = ("title", "features", "description", "store")


def join_parts(parts, *, omit_empty=False):
    included = [(i, text) for i, text in enumerate(parts) if text or not omit_empty]
    offsets, indices = [], []
    start = 0
    for i, text in included:
        offsets.append(start)
        indices.append(i)
        start += len(text) + 1
    return " ".join(text for _, text in included), (offsets, indices)


def token_groups(encoded, row, boundaries):
    """Attribute WordPieces to the review or catalog field at each offset."""
    groups = [[[] for _ in range(5)], [[] for _ in FIELDS]]
    for side, (offset, _), token in zip(encoded.sequence_ids(row),
                                         encoded["offset_mapping"][row],
                                         encoded["input_ids"][row]):
        if side is not None:
            starts, ids = boundaries[side]
            groups[side][ids[bisect_right(starts, offset) - 1]].append(token)
    return groups[0] + groups[1]


def equal_review_quotas(lengths, budget):
    """Water-fill remaining review quotas in their original order."""
    allocated = [0] * len(lengths)
    while budget:
        active = [i for i, length in enumerate(lengths) if allocated[i] < length]
        if not active:
            break
        share, remainder = divmod(budget, len(active))
        for position, i in enumerate(active):
            amount = min(lengths[i] - allocated[i], share + int(position < remainder))
            allocated[i] += amount
            budget -= amount
    return allocated


def balanced_inputs(groups, limit, tokenizer, *, select=None):
    reviews, fields = groups[:-len(FIELDS)], groups[-len(FIELDS):]
    separators = len(reviews) - 1
    review_lengths, field_lengths = [len(g) for g in reviews], [len(g) for g in fields]
    pair_specials = tokenizer.num_special_tokens_to_add(pair=True)
    content = limit - pair_specials - separators
    review_need, product_need = sum(review_lengths), sum(field_lengths)
    review_budget = min(review_need, round(0.60 * content))
    product_budget = min(product_need, content - review_budget)

    # If needed, reserve a full title while leaving one token per nonempty review.
    title_budget = min(field_lengths[0], content - sum(length > 0 for length in review_lengths))
    if product_budget < title_budget:
        product_budget = title_budget
        review_budget = min(review_budget, content - product_budget)
    review_budget += min(review_need - review_budget, content - review_budget - product_budget)
    product_budget += min(product_need - product_budget, content - review_budget - product_budget)

    review_counts = equal_review_quotas(review_lengths, review_budget)
    field_counts = []
    for length in field_lengths:
        count = min(product_budget, length)
        field_counts.append(count)
        product_budget -= count
    review_tokens = []
    for i, (tokens, count) in enumerate(zip(reviews, review_counts)):
        if i:
            review_tokens.append(tokenizer.sep_token_id)
        review_tokens.extend(tokens[:count] if select is None else select(i, count))
    product_tokens = [token for tokens, count in zip(fields, field_counts) for token in tokens[:count]]
    pair = tokenizer.build_inputs_with_special_tokens(review_tokens, product_tokens)
    retained = review_counts + field_counts
    assert len(pair) == sum(retained) + pair_specials + separators <= limit
    assert sum(retained) == min(review_need + product_need, content)
    assert all(actual == 0 or kept > 0 for actual, kept in zip(review_lengths, review_counts))
    token_types = tokenizer.create_token_type_ids_from_sequences(review_tokens, product_tokens)
    return pair, token_types, retained


def balanced_pair(groups, limit, tokenizer):
    """Return audited per-segment counts and the actual non-padding length."""
    ids, _, retained = balanced_inputs(groups, limit, tokenizer)
    return retained, len(ids)


def tokenize_segments(tokenizer, rows, *, omit_empty, label):
    """Tokenize whole joined sides once, keeping exact audit segment boundaries."""
    groups = []
    for start in tqdm(range(0, len(rows), 256), desc=label, unit="batch"):
        joined = [join_parts(parts, omit_empty=omit_empty) for parts in rows[start:start + 256]]
        encoded = tokenizer([text for text, _ in joined], add_special_tokens=False,
                            truncation=False, return_offsets_mapping=True, verbose=False)
        for i, (_, (offsets, indices)) in enumerate(joined):
            segments = [[] for _ in rows[start + i]]
            for token, (position, _) in zip(encoded["input_ids"][i], encoded["offset_mapping"][i]):
                segments[indices[bisect_right(offsets, position) - 1]].append(token)
            groups.append(tuple(np.asarray(tokens, dtype=np.int32) for tokens in segments))
    return groups


def tokenize_reviews(tokenizer, records, label):
    return tokenize_segments(tokenizer, [[review["text"] for review in record["reviews"]]
                                        for record in records], omit_empty=False, label=label)


def tokenize_products(tokenizer, metadata):
    return tokenize_segments(tokenizer, metadata, omit_empty=True, label="V6.2 product WordPieces")


def balanced_batch(tokenizer, reviews, products, limit, device):
    """Build the audited BERT inputs with right padding to the longest pair."""
    examples = [balanced_inputs((*review, *product), limit, tokenizer)
                for review, product in zip(reviews, products)]
    return pad_examples(tokenizer, examples, device)


def pad_examples(tokenizer, examples, device):
    width = max(len(ids) for ids, _, _ in examples)
    ids = np.full((len(examples), width), tokenizer.pad_token_id, dtype=np.int64)
    types = np.zeros_like(ids)
    attention = np.zeros_like(ids)
    for row, (tokens, token_types, _) in enumerate(examples):
        size = len(tokens)
        ids[row, :size] = tokens
        types[row, :size] = token_types
        attention[row, :size] = 1
    return {"input_ids": torch.from_numpy(ids).to(device),
            "token_type_ids": torch.from_numpy(types).to(device),
            "attention_mask": torch.from_numpy(attention).to(device)}
