"""CPU-only, aggregate V6 preprocessing audit. Run from the repository root."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from transformers import BertTokenizerFast
from transformers.utils import logging

from pipelines.balanced import FIELDS, balanced_pair, equal_review_quotas, join_parts, token_groups
from pipelines.common import configure, metadata_text, query_text, read_records, validation_split, write_json


LIMITS = (256, 384, 512)
SEED = 42
PAIRS = 1000


def check_synthetic(tokenizer):
    review = ["One unit", "two", "", "four parts", "five"]
    product = ["A title", "", "Two useful parts", "Fixture store"]
    q, qb = join_parts(review)
    p, pb = join_parts(product, omit_empty=True)
    encoded = tokenizer([q], [p], truncation=False, return_offsets_mapping=True)
    groups = token_groups(encoded, 0, (qb, pb))
    assert [len(group) for group in groups] == [2, 1, 0, 2, 1, 2, 0, 3, 2]
    assert equal_review_quotas([1, 10, 10, 0, 10], 13) == [1, 4, 4, 0, 4]
    assert balanced_pair(groups, 256, tokenizer) == ([len(group) for group in groups], 20)
    synthetic = [[10] * length for length in (30, 30, 30, 30, 30, 103, 70, 80, 80)]
    counts, length = balanced_pair(synthetic, 256, tokenizer)
    assert length == 256 and counts[5] == 103 and all(count >= 1 for count in counts[:5])
    assert max(counts[:5]) - min(counts[:5]) <= 1
    assert counts[6:] == [0, 0, 0]


def percentage(numerator, denominator):
    return round(100 * float(numerator) / float(denominator), 4) if denominator else None


def summarize(original, retained, lengths, limit):
    def retention(a, b, *, median=False):
        if median:
            nonempty = a > 0
            return round(100 * float(np.median(b[nonempty] / a[nonempty])), 4)
        return percentage(b.sum(), a.sum())

    def segment(column):
        before, after = original[:, column], retained[:, column]
        present = before > 0
        return {
            "nonempty_pairs": int(present.sum()),
            "content_tokens_retained_pct": retention(before, after),
            "nonempty_segments_with_any_tokens_pct": percentage((after > 0).sum(), present.sum()),
            "nonempty_segments_fully_retained_pct": percentage(
                ((after == before) & present).sum(), present.sum()
            ),
        }

    present_all = (retained[:, :5] > 0).all(axis=1)
    initially_all = (original[:, :5] > 0).all(axis=1)
    unused = limit - lengths
    per_side = {}
    for side, columns in (("overall", slice(None)), ("review", slice(0, 5)),
                          ("product", slice(5, None))):
        a, b = original[:, columns].sum(axis=1), retained[:, columns].sum(axis=1)
        per_side[side] = {"content_tokens_retained_pct": retention(a, b),
                          "median_pair_retention_pct": retention(a, b, median=True)}
    return {
        **per_side,
        "pairs_retaining_all_five_reviews_pct": percentage(present_all.sum(), len(original)),
        "pairs_retaining_all_five_reviews": int(present_all.sum()),
        "pairs_with_five_nonempty_reviews_before_truncation": int(initially_all.sum()),
        "pairs_retaining_all_five_reviews_in_full_pct": percentage(
            (((original[:, :5] == retained[:, :5]).all(axis=1)) & initially_all).sum(), len(original)
        ),
        "reviews": {str(i + 1): segment(i) for i in range(5)},
        "metadata_fields": {field: segment(5 + i) for i, field in enumerate(FIELDS)},
        "sequence_length_mean": round(float(lengths.mean()), 4),
        "sequence_length_median": float(np.median(lengths)),
        "unused_tokens_mean": round(float(unused.mean()), 4),
        "unused_tokens_median": float(np.median(unused)),
        "pairs_with_unused_tokens_pct": percentage((unused > 0).sum(), len(original)),
    }


def audit(data_dir, tokenizer_dir, previous_audit):
    configure({"SEED": SEED, "VALIDATION_FRACTION": 0.20})
    tokenizer = BertTokenizerFast.from_pretrained(str(tokenizer_dir.resolve()), local_files_only=True)
    check_synthetic(tokenizer)
    train, query_ids = read_records(data_dir / "train_gold.json", "query_id")
    catalog, item_ids = read_records(data_dir / "catalog.json", "item_id")
    item_index = {item_id: i for i, item_id in enumerate(item_ids)}
    labels = np.array([item_index[record["item_id"]] for record in train])
    _, validation, split_id = validation_split(labels, item_ids, query_ids)
    previous = json.loads(previous_audit.read_text(encoding="utf-8"))
    if split_id != previous["split_id"] or SEED != previous["seed"] or PAIRS != previous["pairs"]:
        raise ValueError("Sample configuration differs from the earlier audit")
    sample = np.sort(np.random.default_rng(SEED).choice(validation, PAIRS, replace=False))
    original = []
    retained = {(strategy, limit): [] for strategy in ("longest_first", "balanced") for limit in LIMITS}
    lengths = {key: [] for key in retained}
    for start in range(0, len(sample), 32):
        rows = sample[start:start + 32]
        queries, products, boundaries = [], [], []
        for i in rows:
            review_texts = [r["text"] for r in train[i]["reviews"]]
            assert len(review_texts) == 5
            query, qb = join_parts(review_texts)
            assert query == query_text(train[i])
            product, pb = join_parts([metadata_text(catalog[labels[i]].get(field)) for field in FIELDS],
                                     omit_empty=True)
            queries.append(query)
            products.append(product)
            boundaries.append((qb, pb))
        uncut = tokenizer(queries, products, truncation=False, return_offsets_mapping=True)
        prefixes = {limit: tokenizer(queries, products, padding=True, truncation="longest_first",
                                     max_length=limit, return_offsets_mapping=True) for limit in LIMITS}
        for row, spans in enumerate(boundaries):
            groups = token_groups(uncut, row, spans)
            original.append([len(tokens) for tokens in groups])
            for limit, prefix in prefixes.items():
                kept = [len(tokens) for tokens in token_groups(prefix, row, spans)]
                prefix_length = sum(prefix["attention_mask"][row])
                assert prefix_length == sum(kept) + tokenizer.num_special_tokens_to_add(pair=True) <= limit
                retained["longest_first", limit].append(kept)
                lengths["longest_first", limit].append(prefix_length)
                balanced, balanced_length = balanced_pair(groups, limit, tokenizer)
                retained["balanced", limit].append(balanced)
                lengths["balanced", limit].append(balanced_length)
    original = np.asarray(original)
    results = {}
    for (strategy, limit), kept in retained.items():
        key = f"{strategy}_{limit}"
        kept = np.asarray(kept)
        assert (kept <= original).all()
        results[key] = summarize(original, kept, np.asarray(lengths[strategy, limit]), limit)
        if strategy == "longest_first":
            prior = previous["results"][str(limit)]
            missing = ((original[:, :5] > 0) & (kept[:, :5] == 0)).sum(axis=0).tolist()
            assert missing == prior["nonempty_reviews_fully_removed_by_position"]
            query_median = results[key]["review"]["median_pair_retention_pct"]
            product_median = results[key]["product"]["median_pair_retention_pct"]
            assert abs(query_median - 100 * prior["median_query_fraction_retained"]) <= 0.0051
            assert abs(product_median - 100 * prior["median_product_fraction_retained"]) <= 0.0051
    return {
        "pairs": PAIRS, "seed": SEED, "split_id": split_id, "tokenizer": tokenizer_dir.name,
        "irrelevant_candidates_sampled": 0,
        "balanced_review_target_pct": 60, "balanced_product_target_pct": 40,
        "pair_special_tokens": tokenizer.num_special_tokens_to_add(pair=True),
        "balanced_internal_review_separators": 4,
        "results": results,
    }


def main():
    logging.set_verbosity_error()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("DATA304_DATA_DIR", ".")))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("artifacts/models/bert-base-uncased-26c976d"))
    parser.add_argument("--previous-audit", type=Path, default=Path("artifacts/V6/token_length_audit_limits.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/V6/token_retention_ablation.json"))
    args = parser.parse_args()
    result = audit(args.data_dir.expanduser(), args.tokenizer_dir.expanduser(), args.previous_audit)
    write_json(args.output, result)
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Keep dataset and tokenizer exception values out of tool output.
        print(f"Audit stopped: {type(error).__name__}", file=sys.stderr)
        sys.exit(1)
