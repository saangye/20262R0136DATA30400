"""V0 lexical retrieval and the BM25 index shared by later experiments."""

from collections import Counter
from html import unescape
import json
import re
import time
import unicodedata

from sklearn.feature_extraction.text import CountVectorizer
from tqdm.auto import tqdm
import numpy as np

from .common import (
    check_course_counts,
    evaluate,
    load_data,
    query_text,
    register_experiment,
    settings,
    top_k,
    validation_split,
    write_json,
    write_submission,
)


MARKUP = re.compile(r"<[^>]*>")


TERMS = re.compile(r"[^\W_]+(?:[.\-_/][^\W_]+)*")


def tokenize(text):
    normalized = unicodedata.normalize("NFKC", unescape(text)).casefold()
    return TERMS.findall(MARKUP.sub(" ", normalized))


def build_bm25(documents):
    vectorizer = CountVectorizer(analyzer=tokenize, dtype=np.float64)
    counts = vectorizer.fit_transform(tqdm(documents, desc="Index catalog"))
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    df = np.bincount(counts.indices, minlength=counts.shape[1])
    idf = np.log(counts.shape[0] - df + 0.5) - np.log(df + 0.5)
    idf[idf < 0] = settings.EPSILON * idf.mean()
    scale = settings.K1 * (1 - settings.B + settings.B * lengths / lengths.mean())
    weights = counts.copy()
    weights.data *= (settings.K1 + 1) * idf[counts.indices] / (
        counts.data + np.repeat(scale, np.diff(counts.indptr))
    )
    return vectorizer, counts, weights.T.tocsr()


def rank_queries(queries, index, k, description):
    k = min(k, index.shape[1])
    ranked = np.empty((queries.shape[0], k), dtype=np.int64)
    for start in tqdm(range(0, len(ranked), settings.BATCH_SIZE), desc=description, unit="batch"):
        block = (queries[start:start + settings.BATCH_SIZE] @ index).toarray()
        for offset, scores in enumerate(block):
            ranked[start + offset] = top_k(scores, k)
    return ranked


def verify_bm25():
    from rank_bm25 import BM25Okapi

    docs = ["common AB-123 12.5", "common cable cable", "common cable", "", "other"]
    queries = ["common common AB-123", "cable 12.5", "unknown"]
    assert tokenize("AB-123 and 12.5") == ["ab-123", "and", "12.5"]
    vectorizer, _, index = build_bm25(docs)
    optimized = (vectorizer.transform(queries) @ index).toarray()
    reference = BM25Okapi([tokenize(doc) for doc in docs], k1=settings.K1, b=settings.B, epsilon=settings.EPSILON)
    expected = np.vstack([reference.get_scores(tokenize(query)) for query in queries])
    np.testing.assert_allclose(optimized, expected, rtol=1e-12, atol=1e-12)
    assert top_k(np.array([0, 2, 2, 0]), 3).tolist() == [1, 2, 0]


def diagnostics(data, train_rows, val_rows, queries, doc_counts, ranked):
    gold = data["labels"][val_rows]
    hits = (ranked[:, :settings.TOP_K] == gold[:, None]).any(axis=1)
    token_lengths = np.array([len(tokenize(query_text(data["train"][i]))) for i in val_rows])
    overlap = queries.astype(bool).multiply(doc_counts[gold].astype(bool)).getnnz(axis=1)
    category_counts = Counter(data["categories"][i] for i in train_rows)
    groups = {
        "review_tokens": np.digitize(token_lengths, [100, 250, 500]),
        "metadata_fields_present": data["metadata_fields"][gold],
        "shared_unique_terms": np.digitize(overlap, [1, 5, 20]),
        "category_frequency_in_train": np.digitize(
            [category_counts[data["categories"][i]] for i in val_rows], [1, 10, 100]
        ),
        "product_seen_in_train": np.isin(gold, data["labels"][train_rows]),
    }
    names = {
        "review_tokens": ("0–99", "100–249", "250–499", "500+"),
        "shared_unique_terms": ("0", "1–4", "5–19", "20+"),
        "category_frequency_in_train": ("0", "1–9", "10–99", "100+"),
        "product_seen_in_train": ("unseen", "seen"),
    }
    return {
        name: {names[name][int(value)] if name in names else str(value): {
            "queries": int((values == value).sum()),
            "Recall@10": float(hits[values == value].mean()),
        } for value in np.unique(values)}
        for name, values in groups.items()
    }


def benchmark(records, rows, vectorizer, index, k, name):
    rng = np.random.default_rng(settings.SEED)
    sample = np.sort(rng.choice(rows, min(settings.BENCHMARK_QUERIES, len(rows)), replace=False))
    started = time.perf_counter()
    queries = vectorizer.transform(query_text(records[i]) for i in sample)
    rank_queries(queries, index, k, f"Benchmark {name}")
    elapsed = time.perf_counter() - started
    return {"queries": len(sample), "seconds": elapsed, "seconds_per_query": elapsed / len(sample),
            "estimated_total_seconds": elapsed * len(rows) / len(sample)}


def run_v0(data_dir, output_dir, mode, submission_name=None, *,
           verify_course_sizes=True):
    submission_name = settings.SUBMISSION_NAME if submission_name is None else submission_name
    if mode not in {"smoke", "validation", "full"}:
        raise ValueError("Choose smoke, validation, or full")
    data = load_data(data_dir)
    stats = data["stats"]
    if mode == "full" and verify_course_sizes:
        check_course_counts(stats)
    if len(data["item_ids"]) < settings.TOP_K:
        raise ValueError("Catalog needs at least ten items")
    train_rows, val_rows, split_id = validation_split(
        data["labels"], data["item_ids"], data["train_ids"]
    )
    print(json.dumps(stats, indent=2))
    print(f"Split: {len(train_rows):,} training and {len(val_rows):,} validation queries")
    start = time.perf_counter()
    vectorizer, doc_counts, index = build_bm25(data["documents"])
    index_seconds = time.perf_counter() - start
    estimates = {
        "validation": benchmark(data["train"], val_rows, vectorizer, index,
                                max(settings.CUTOFFS), "validation"),
        "test": benchmark(data["test"], np.arange(stats["test_queries"]), vectorizer,
                          index, settings.TOP_K, "test"),
    }
    print("Benchmark extrapolation (seconds):",
          {name: round(info["estimated_total_seconds"], 2) for name, info in estimates.items()})
    folder = output_dir / "V0"
    report = {
        "experiment_id": "V0", "method": "Standard BM25",
        "configuration": {
            "query": "five reviews concatenated in original order",
            "product": ", ".join(settings.FIELDS),
            "tokenizer": "Unicode NFKC and casefold, remove markup, keep alphanumeric identifiers",
            "k1": settings.K1, "b": settings.B, "epsilon": settings.EPSILON,
            "idf": "BM25Okapi log odds, negative IDFs replaced by epsilon times mean raw IDF",
            "query_terms": "count each occurrence", "tie_break": "catalog order",
            "validation_product_fraction": settings.VALIDATION_FRACTION,
        },
        "seed": settings.SEED, "split_id": split_id, "training_queries": len(train_rows),
        "validation_queries": len(val_rows), "metrics": None,
        "training_seconds": None, "index_seconds": index_seconds,
        "benchmark": estimates, "validation_inference_seconds": None,
        "average_validation_seconds_per_query": None,
        "test_inference_seconds": None, "submission": None,
        "kaggle_public_recall_at_10": None,
        "artifacts": {"dataset_statistics": str(folder / "dataset_statistics.json")},
    }
    write_json(folder / "dataset_statistics.json", stats)
    if mode == "smoke":
        write_json(folder / "smoke.json", report)
        return report

    start = time.perf_counter()
    validation = vectorizer.transform(query_text(data["train"][i]) for i in val_rows)
    ranked = rank_queries(validation, index, max(settings.CUTOFFS), "Validation")
    elapsed = time.perf_counter() - start
    report["metrics"] = evaluate(ranked, data["labels"][val_rows], len(data["item_ids"]))
    report["validation_inference_seconds"] = elapsed
    report["average_validation_seconds_per_query"] = elapsed / len(val_rows)
    report["diagnostics"] = diagnostics(data, train_rows, val_rows, validation, doc_counts, ranked)

    # Save completed validation before the potentially long test pass.
    registry = output_dir / "experiment_registry.json"
    report["artifacts"]["registry"] = str(registry)
    register_experiment(registry, report)
    if mode == "full":
        start = time.perf_counter()
        test = vectorizer.transform(query_text(record) for record in data["test"])
        ranked = rank_queries(test, index, settings.TOP_K, "Test retrieval")
        report["test_inference_seconds"] = time.perf_counter() - start
        path = folder / submission_name
        write_submission(path, data["test_ids"], ranked, data["item_ids"])
        report["submission"] = str(path)
        register_experiment(registry, report)
    return report
