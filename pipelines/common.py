"""Dataset loading, validation, ranking, and artifact helpers."""

from collections import Counter
from types import SimpleNamespace
import csv
import hashlib
import json
import re

import numpy as np


settings = SimpleNamespace()


def configure(values):
    """Apply the current notebook settings before dispatching an experiment."""
    vars(settings).clear()
    vars(settings).update(values)


def read_records(path, id_key):
    try:
        with path.open(encoding="utf-8") as stream:
            records = json.load(stream)
    except (json.JSONDecodeError, UnicodeError):
        raise ValueError(f"{path.name}: invalid UTF-8 JSON") from None
    if not isinstance(records, list) or not records:
        raise ValueError(f"{path.name}: expected a nonempty list")
    ids = []
    for row, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"{path.name}: expected an object at row {row}")
        value = record.get(id_key)
        if type(value) is not str or not value.strip():
            raise ValueError(f"{path.name}: invalid {id_key} at row {row}")
        ids.append(value)
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate {id_key}")
    return records, ids


def field_types(records):
    fields = {}
    for record in records:
        for field, value in record.items():
            fields.setdefault(field, Counter())[type(value).__name__] += 1
    return {field: dict(types) for field, types in sorted(fields.items())}


def metadata_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list) and all(x is None or isinstance(x, str) for x in value):
        return " ".join(x.strip() for x in value if x and x.strip())
    raise ValueError("Catalog metadata must be text, null, or a list of text values")


def check_queries(records, filename):
    counts = Counter()
    review_types = Counter()
    for row, record in enumerate(records, 1):
        reviews = record.get("reviews")
        if not isinstance(reviews, list):
            raise ValueError(f"{filename}: invalid reviews list at row {row}")
        counts[len(reviews)] += 1
        if len(reviews) != 5:
            raise ValueError(f"{filename}: expected five reviews at row {row}")
        for review in reviews:
            if not isinstance(review, dict) or not isinstance(review.get("text"), str):
                raise ValueError(f"{filename}: invalid review text at row {row}")
            review_types.update((key, type(value).__name__) for key, value in review.items())
    return {
        "reviews_per_query": dict(counts),
        "review_field_types": {f"{key} ({kind})": count
                               for (key, kind), count in sorted(review_types.items())},
    }


def load_data(directory, *, include_product_fields=False):
    catalog, item_ids = read_records(directory / "catalog.json", "item_id")
    train, train_ids = read_records(directory / "train_gold.json", "query_id")
    test, test_ids = read_records(directory / "test_queries.json", "query_id")
    if set(train_ids).intersection(test_ids):
        raise ValueError("Training and test query IDs overlap")
    try:
        taxonomy = [line.strip() for line in (directory / "category_taxonomy.txt")
                    .read_text(encoding="utf-8").splitlines() if line.strip()]
    except UnicodeError:
        raise ValueError("category_taxonomy.txt: invalid UTF-8 text") from None
    taxonomy_set = set(taxonomy)
    if len(taxonomy) != len(taxonomy_set):
        raise ValueError("Taxonomy contains duplicate paths")
    item_index = {item_id: i for i, item_id in enumerate(item_ids)}
    labels, categories = [], []
    for row, record in enumerate(train, 1):
        item_id, category = record.get("item_id"), record.get("category_path")
        if not isinstance(item_id, str) or item_id not in item_index:
            raise ValueError(f"train_gold.json: invalid catalog label at row {row}")
        if not isinstance(category, str) or category not in taxonomy_set:
            raise ValueError(f"train_gold.json: category outside the taxonomy at row {row}")
        labels.append(item_index[item_id])
        categories.append(category)

    lengths = np.zeros(len(catalog), dtype=np.int8)
    missing = Counter({field: 0 for field in settings.FIELDS})
    documents = []
    product_fields = [] if include_product_fields else None
    for i, record in enumerate(catalog):
        parts = [metadata_text(record.get(field)) for field in settings.FIELDS]
        lengths[i] = sum(bool(part) for part in parts)
        missing.update(field for field, part in zip(settings.FIELDS, parts) if not part)
        documents.append(" ".join(part for part in parts if part))
        if product_fields is not None:
            product_fields.append(parts)
    frequency = Counter(labels)
    stats = {
        "catalog_items": len(catalog), "train_queries": len(train), "test_queries": len(test),
        "taxonomy_paths": len(taxonomy), "unique_ids_verified": True,
        "catalog_fields": field_types(catalog), "train_fields": field_types(train),
        "test_fields": field_types(test),
        "train_review_structure": check_queries(train, "train_gold.json"),
        "test_review_structure": check_queries(test, "test_queries.json"),
        "missing_or_empty_metadata": dict(missing),
        "training_labels_in_catalog": len(labels),
        "unique_labeled_products": len(frequency),
        "products_by_training_query_count": dict(sorted(Counter(frequency.values()).items())),
    }
    data = {
        "item_ids": item_ids, "train_ids": train_ids, "test_ids": test_ids,
        "train": train, "test": test, "labels": np.asarray(labels),
        "categories": categories, "documents": documents, "metadata_fields": lengths,
        "stats": stats,
    }
    if product_fields is not None:
        data["product_fields"] = product_fields
    return data


def query_text(record):
    return " ".join(review["text"] for review in record["reviews"])


def validation_split(labels, item_ids, query_ids, fraction=None):
    fraction = settings.VALIDATION_FRACTION if fraction is None else fraction
    products = sorted({item_ids[i] for i in labels})
    if len(products) < 2:
        raise ValueError("Validation requires at least two labeled products")
    n = max(1, min(len(products) - 1, round(len(products) * fraction)))
    held_out = set(np.random.default_rng(settings.SEED).permutation(products)[:n])
    is_validation = np.asarray([item_ids[i] in held_out for i in labels])
    train_rows = np.flatnonzero(~is_validation)
    val_rows = np.flatnonzero(is_validation)
    digest = hashlib.sha256(json.dumps(sorted(query_ids[i] for i in val_rows),
                                      ensure_ascii=False).encode()).hexdigest()
    return train_rows, val_rows, f"product-grouped-{settings.SEED}-{digest}"


def check_rankings(ranked, row_count, k, catalog_size):
    if ranked.shape != (row_count, k) or not np.issubdtype(ranked.dtype, np.integer):
        raise ValueError("Unexpected ranking shape or index type")
    if np.any(ranked < 0) or np.any(ranked >= catalog_size):
        raise ValueError("Rankings contain an unknown catalog item")
    if np.any(np.diff(np.sort(ranked, axis=1), axis=1) == 0):
        raise ValueError("Rankings contain duplicate products")


def evaluate(ranked, labels, catalog_size, cutoffs=None):
    cutoffs = settings.CUTOFFS if cutoffs is None else cutoffs
    check_rankings(ranked, len(labels), min(max(cutoffs), catalog_size), catalog_size)
    if not len(labels):
        raise ValueError("Evaluation requires labeled queries")
    hits = ranked == labels[:, None]
    metrics = {f"Recall@{k}": float(hits[:, :k].any(axis=1).mean()) for k in cutoffs}
    reciprocal = 1 / np.arange(1, hits[:, :settings.TOP_K].shape[1] + 1)
    metrics["MRR@10"] = float((hits[:, :settings.TOP_K] @ reciprocal).mean())
    return metrics


def top_k(scores, k):
    k = min(k, len(scores))
    candidates = np.argpartition(scores, len(scores) - k)[-k:]
    cutoff = scores[candidates].min()
    higher = candidates[scores[candidates] > cutoff]
    ties = np.flatnonzero(scores == cutoff)[:k - len(higher)]
    selected = np.concatenate((higher, ties))
    return selected[np.lexsort((selected, -scores[selected]))]


def write_submission(path, query_ids, ranked, item_ids):
    if not re.fullmatch(r"[0-9]+_final\.csv", path.name):
        raise ValueError("The submission filename must be studentID_final.csv")
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate test query IDs")
    check_rankings(ranked, len(query_ids), settings.TOP_K, len(item_ids))
    header = ["query_id"] + [f"item_id_{i}" for i in range(1, settings.TOP_K + 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows([query_id, *(item_ids[i] for i in row)]
                         for query_id, row in zip(query_ids, ranked))
    with temporary.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != header:
            raise ValueError("Submission header mismatch")
        for query_id, prediction in zip(query_ids, ranked):
            expected = [query_id, *(item_ids[i] for i in prediction)]
            if next(reader, None) != expected:
                raise ValueError("Submission row mismatch")
        if next(reader, None) is not None:
            raise ValueError("Unexpected extra submission rows")
    temporary.replace(path)


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def register_experiment(path, experiment):
    registry = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key = experiment["experiment_id"]
    previous = registry.get(key, {})
    experiment["kaggle_public_recall_at_10"] = previous.get("kaggle_public_recall_at_10")
    if experiment["submission"] is None and previous.get("split_id") == experiment["split_id"]:
        experiment["submission"] = previous.get("submission")
        experiment["test_inference_seconds"] = previous.get("test_inference_seconds")
    registry[key] = experiment
    write_json(path, registry)


def check_course_counts(stats):
    expected = {"catalog_items": 50000, "train_queries": 20000,
                "test_queries": 19858, "taxonomy_paths": 500}
    observed = {key: stats[key] for key in expected}
    if observed != expected:
        raise ValueError(f"Full submission expects course dataset sizes: {expected}; got {observed}")
