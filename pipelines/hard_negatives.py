"""Model-independent cached candidate pools and deterministic source quotas."""

from collections import Counter
from itertools import combinations

import numpy as np

from .automation import auto_cache_array, auto_guard
from .bm25 import build_bm25, rank_queries
from .common import query_text


SOURCES = ("cross", "dense", "bm25", "random")


def bm25_pool(folder, records, documents, depth, deadline, *, built_index=None):
    folder.mkdir(parents=True, exist_ok=True)
    index = built_index
    blocks = []
    for start in range(0, len(records), 256):
        auto_guard(deadline)
        rows = records[start:start + 256]

        def build():
            nonlocal index
            if index is None:
                vectorizer, _, weights = build_bm25(documents)
                index = vectorizer, weights
            vectorizer, weights = index
            queries = vectorizer.transform(query_text(row) for row in rows)
            return rank_queries(queries, weights, depth, "V8 BM25 training negatives").astype(np.int32)

        blocks.append(auto_cache_array(folder / f"{start:06d}.npy", build,
                                       lambda a: (a.shape == (len(rows), depth) and a.dtype == np.int32
                                                  and a.min() >= 0 and a.max() < len(documents)
                                                  and not np.any(np.diff(np.sort(a, axis=1), axis=1) == 0))))
    return np.vstack(blocks)


def sample_groups(dense, scores, lexical, labels, counts, size, seed, epoch):
    """Use highest ranks initially, allowing a one-rank offset after epoch one."""
    if len(counts) != len(SOURCES) or sum(counts) >= size:
        raise ValueError("Invalid negative quotas for the catalog")
    order = np.argsort(-scores, axis=1, kind="stable")
    cross = np.take_along_axis(dense, order, axis=1)
    rng = np.random.default_rng(seed + 100 + epoch)
    groups = np.empty((len(labels), 1 + sum(counts)), dtype=np.int64)
    groups[:, 0] = labels
    fallback = Counter()
    selected = Counter()
    overlaps = Counter()
    ranks = Counter()
    queries_with_fallback = 0
    for i, gold in enumerate(labels):
        pools = (cross[i], dense[i], lexical[i])
        heads = [set([int(x) for x in pool if x != gold][:counts[j]]) for j, pool in enumerate(pools)]
        for a, b in combinations(range(3), 2):
            overlaps[f"{SOURCES[a]}_{SOURCES[b]}"] += len(heads[a] & heads[b])
        used = {int(gold)}
        col = 1
        query_fallback = False
        for j, (source, quota) in enumerate(zip(SOURCES, counts)):
            pool = pools[j] if j < len(pools) else ()
            eligible = [(int(x), rank) for rank, x in enumerate(pool, 1) if x not in used]
            if epoch and quota and len(eligible) > quota and rng.integers(2):
                eligible = eligible[1:]
            for item, rank in eligible[:quota]:
                groups[i, col] = item
                used.add(item)
                selected[source] += 1
                ranks[source] += rank
                col += 1
            for _ in range(quota - min(quota, len(eligible))):
                item = int(rng.integers(size))
                while item in used:
                    item = int(rng.integers(size))
                groups[i, col] = item
                used.add(item)
                selected["random"] += 1
                if source != "random":
                    fallback[source] += 1
                    query_fallback = True
                col += 1
        queries_with_fallback += query_fallback
    return groups, {
        "queries": len(labels), "requested_per_query": dict(zip(SOURCES, counts)),
        "selected": dict(selected), "fallback_to_random": dict(fallback),
        "queries_with_fallback": queries_with_fallback,
        "fallback_query_fraction": queries_with_fallback / len(labels),
        "top_quota_overlap_total": dict(overlaps),
        "mean_selected_rank": {source: ranks[source] / selected[source]
                               for source in SOURCES[:3] if selected[source]},
    }
