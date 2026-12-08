"""Compare V6.3/V8.0/V9.0 using existing caches only."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

from .automation import auto_digest
from .common import configure, write_json
from .diagnostics import MissingArtifact, load_model_artifacts, read_json, required, resolve
from .ensemble_v9 import (DEPTHS, FORMULAS as TWO_FORMULAS, SEED, array, check_checkpoint, inputs, measure,
                          minmax, normalized, rank_gold, rank_weights)
from .v62 import fingerprint


MODELS = ("V6.3", "V8.0", "V9.0")
FORMULAS = {
    "raw": "sum_i w_i * s_i",
    "minmax": "sum_i w_i * (s_i-min(s_i))/(max(s_i)-min(s_i))",
    "zscore": "sum_i w_i * (s_i-mean(s_i))/std(s_i, ddof=0)",
    "rrf": "sum_i w_i/(20+rank(s_i))",
    "dense": TWO_FORMULAS["dense"],
    "definitions": "Within each query and depth; constants normalize to zero. Rank ties keep V5.1 order.",
}


def weight_grid():
    for j, name in enumerate(MODELS):
        yield name, tuple(float(i == j) for i in range(3))
    for i, j in combinations(range(3), 2):
        for k in range(1, 20):
            yield f"{MODELS[i]} + {MODELS[j]}", tuple(k / 20 if s == i else (20-k) / 20 if s == j else 0.
                                                     for s in range(3))
    for i in range(1, 9):
        for j in range(1, 10-i):
            yield "Three models", (i / 10, j / 10, (10-i-j) / 10)


def grid(candidates, scores, labels, query_ids):
    order = np.random.default_rng(SEED).permutation(len(labels))
    selection, held = np.split(order, [len(order) // 2])
    subsets = {"full": slice(None), "selection": selection, "held_out": held}
    output = {}
    for depth in DEPTHS:
        ids = candidates[:, :depth]
        raw = [s[:, :depth] for s in scores]
        methods = {"raw": raw, "minmax": [minmax(s) for s in raw],
                   "zscore": [normalized(s) for s in raw], "rrf": [1 / (20 + rank_weights(s)) for s in raw]}
        available = (ids == labels[:, None]).any(axis=1)
        coverage = {name: float(available[ix].mean()) for name, ix in subsets.items()}
        families = {}
        for family, weights in weight_grid():
            rows = families.setdefault(family, [])
            transforms = methods if sum(w > 0 for w in weights) > 1 else {"raw": raw}
            for method, matrices in transforms.items():
                combined = sum(w * s for w, s in zip(weights, matrices) if w)
                for dense in (False, True):
                    ranks = rank_gold(ids, combined, labels, dense)
                    rows.append({"method": method, "weights": dict(zip(MODELS, weights)), "dense_fusion": dense,
                                 **{name: measure(ranks[ix], coverage[name]) for name, ix in subsets.items()}})
        output[str(depth)] = {}
        for family, rows in families.items():
            def metric(row, subset):
                return row[subset]["Recall@10"], row[subset]["MRR@10"]
            output[str(depth)][family] = {
                "exploratory_best": max(rows, key=lambda row: metric(row, "full")),
                "selected": max(rows, key=lambda row: metric(row, "selection")),
                "grid_size": len(rows), "grid": rows,
            }
        triple = output[str(depth)]["Three models"]["selected"]["held_out"]
        print(f"Depth {depth}: three-model held-out R@10={triple['Recall@10']:.5f}", flush=True)
    return output, {"seed": SEED, "selection_queries": len(selection), "held_out_queries": len(held),
                    "selection_order_hash": fingerprint([query_ids[i] for i in selection]),
                    "held_out_order_hash": fingerprint([query_ids[i] for i in held]),
                    "selection_rule": "R@10, then MRR@10, then fixed grid order"}


def test_cache_cost(data, artifacts, parents, reports, checkpoints, catalog_ids, rows=19858):
    """Count reusable score positions by shard and ordered prefix without invoking a model."""
    cache = resolve(artifacts, reports[0]["artifacts"]["retrieval_cache"])
    notes = []
    matches = []
    suffix = None
    query_ids = None
    try:
        path = required(data / "test_queries.json")
        suffix = auto_digest(path)[:16]
        from .common import read_records
        records, query_ids = read_records(path, "query_id")
        del records
        if len(query_ids) != rows:
            raise MissingArtifact("Unexpected test query count")
        for path in cache.glob(f"test-{suffix}-*.npy"):
            width = path.stem.rsplit("-", 1)[-1]
            if not width.isdigit():
                continue
            matrix = array(path)
            if (matrix.shape != (rows, int(width)) or matrix.dtype.kind not in "iu"
                    or np.any(matrix < 0) or np.any(matrix >= len(catalog_ids))
                    or np.any(np.diff(np.sort(matrix, axis=1), axis=1) == 0)):
                raise MissingArtifact(f"{path}: invalid cached test candidates")
            matches.append(matrix)
        matches.sort(key=lambda a: a.shape[1], reverse=True)
        if not matches or any(not np.array_equal(matches[0][:, :a.shape[1]], a) for a in matches[1:]):
            raise MissingArtifact("Shared V5.1 test caches are absent or disagree by prefix")
    except (MissingArtifact, OSError, ValueError) as error:
        notes.append(f"Test cache reuse could not be verified ({error}).")
        matches = []
    reusable = {name: np.zeros(rows, dtype=np.int32) for name in MODELS}
    rates = {}
    for name, parent, report, checkpoint in zip(MODELS, parents, reports, checkpoints):
        timing = report.get("full_validation_throughput", {})
        rates[name] = timing.get("complete_pairs_per_second") or timing.get("pairs_per_second")
        if not matches:
            continue
        for depth in (50, 100, 150, 200, 500):
            if depth > matches[0].shape[1]:
                continue
            base = parent / f"final-depth-{depth}"
            bundle = base / f"test-{suffix}"
            try:
                final = read_json((bundle if name == "V9.0" else base) / "final.json")
                if (final.get("status") not in {"complete", "budget_paused"} or final.get("depth") != depth
                        or resolve(artifacts, final["checkpoint"]).resolve() != checkpoint.resolve()):
                    raise MissingArtifact("FINAL state does not bind to the selected checkpoint and depth")
                if name == "V9.0":
                    manifest = read_json(bundle / "manifest.json")
                    ids = array(bundle / "candidates.npy")
                    if (not np.array_equal(ids, matches[0][:, :depth])
                            or manifest.get("candidate_sha256") != hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
                            or manifest.get("query_order_sha256") != fingerprint(query_ids)
                            or manifest.get("catalog_order_sha256") != fingerprint(catalog_ids)
                            or read_json(bundle / "query_ids.json") != query_ids
                            or read_json(bundle / "catalog_item_ids.json") != catalog_ids
                            or manifest.get("fingerprint") != report["fingerprint"]
                            or manifest.get("epoch") != report["best_epoch"]):
                        raise MissingArtifact("V9.0 FINAL bundle provenance differs")
                    shard_dir = bundle / "relevance"
                else:
                    shard_dir = bundle  # Legacy cache binds order through the shared shortlist and test hash.
                found = 0
                for start in range(0, rows, 32):
                    path = shard_dir / f"{start:06d}.npy"
                    if not path.is_file():
                        continue
                    try:
                        a = array(path)
                    except MissingArtifact:
                        continue
                    n = min(32, rows-start)
                    if a.shape == (n, depth) and a.dtype == np.float32 and np.isfinite(a).all():
                        reusable[name][start:start+n] = np.maximum(reusable[name][start:start+n], depth)
                        found += n
                notes.append(f"{name} depth {depth}: {found:,}/{rows:,} rows with reusable score shards.")
            except (MissingArtifact, KeyError, OSError, ValueError) as error:
                if base.exists():
                    notes.append(f"{name} depth {depth}: {error}.")
    costs = {}
    for depth in DEPTHS:
        by_model = {}
        for name in MODELS:
            saved = int(np.minimum(reusable[name], depth).sum())
            new = rows * depth - saved
            rate = rates[name]
            by_model[name] = {"reused_pairs": saved, "new_pairs": new, "pairs_per_second": rate,
                              "hours": 0. if not new else new / rate / 3600 if rate else None}
        costs[str(depth)] = {"models": by_model, "families": {
            " + ".join(parts): sum(by_model[m]["hours"] for m in parts)
                               if all(by_model[m]["hours"] is not None for m in parts) else None
            for n in (1, 2, 3) for parts in combinations(MODELS, n)}}
    return {"depths": costs, "notes": notes, "scope": "Additional pair scoring only, at saved validation throughput. "
            "Excludes preprocessing and I/O. Legacy prefixes rely on matching V5.1 order and test hash; "
            "no FINAL scoring was started."}


def markdown(report):
    lines = ["# Cached three-model validation", "",
             "Exploratory maxima use all 4,000 queries. Held-out values use settings selected only on the other half.",
             "Pairwise weights step by 0.05 and three-way weights step by 0.10. Only positive weights count "
             "toward the family size.", "",
             "Raw, min-max, and z-score use weighted sums; RRF uses the weighted sum of reciprocal ranks "
             "with offset 20. Normalize within each query and candidate prefix. Constant rows map to zero.",
             FORMULAS["dense"], ""]
    for depth, families in report["results"].items():
        lines += [f"## Depth {depth}", "",
                  "| Family | Exploratory R@10 | Exploratory MRR@10 | Held-out R@10 | Held-out MRR@10 | Selected method | Selected weights (6.3/8.0/9.0) | Dense |",
                  "|---|---:|---:|---:|---:|---|---|---|"]
        for name, row in sorted(families.items(), key=lambda x: x[1]["selected"]["held_out"]["Recall@10"], reverse=True):
            full = row["exploratory_best"]["full"]
            picked = row["selected"]
            h = picked["held_out"]
            weights = "/".join(f"{picked['weights'][m]:.2f}" for m in MODELS)
            lines.append(f"| {name} | {full['Recall@10']:.5f} | {full['MRR@10']:.5f} | {h['Recall@10']:.5f} | "
                         f"{h['MRR@10']:.5f} | {picked['method']} | {weights} | {picked['dense_fusion']} |")
        triple = families["Three models"]
        for key, subset, label in (("exploratory_best", "full", "Exploratory"),
                                   ("selected", "held_out", "Held-out")):
            pair_name, best_pair = max(
                ((name, row[key][subset]) for name, row in families.items() if " + " in name),
                key=lambda item: (item[1]["Recall@10"], item[1]["MRR@10"]))
            current = triple[key][subset]
            lines.append(f"- {label} three-model delta vs. strongest displayed pair ({pair_name}): "
                         f"R@10 {current['Recall@10'] - best_pair['Recall@10']:+.5f}, "
                         f"MRR@10 {current['MRR@10'] - best_pair['MRR@10']:+.5f}.")
        lines.append("")
    lines += ["## Additional FINAL scoring time", "", report["costs"]["scope"], "",
              "| Depth | Model | Reused pairs | New pairs | GPU hours |", "|---:|---|---:|---:|---:|"]
    for depth, result in report["costs"]["depths"].items():
        for name, row in result["models"].items():
            hours = f"{row['hours']:.2f}" if row["hours"] is not None else "unavailable"
            lines.append(f"| {depth} | {name} | {row['reused_pairs']:,} | {row['new_pairs']:,} | {hours} |")
        total = result["families"][" + ".join(MODELS)]
        lines.append(f"| {depth} | Three models total | — | — | {f'{total:.2f}' if total is not None else 'unavailable'} |")
    lines += [""] + [f"- {note}" for note in report["costs"]["notes"]]
    lines += ["", "## Alignment", "",
              "V9.0 binds query and candidate IDs through its manifest. Legacy V6.3/V8.0 shards carry no per-row IDs. "
              "The audit checks reconstructed split and input hashes, shared ordered candidates, checkpoint identities, "
              "and reproduction of published single-model metrics before combining scores."]
    return "\n".join(lines) + "\n"


def run(artifacts, data):
    configure({"SEED": SEED, "TOP_K": 10})
    ids, bert, v9, labels, query_ids, split, parents, refs, checkpoints = inputs(artifacts, data)
    p8 = artifacts / "V8.0" / "ee9ea5647157b721"
    r8 = read_json(p8 / "report.json")
    c8 = check_checkpoint(p8, r8)
    sources = {"V6.3": (parents[0], refs[0]), "V8.0": (p8, r8)}
    catalog_ids = read_json(parents[1] / "validation_pairs" / "catalog_item_ids.json")
    old = load_model_artifacts("V8.0", sources, artifacts, labels, len(catalog_ids), split,
                               {"catalog": auto_digest(data / "catalog.json"),
                                "labels": auto_digest(data / "train_gold.json")})
    if not np.array_equal(old["ranks"][:, :200], ids):
        raise MissingArtifact("V8.0 candidate IDs or order differ from the aligned V6.3/V9.0 cache")
    print("Aligned all validation scores. Running the CPU weight grid.", flush=True)
    results, partition = grid(ids, (bert, old["scores"], v9), labels, query_ids)
    cost = test_cache_cost(data, artifacts, (parents[0], p8, parents[1]), (refs[0], r8, refs[1]),
                           (checkpoints[0], c8, checkpoints[1]), catalog_ids)
    report = {"status": "complete", "split_id": split, "partition": partition, "results": results,
              "costs": cost, "formulas": FORMULAS,
              "run_fingerprints": dict(zip(MODELS, [refs[0]["fingerprint"], r8["fingerprint"], refs[1]["fingerprint"]]))}
    folder = artifacts / "diagnostics" / "v63-v80-v90-ensemble"
    write_json(folder / "report.json", report)
    (folder / "report.md").write_text(markdown(report), encoding="utf-8")
    print(f"Reports saved under {folder}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    try:
        run(args.artifacts, args.data_dir)
    except (MissingArtifact, KeyError, ValueError, OSError) as error:
        parser.exit(1, f"Blocked: {error}\n")
