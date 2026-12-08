"""CPU-only cached validation comparison for V6.3 and V9.0."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from .automation import auto_digest
from .common import configure, read_records, validation_split, write_json
from .diagnostics import (MissingArtifact, gold_ranks, load_model_artifacts,
                          metrics, normalized, rank_weights, read_json, required, resolve)
from .v62 import fingerprint


DEPTHS = (50, 100, 150, 200)
PREVIOUS = {100: .64050, 200: .67000}
SEED = 42
FORMULAS = {
    "raw": "w*s63 + (1-w)*s9",
    "minmax": "w*minmax(s63) + (1-w)*minmax(s9); minmax(s)=(s-min(s))/(max(s)-min(s))",
    "zscore": "w*z(s63) + (1-w)*z(s9); z(s)=(s-mean(s))/std(s, ddof=0)",
    "rrf": "w/(20+rank(s63)) + (1-w)/(20+rank(s9))",
    "dense": "With dense fusion: 0.75/(20+rank(ensemble_score)) + 0.25/(20+saved_V5.1_rank)",
    "definitions": "Ranks start at 1; stable ties follow the original V5.1 order. Normalize within each query and sliced depth. Constant rows map to zero. w is the V6.3 weight. Dense cosine shards are validated; the existing dense fusion uses their saved ranking once.",
}


def array(path):
    try:
        return np.load(required(path), allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        raise MissingArtifact(f"{path}: missing or unreadable array") from error


def blocks(folder, rows, width):
    pieces = []
    for start in range(0, rows, 32):
        path = folder / f"{start:06d}.npy"
        a = array(path)
        if a.shape != (min(32, rows - start), width) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise MissingArtifact(f"{path}: wrong shape, dtype, or non-finite scores")
        pieces.append(a)
    return np.vstack(pieces)


def check_checkpoint(parent, report):
    path = required(parent / "cross" / "best.pt")
    try:
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    except (OSError, ValueError, RuntimeError, EOFError) as error:
        raise MissingArtifact(f"{path}: could not verify CPU checkpoint metadata") from error
    if saved.get("fingerprint") != report["fingerprint"] or saved.get("epoch") != report["best_epoch"]:
        raise MissingArtifact(f"{path}: checkpoint does not match published run and epoch")
    return path


def verify_metrics(candidates, scores, labels, report):
    saved = {(r["depth"], r["method"]): r for r in report["full_validation"]}
    for depth in (100, 200):
        ids = candidates[:, :depth]
        coverage = np.mean(gold_ranks(ids, labels) > 0)
        for dense in (False, True):
            actual = measure(rank_gold(ids, scores[:, :depth], labels, dense), coverage)
            previous = saved.get((depth, "fusion" if dense else "cross"), {})
            for metric in ("Recall@10", "MRR@10", "candidate_recall"):
                if not math.isclose(actual[metric], previous.get(metric, -1), abs_tol=1e-8, rel_tol=0):
                    raise MissingArtifact(f"V9.0 saved scores do not reproduce published {depth}/{dense} {metric}")


def inputs(artifacts, data):
    p63 = artifacts / "V6.3" / "69c6632b070bd37c"
    p9 = artifacts / "V9.0" / "592b806df6f1f99d"
    reports = [read_json(p / "report.json") for p in (p63, p9)]
    r63, r9 = reports
    for parent, report in zip((p63, p9), reports):
        if report.get("status") != "complete" or not report.get("full_validation"):
            raise MissingArtifact(f"{parent}: completed full validation required")
    c63, c9 = [check_checkpoint(p, r) for p, r in zip((p63, p9), reports)]
    teacher = r9["configuration"]
    if teacher.get("teacher_run") != r63["fingerprint"] or teacher.get("teacher") != auto_digest(c63):
        raise MissingArtifact("V9.0 source checkpoint differs from the supplied V6.3 run")
    # The original datasets carry labels and row order. Only ID fields are used here.
    corpus, catalog_ids = read_records(required(data / "catalog.json"), "item_id")
    del corpus
    records, query_ids = read_records(required(data / "train_gold.json"), "query_id")
    lookup = {item: i for i, item in enumerate(catalog_ids)}
    labels = np.asarray([lookup[row["item_id"]] for row in records])
    del records
    _, fold, split = validation_split(labels, catalog_ids, query_ids, fraction=.2)
    if len(fold) != 4000 or any(r["split_id"] != split for r in reports):
        raise MissingArtifact("Expected the same reconstructed 4,000-query validation split")
    ordered = [query_ids[i] for i in fold]
    gold = labels[fold]
    bundle = p9 / "validation_pairs"
    manifest = read_json(bundle / "manifest.json")
    candidates = array(bundle / "candidates.npy")
    if (manifest.get("fingerprint") != r9["fingerprint"] or manifest.get("epoch") != r9["best_epoch"]
            or manifest.get("subset") != "full validation" or manifest.get("depth") != 200
            or read_json(bundle / "query_ids.json") != ordered
            or read_json(bundle / "catalog_item_ids.json") != catalog_ids
            or manifest.get("query_order_sha256") != fingerprint(ordered)
            or manifest.get("catalog_order_sha256") != fingerprint(catalog_ids)
            or manifest.get("candidate_sha256") != hashlib.sha256(candidates.astype("<i8").tobytes()).hexdigest()):
        raise MissingArtifact(f"{bundle}: incompatible manifest, IDs, or checkpoint identity")
    first = load_model_artifacts("V6.3", {"V6.3": (p63, r63)}, artifacts, gold, len(catalog_ids), split, {})
    if candidates.dtype.kind not in "iu" or not np.array_equal(candidates, first["ranks"][:, :200]):
        raise MissingArtifact("V9.0 candidate IDs or dense order differ from the V6.3 cache")
    second = blocks(bundle / "relevance", len(gold), 200)
    dense = blocks(bundle / "dense", len(gold), 200)
    if np.any(np.diff(dense, axis=1) > 2e-4) or np.any(np.abs(dense) > 1.001):
        raise MissingArtifact("V5.1 cosine shards do not match the saved dense order or cosine range")
    verify_metrics(candidates, second, gold, r9)
    return candidates, first["scores"], second, gold, ordered, split, (p63, p9), reports, (c63, c9)


def rank_gold(ids, scores, labels, dense):
    if dense:
        scores = .75 / (20 + rank_weights(scores)) + .25 / (20 + np.arange(1, scores.shape[1] + 1))
    order = np.argsort(-scores, axis=1, kind="stable")
    return gold_ranks(np.take_along_axis(ids, order, axis=1), labels)


def measure(ranks, coverage):
    result = metrics(ranks)
    return {**result, "candidate_recall": coverage,
            "conditional_Recall@10": result["Recall@10"] / coverage if coverage else None}


def minmax(scores):
    x = scores.astype(np.float64)
    x -= x.min(axis=1, keepdims=True)
    scale = x.max(axis=1, keepdims=True)
    return np.divide(x, scale, out=np.zeros_like(x), where=scale != 0)


def paired(a, b):
    a, b = (a > 0) & (a <= 10), (b > 0) & (b <= 10)
    return {"first_only": int((a & ~b).sum()), "second_only": int((~a & b).sum()),
            "both": int((a & b).sum()), "neither": int((~a & ~b).sum()),
            "oracle_Recall@10": float((a | b).mean())}


def evaluate_grid(candidates, first, second, labels, ordered, *, depths=DEPTHS, model_names=("V6.3", "V9.0"),
                  previous=PREVIOUS):
    first_name, second_name = model_names
    perm = np.random.default_rng(SEED).permutation(len(labels))
    tune, hold = np.split(perm, [len(perm) // 2])
    output = {}
    for depth in depths:
        ids = candidates[:, :depth]
        a, b = first[:, :depth], second[:, :depth]
        methods = {"raw": (a, b), "minmax": (minmax(a), minmax(b)),
                   "zscore": (normalized(a), normalized(b)),
                   "rrf": (1 / (20 + rank_weights(a)), 1 / (20 + rank_weights(b)))}
        in_pool = gold_ranks(ids, labels) > 0
        eligible = {name: float(in_pool[ix].mean()) for name, ix in
                    (("full", slice(None)), ("selection", tune), ("held_out", hold))}
        subsets = (("full", slice(None)), ("selection", tune), ("held_out", hold))
        baselines, rows = {}, []
        for dense in (False, True):
            single = [rank_gold(ids, x, labels, dense) for x in (a, b)]
            baselines[str(dense)] = {
                name: {first_name: measure(single[0][ix], eligible[name]),
                       second_name: measure(single[1][ix], eligible[name]),
                       (f"paired_{first_name}_then_{second_name}" if model_names != ("V6.3", "V9.0")
                        else "paired_V63_then_V9"): paired(single[0][ix], single[1][ix])}
                for name, ix in subsets}
            for method, (x, y) in methods.items():
                for step in range(21):
                    w = step / 20
                    ranking = rank_gold(ids, w * x + (1 - w) * y, labels, dense)
                    result = {"method": method, f"{first_name}_weight": w, f"{second_name}_weight": (20 - step) / 20,
                              "dense_fusion": dense}
                    for name, ix in subsets:
                        result[name] = measure(ranking[ix], eligible[name])
                        result[name][f"delta_{first_name}"] = result[name]["Recall@10"] - baselines[str(dense)][name][first_name]["Recall@10"]
                        result[name][f"delta_{second_name}"] = result[name]["Recall@10"] - baselines[str(dense)][name][second_name]["Recall@10"]
                    result["delta_previous_exploratory"] = (result["full"]["Recall@10"] - previous[depth]
                                                           if depth in previous else None)
                    result[(f"held_out_paired_vs_{first_name}" if model_names != ("V6.3", "V9.0") else "held_out_paired_vs_V63")] = paired(single[0][hold], ranking[hold])
                    result[(f"held_out_paired_vs_{second_name}" if model_names != ("V6.3", "V9.0") else "held_out_paired_vs_V9")] = paired(single[1][hold], ranking[hold])
                    rows.append(result)

        def order(r, subset):
            return r[subset]["Recall@10"], r[subset]["MRR@10"]

        ranked = sorted(rows, key=lambda r: order(r, "full"), reverse=True)
        selected = max(rows, key=lambda r: order(r, "selection"))
        mixed = max((r for r in rows if 0 < r[f"{first_name}_weight"] < 1), key=lambda r: order(r, "selection"))
        for row in ranked:
            for name, _ in subsets:
                for model in model_names:
                    row[name][f"delta_{model}_fused_baseline"] = (
                        row[name]["Recall@10"] - baselines["True"][name][model]["Recall@10"])
        output[str(depth)] = {"exploratory_grid": ranked, "selected_on_selection": selected,
                              "mixed_selected_on_selection": mixed, "standalone": baselines}
    return output, {"seed": SEED, "selection_queries": len(tune), "held_out_queries": len(hold),
                    "selection_order_hash": fingerprint([ordered[i] for i in tune]),
                    "held_out_order_hash": fingerprint([ordered[i] for i in hold]),
                    "tie_rule": "R@10, then MRR@10, then fixed grid order"}


def final_estimates(data, artifacts, parents, reports, checkpoints, rows=19858):
    """Estimate pair scoring only and count depth-100 V6.3 hits if provenance checks pass."""
    p63, _ = parents
    ref63, ref9 = reports
    rate63 = ref63.get("full_validation_throughput", {}).get("pairs_per_second") or 278.82
    timing9 = ref9.get("full_validation_throughput", {})
    rate9 = timing9.get("complete_pairs_per_second") or timing9.get("pairs_per_second")
    cache_verified = False
    note = "No verified V6.3 depth-100 cache; estimates assume zero reusable scores."
    try:
        trial = p63 / "final-depth-100"
        test_path = required(data / "test_queries.json")
        match = f"test-{auto_digest(test_path)[:16]}"
        final = read_json(trial / "final.json")
        if final.get("status") != "complete" or final.get("depth") != 100:
            raise MissingArtifact("V6.3 FINAL was not complete at depth 100")
        if resolve(artifacts, final["checkpoint"]).resolve() != checkpoints[0].resolve():
            raise MissingArtifact("V6.3 FINAL checkpoint path differs")
        cache = resolve(artifacts, ref63["artifacts"]["retrieval_cache"])
        prefixes = []
        for p in cache.glob(f"{match}-*.npy"):
            suffix = p.stem.rsplit("-", 1)[-1]
            if suffix.isdigit() and int(suffix) >= 100:
                values = array(p)
                if (values.shape != (rows, int(suffix)) or values.dtype.kind not in "iu"
                        or np.any(values[:, :100] < 0)
                        or np.any(np.diff(np.sort(values[:, :100], axis=1), axis=1) == 0)):
                    raise MissingArtifact(f"{p}: invalid FINAL shortlist")
                prefixes.append(values[:, :100])
        # Legacy cache only binds scores through the test hash, run and ordered shortlist.
        if not prefixes or any(not np.array_equal(prefixes[0], p) for p in prefixes[1:]):
            raise MissingArtifact("V6.3 FINAL candidate prefix cannot be reconciled")
        blocks(trial / match, rows, 100)
        cache_verified = True
        note = ("V6.3 depth-100 shards and FINAL metadata verified. Reuse at larger depths assumes "
                "the new shortlist has the identical first 100 IDs in every row.")
    except (MissingArtifact, KeyError, OSError, ValueError):
        pass
    estimates = {}
    for depth in DEPTHS:
        reusable = min(depth, 100) if cache_verified else 0
        t63 = rows * (depth - reusable) / rate63
        t9 = rows * depth / rate9 if rate9 else None
        estimates[str(depth)] = {"V6.3_reusable_pairs": rows * reusable, "V6.3_new_pairs": rows * (depth - reusable),
                                 "V9.0_new_pairs": rows * depth, "V6.3_hours": t63 / 3600,
                                 "V9.0_hours": t9 / 3600 if t9 is not None else None,
                                 "additional_GPU_hours": (t63 + t9) / 3600 if t9 is not None else None}
    return {"rows": estimates, "note": note, "V6.3_cache_verified": cache_verified,
            "assumptions": "Uses saved validation throughput. Assumes V9.0 scores all test pairs. Excludes cache construction and startup. No FINAL scoring was run."}


def markdown(report):
    out = ["# V6.3 + V9.0 cached validation ensemble", "",
           "The full-validation sweep is exploratory. Held-out results use a fixed configuration selected only "
           "on the other 2,000 queries. The historical V6.3 + V8.0 comparison is full-validation only.", ""]
    for name, definition in FORMULAS.items():
        out.append(f"- **{name}** — {definition}")
    for depth, item in report["depths"].items():
        out.extend(["", f"## Depth {depth}", "",
                    "| Rank | Method | V6.3/V9 weights | Dense | Exploratory R@10 | MRR@10 | Conditional R@10 | Δ fused V6.3 | Δ fused V9.0 | Δ previous |",
                    "|---:|---|---|---|---:|---:|---:|---:|---:|---:|"])
        mixed = [r for r in item["exploratory_grid"] if 0 < r["V6.3_weight"] < 1]
        for i, r in enumerate(mixed[:10], 1):
            previous = r["delta_previous_exploratory"]
            prev = "—" if previous is None else f"{previous:+.5f}"
            m = r["full"]
            out.append(f"| {i} | {r['method']} | {r['V6.3_weight']:.2f}/{r['V9.0_weight']:.2f} | "
                       f"{r['dense_fusion']} | {m['Recall@10']:.5f} | {m['MRR@10']:.5f} | "
                       f"{m['conditional_Recall@10']:.5f} | {m['delta_V6.3_fused_baseline']:+.5f} | {m['delta_V9.0_fused_baseline']:+.5f} | {prev} |")
        for key in ("selected_on_selection", "mixed_selected_on_selection"):
            r = item[key]
            m = r["held_out"]
            out.append(f"- {key.replace('_', ' ')}: {r['method']} with {r['V6.3_weight']:.2f}/{r['V9.0_weight']:.2f}, "
                       f"dense={r['dense_fusion']}, selection R@10={r['selection']['Recall@10']:.5f}, "
                       f"held-out R@10={m['Recall@10']:.5f}, MRR@10={m['MRR@10']:.5f}, "
                       f"conditional R@10={m['conditional_Recall@10']:.5f}, "
                       f"held-out Δ fused V6.3={m['delta_V6.3_fused_baseline']:+.5f}, Δ fused V9.0={m['delta_V9.0_fused_baseline']:+.5f}.")
        for dense, measures in item["standalone"].items():
            for fold in ("full", "held_out"):
                p = measures[fold]["paired_V63_then_V9"]
                out.append(f"- Standalone overlap ({fold}, dense={dense}): V6.3 only {p['first_only']}, "
                           f"V9.0 only {p['second_only']}, both {p['both']}, neither {p['neither']}; "
                           f"oracle R@10 {p['oracle_Recall@10']:.5f}.")
    estimate = report["final_estimates"]
    out.extend(["", "## Additional FINAL scoring cost", "", estimate["note"], estimate["assumptions"], "",
                "| Depth | V6.3 reused pairs | V6.3 new pairs | V9.0 new pairs | Additional GPU hours |",
                "|---:|---:|---:|---:|---:|"])
    for depth, r in estimate["rows"].items():
        hours = r["additional_GPU_hours"]
        out.append(f"| {depth} | {r['V6.3_reusable_pairs']:,} | {r['V6.3_new_pairs']:,} | "
                   f"{r['V9.0_new_pairs']:,} | {hours:.2f} |" if hours is not None else
                   f"| {depth} | {r['V6.3_reusable_pairs']:,} | {r['V6.3_new_pairs']:,} | {r['V9.0_new_pairs']:,} | — |")
    out.extend(["", "## Recommendation", "", report["recommendation"], "",
                "V6.3 legacy score shards lack row IDs and weight hashes. Alignment is supported by the checkpoint/run "
                "metadata, exact equality with V9.0's ordered candidate arrays, and reproduced published metrics."])
    return "\n".join(out) + "\n"


def run(artifacts, data):
    configure({"SEED": SEED, "TOP_K": 10})
    candidates, a, b, labels, ordered, split, parents, refs, checkpoints = inputs(artifacts, data)
    print("Aligned both validation caches. Running the CPU fusion grid.", flush=True)
    grid, partition = evaluate_grid(candidates, a, b, labels, ordered)
    cost = final_estimates(data, artifacts, parents, refs, checkpoints)
    choices = [(int(d), r["mixed_selected_on_selection"]) for d, r in grid.items()]
    best_tune = max(r["selection"]["Recall@10"] for _, r in choices)
    # Pick the lowest-cost depth within a prespecified half-point of the best selection score.
    d, chosen = min((x for x in choices if x[1]["selection"]["Recall@10"] >= best_tune - .005),
                    key=lambda x: x[0])
    hold = chosen["held_out"]
    delta = min(hold["delta_V6.3_fused_baseline"], hold["delta_V9.0_fused_baseline"])
    previous = PREVIOUS.get(d)
    comparison = (f" Its full-validation R@10 delta versus the historical exploratory ensemble is "
                  f"{chosen['full']['Recall@10'] - previous:+.5f}." if previous is not None else "")
    guidance = ("Consider this configuration for FINAL after reviewing the scoring cost."
                if delta > 0 and (previous is None or chosen["full"]["Recall@10"] > previous)
                else "Keep the current best pipeline as the default and treat this ensemble as exploratory.")
    recommendation = (f"Selection chose the lowest-cost depth within 0.005 R@10 of the strongest mixed candidate. "
                      f"Depth {d}, {chosen['method']}, weights {chosen['V6.3_weight']:.2f}/{chosen['V9.0_weight']:.2f}, "
                      f"dense={chosen['dense_fusion']}. Held-out R@10 is {hold['Recall@10']:.5f}, "
                      f"with a {delta:+.5f} change versus the stronger fused individual model."
                      f"{comparison} {guidance}")
    previous_path = artifacts / "diagnostics" / "ee8843b3b580bace" / "report.json"
    prior_configuration = {}
    if previous_path.is_file():
        try:
            prior = read_json(previous_path)
            if prior.get("alignment", {}).get("split_id") == split:
                for depth, row in prior.get("ensemble", {}).get("best_by_depth", {}).items():
                    if int(depth) in PREVIOUS and math.isclose(row["Recall@10"], PREVIOUS[int(depth)], abs_tol=1e-8):
                        prior_configuration[depth] = row
        except (MissingArtifact, KeyError, ValueError):
            pass  # Historical comparison values were provided independently.
    report = {"status": "complete", "split_id": split, "partition": partition, "formulas": FORMULAS,
              "source_runs": {name: {"path": str(parent), "epoch": r["best_epoch"],
                                     "fingerprint": r["fingerprint"]}
                              for name, parent, r in zip(("V6.3", "V9.0"), parents, refs)},
              "previous_exploratory_reference": PREVIOUS, "verified_previous_configurations": prior_configuration,
              "depths": grid, "final_estimates": cost, "recommended_depth": d, "recommendation": recommendation}
    folder = artifacts / "diagnostics" / "v63-v90-ensemble"
    write_json(folder / "report.json", report)
    (folder / "report.md").write_text(markdown(report), encoding="utf-8")
    print(recommendation)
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
