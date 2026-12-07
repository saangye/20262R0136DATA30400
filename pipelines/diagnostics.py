"""Read-only CPU audit of existing V6.3 and V8.0 validation artifacts."""

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from .automation import auto_digest
from .balanced import FIELDS, balanced_pair, tokenize_products
from .common import metadata_text, read_records, validation_split, write_json
from .semantic_reviews import split_reviews
from .v6 import rerank
from .v62 import fingerprint


RUNS = {"V6.3": "69c6632b070bd37c", "V8.0": "ee9ea5647157b721"}
BASELINE_EPOCHS = {"V6.3": 2, "V8.0": 1}
CUTOFFS = (10, 15, 20, 30, 50, 100, 200)
TARGETS = (.75, .80, .85)
VALIDATION_DEPTH = 200
BLOCK = 32
VERSION = 1


class MissingArtifact(ValueError):
    pass


def required(path):
    if not path.is_file():
        raise MissingArtifact(str(path))
    return path


def read_json(path):
    try:
        return json.loads(required(path).read_text())
    except (ValueError, OSError) as error:
        if isinstance(error, MissingArtifact):
            raise
        raise MissingArtifact(f"{path} (unreadable JSON)") from None


def resolve(output, recorded):
    path = Path(recorded)
    if path.exists():
        return path
    if "artifacts" in path.parts:
        return output.joinpath(*path.parts[path.parts.index("artifacts") + 1:])
    return path


def inventory(output):
    discovered, issues = {}, []
    for name, run in RUNS.items():
        parent = output / name / run
        path = parent / "report.json"
        pointer = output / name / "latest.json"
        if not path.is_file() and pointer.is_file():
            try:
                path = resolve(output, read_json(pointer)["report"])
            except (MissingArtifact, KeyError):
                pass
        try:
            discovered[name] = (path.parent, read_json(path))
        except MissingArtifact as error:
            issues.append(str(error))
    return discovered, issues


def load_scores(parent, epoch, rows):
    folder = parent / "cross" / f"full-epoch-{epoch}"
    expected = [(folder / f"{start:06d}.npy", min(BLOCK, rows - start))
                for start in range(0, rows, BLOCK)]
    missing = [str(path) for path, _ in expected if not path.is_file()]
    if missing:
        raise MissingArtifact(f"{folder}: missing {len(missing)}/{len(expected)} shards "
                              f"({', '.join(Path(p).name for p in missing)})")
    blocks = []
    for path, count in expected:
        try:
            scores = np.load(path, allow_pickle=False)
        except (ValueError, OSError, EOFError):
            raise MissingArtifact(f"{path} (unreadable score shard)") from None
        if scores.shape != (count, VALIDATION_DEPTH) or scores.dtype != np.float32 or not np.isfinite(scores).all():
            raise MissingArtifact(f"{path} (invalid shape, dtype, or scores)")
        blocks.append(scores)
    return np.vstack(blocks)


def candidate_matrix(folder, rows, size):
    paths = sorted((int(p.stem.rsplit("-", 1)[-1]), p) for p in folder.glob("validation-*.npy")
                   if p.stem.rsplit("-", 1)[-1].isdigit())
    aligned = []
    for width, path in paths:
        if width < VALIDATION_DEPTH:
            continue
        try:
            data = np.load(path, allow_pickle=False)
        except (ValueError, OSError, EOFError):
            raise MissingArtifact(f"{path} (unreadable candidate cache)") from None
        if (data.shape != (rows, width) or data.dtype.kind not in "iu" or data.min() < 0
                or data.max() >= size or np.any(np.diff(np.sort(data, axis=1), axis=1) == 0)):
            raise MissingArtifact(f"{path} (invalid candidate cache)")
        if aligned and not np.array_equal(data[:, :VALIDATION_DEPTH], aligned[0][1][:, :VALIDATION_DEPTH]):
            raise MissingArtifact(f"{folder}: validation candidate caches disagree within the first 200 ranks")
        aligned.append((path, data))
    if not aligned:
        raise MissingArtifact(f"{folder}/validation-200.npy or validation-500.npy (at least 200 candidates required)")
    return aligned[-1]


def gold_ranks(candidates, labels):
    matches = candidates == labels[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1) + 1, 0)


def metrics(ranks):
    hits = (ranks > 0) & (ranks <= 10)
    return {"Recall@10": float(hits.mean()),
            "MRR@10": float(np.where(hits, 1. / np.maximum(ranks, 1), 0.).mean())}


def candidate_source(output, discovered, model):
    if model == "V6.3":
        report = discovered[model][1]
        pointer = report.get("artifacts", {}).get("retrieval_cache")
        if not pointer:
            raise MissingArtifact("V6.3 report is missing artifacts.retrieval_cache")
        return resolve(output, pointer), None
    report = discovered[model][1]
    pointer = report.get("artifacts", {}).get("mining")
    folder = resolve(output, pointer) if pointer else output / "hard_negative_mining" / "45536f0bddd5411a"
    manifest = read_json(folder / "manifest.json")
    try:
        identity = manifest["configuration"]["retrieval"]
    except KeyError:
        raise MissingArtifact(f"{folder}/manifest.json (missing retrieval identity)") from None
    return output / "V6" / "cache" / fingerprint(identity)[:16], identity


def load_model_artifacts(model, discovered, output, labels, size, split, input_hashes):
    if model not in discovered:
        raise MissingArtifact(str(output / model / RUNS[model] / "report.json"))
    parent, report = discovered[model]
    if (report.get("status") != "complete" or report.get("split_id") != split
            or report.get("v7", {}).get("selection", {}).get("generator") != "V5.1"
            or not report.get("best_epoch")):
        raise MissingArtifact(f"{parent}/report.json (requires a completed matching split with frozen V5.1)")
    folder, identity = candidate_source(output, discovered, model)
    if identity and (identity["split"] != split
                     or any(identity.get(k) != digest for k, digest in input_hashes.items())):
        raise MissingArtifact(f"{folder} (mining identity differs from local split or input bytes)")
    if identity and "V6.3" in discovered:
        reference = discovered["V6.3"][1]
        reconstructed = fingerprint({"retrieval": identity, "configuration": reference["configuration"]})
        if reconstructed != reference.get("fingerprint"):
            raise MissingArtifact("V6.3 report fingerprint does not match the V8.0 retrieval identity")
    path, ranks = candidate_matrix(folder, len(labels), size)
    scores = load_scores(parent, report["best_epoch"], len(labels))
    saved = {(r["depth"], r["method"]): r for r in report.get("full_validation", [])}
    for k in (100, 200):
        for method in ("cross", "fusion"):
            observed = metrics(gold_ranks(rerank(ranks[:, :k], scores[:, :k], method), labels))
            source = saved.get((k, method), {})
            if (not all(key in source and math.isclose(source[key], value, abs_tol=1e-8, rel_tol=0)
                        for key, value in observed.items())
                    or not math.isclose(source.get("candidate_recall", -1),
                                        (gold_ranks(ranks[:, :k], labels) > 0).mean(), abs_tol=1e-8)):
                raise MissingArtifact(f"{parent}: cached scores do not reproduce published depth {k} {method} metrics")
    return {"scores": scores, "ranks": ranks, "cache": str(path), "epoch": report["best_epoch"]}


def rank_weights(scores):
    return np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1, kind="stable") + 1


def normalized(scores):
    centered = scores.astype(np.float64) - scores.mean(axis=1, keepdims=True, dtype=np.float64)
    scale = centered.std(axis=1, keepdims=True)
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale != 0)


def ensemble(first, second, labels):
    rows, oracle = [], []
    for k in (100, 200):
        ranks = first["ranks"][:, :k]
        if not np.array_equal(np.sort(ranks, axis=1), np.sort(second["ranks"][:, :k], axis=1)):
            raise MissingArtifact(f"V6.3 and V8.0 candidate IDs differ at depth {k}")
        if not np.array_equal(ranks, second["ranks"][:, :k]):
            raise MissingArtifact(f"V6.3 and V8.0 dense rank order differs at depth {k}")
        a, b = first["scores"][:, :k], second["scores"][:, :k]
        methods = {"raw": (a, b), "row_zscore": (normalized(a), normalized(b)),
                   "rrf": (1. / (20 + rank_weights(a)), 1. / (20 + rank_weights(b)))}
        for fusion in ("cross", "fusion"):
            for name, (sa, sb) in methods.items():
                for w in (1., .75, .5, .25, 0.):
                    found = gold_ranks(rerank(ranks, w * sa + (1. - w) * sb, fusion), labels)
                    rows.append({"depth": k, "scoring": name, "V6.3_weight": w, "dense_fusion": fusion == "fusion",
                                 **metrics(found)})
            ax = metrics_pair(ranks, a, labels, fusion)
            bx = metrics_pair(ranks, b, labels, fusion)
            oracle.append({"depth": k, "dense_fusion": fusion == "fusion", "V6.3_only": int((ax & ~bx).sum()),
                           "V8.0_only": int((bx & ~ax).sum()), "both": int((ax & bx).sum()),
                           "neither": int((~ax & ~bx).sum()), "oracle_Recall@10": float((ax | bx).mean())})
    return {"rows": rows, "oracle": oracle, "exploratory": True,
            "best_by_depth": {str(k): max((r for r in rows if r["depth"] == k),
                                          key=lambda r: (r["Recall@10"], r["MRR@10"])) for k in (100, 200)}}


def metrics_pair(candidates, scores, labels, method):
    rank = gold_ranks(rerank(candidates, scores, method), labels)
    return (rank > 0) & (rank <= 10)


def ceilings(bert, labels):
    rows = []
    for method in ("cross", "fusion"):
        ranks = gold_ranks(rerank(bert["ranks"][:, :200], bert["scores"], method), labels)
        for k in CUTOFFS:
            retained = int(((ranks > 0) & (ranks <= k)).sum())
            maximum = retained / len(labels)
            rows.append({"method": method, "depth": k, "retained": retained, "ceiling": maximum,
                         "targets": {str(target): {"required_conditional": target / maximum if maximum else None,
                                                   "achievable": maximum >= target}
                                     for target in TARGETS}})
    return rows


def token_audit(tokenizer_path, labels, rows, catalog, records, progress):
    """Count the original and allotted WordPieces using V6.3's exact packing rules."""
    from transformers import BertTokenizerFast

    required(tokenizer_path / "vocab.txt")
    tokenizer = BertTokenizerFast.from_pretrained(tokenizer_path, local_files_only=True)
    original, allotted = [], []
    for start in tqdm(range(0, len(rows), 128), desc="Balanced-512 CPU token counts", unit="batch"):
        indices = rows[start:start + 128]
        reviews = split_reviews([records[i] for i in indices])
        metadata = [[metadata_text(catalog[j].get(k)) for k in FIELDS]
                    for j in labels[start:start + len(indices)]]
        products = tokenize_products(tokenizer, metadata)
        sentences = [s for row in reviews for review in row for s in review]
        tokens = tokenizer(sentences, add_special_tokens=False, verbose=False)["input_ids"] if sentences else []
        lengths = iter(map(len, tokens))
        for row, fields in zip(reviews, products):
            sizes = [sum(next(lengths) for _ in r) for r in row]
            # Balanced-512 quotas are score-independent. V6.3 fills each quota exactly,
            # so placeholders produce the same lengths without rebuilding sentence embeddings.
            groups = [np.full(n, tokenizer.unk_token_id, dtype=np.int32) for n in sizes]
            kept, _ = balanced_pair((*groups, *fields), 512, tokenizer)
            original.append(sizes + [len(f) for f in fields])
            allotted.append(kept)
        progress(start + len(indices), len(rows))
    return np.asarray(original), np.asarray(allotted)


def divide(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan, dtype=float), where=b > 0)


def describe(values):
    present = np.asarray(values)[np.isfinite(values)]
    return {"n": len(present), "mean": float(present.mean()) if len(present) else None,
            "median": float(np.median(present)) if len(present) else None}


def loss_analysis(original, kept, model, labels):
    review = original[:, :5].sum(1)
    product = original[:, 5:].sum(1)
    dense = gold_ranks(model["ranks"], labels)
    cross = gold_ranks(rerank(model["ranks"][:, :200], model["scores"], "cross"), labels)
    fused = gold_ranks(rerank(model["ranks"][:, :200], model["scores"], "fusion"), labels)
    hit = (fused > 0) & (fused <= 10)
    eligible = (dense > 0) & (dense <= 200)
    axes = {"review_tokens": review, "metadata_tokens": product,
            "review_retention": divide(kept[:, :5].sum(1), review),
            "metadata_retention": divide(kept[:, 5:].sum(1), product)}
    values = {**axes, "heavily_truncated_reviews": ((original[:, :5] > 0) &
                                                   (kept[:, :5] * 4 < original[:, :5])).sum(1),
              "dense_rank_observed": np.where(dense > 0, dense, np.nan),
              "cross_rank_observed": np.where(cross > 0, cross, np.nan),
              "fused_rank_observed": np.where(fused > 0, fused, np.nan)}
    outcomes = {}
    for name, mask in (("fused_success", hit), ("reranking_failure", eligible & ~hit),
                       ("retrieval_failure_at_200", ~eligible)):
        outcomes[name] = {"queries": int(mask.sum()), "stats": {k: describe(v[mask]) for k, v in values.items()},
                          "per_review_allocation": [describe(kept[mask, i]) for i in range(5)],
                          "dense_rank_unobserved": int((mask & (dense == 0)).sum()),
                          "cross_rank_unobserved": int((mask & (cross == 0)).sum())}
    buckets = []
    for name, a in axes.items():
        edges = ([0, .25, .5, .75, 1.001] if "retention" in name else
                 [0, 256, 512, 1024, np.inf] if "review" in name else [0, 64, 128, 256, np.inf])
        for lo, hi in zip(edges, edges[1:]):
            mask = (a >= lo) & (a < hi)
            n = int(mask.sum())
            shortlist = int((mask & eligible).sum())
            count = int((mask & hit).sum())
            buckets.append({"axis": name, "low": lo, "high_exclusive": hi if np.isfinite(hi) else None,
                            "queries": n, "candidate_recall": shortlist / n if n else None,
                            "fused_Recall@10": count / n if n else None,
                            "conditional_Recall@10": count / shortlist if shortlist else None})
    correlations = {}
    for name, a in axes.items():
        selected = eligible & np.isfinite(a)
        x, y = a[selected], hit[selected]
        correlations[name] = (float(np.corrcoef(x, y)[0, 1])
                              if len(x) > 1 and np.ptp(x) > 0 and np.any(y) and not np.all(y) else None)
    return {"outcomes": outcomes, "buckets": buckets, "dense_rank_censor_depth": model["ranks"].shape[1],
            "shortlisted_hit_correlations": correlations,
            "scope": "Gold pairs, length retention only. V6.3 semantic selection fills the exact quotas."}


def compute_costs(original, discovery, train_count, val_count, test_count=19858):
    v8 = discovery.get("V8.0", (None, {}))[1]
    bert = v8.get("estimate", {}).get("paired_bert_benchmark", {})
    train_rate = bert.get("training_pairs_per_second") or 75.248007
    inference_rate = bert.get("inference_pairs_per_second") or 278.821725
    source = "paired SageMaker BERT benchmark, 512 tokens" if bert else "user-reported paired L4 benchmark, 512 tokens"
    full_val = discovery.get("V6.3", (None, {}))[1].get("full_validation_throughput", {})
    stage1_rate = full_val.get("pairs_per_second") or inference_rate
    rows = []
    for name, review_groups, limit in (("five independent", [(i,) for i in range(5)], 256),
                                       ("two grouped", [(0, 1, 2), (3, 4)], 384)):
        passes = len(review_groups)
        # Report per-pair retained metadata across passes. Repeated metadata contributes
        # to each pass's padded cost, along with all special tokens and review separators.
        metadata = None
        if original is not None:
            totals = np.zeros(len(original), dtype=int)
            for group in review_groups:
                available = limit - 3 - (len(group) - 1)
                r = original[:, group].sum(1)
                m = original[:, 5:].sum(1)
                title = np.minimum(original[:, 5], available - (original[:, group] > 0).sum(1))
                review_budget = np.minimum(r, round(.6 * available))
                product = np.maximum(title, np.minimum(m, available - review_budget))
                review_budget = np.minimum(r, available - product)
                totals += np.minimum(m, available - review_budget)
            metadata = describe(totals)
        factors = ((limit / 512) ** 2, limit / 512)

        def hours(pairs, rate):
            return [pairs * factor / rate / 3600 for factor in factors]

        train_pairs = 2 * train_count * 9 * passes
        for staged, depth in [(False, 100), (False, 200), *((True, d) for d in (15, 20, 30, 50))]:
            validation = hours((val_count + 2 * min(256, val_count)) * depth * passes, inference_rate)
            final = hours(test_count * depth * passes, inference_rate)
            stage1_validation = val_count * 200 / stage1_rate / 3600 if staged else 0.
            stage1_final = test_count * 200 / stage1_rate / 3600 if staged else 0.
            rows.append({"architecture": name, "staged": staged, "depth": depth, "passes": passes,
                         "assumed_padded_tokens_per_pass": limit, "metadata_tokens_across_passes_gold_pairs": metadata,
                         "training_pairs": train_pairs, "training_hours": hours(train_pairs, train_rate),
                         "validation_hours_existing_stage1_cache": validation,
                         "stage1_validation_hours_if_missing": stage1_validation,
                         "final_hours_total": [t + stage1_final for t in final]})
    return {"reference": source, "training_pairs_per_second_at_512": train_rate,
            "inference_pairs_per_second_at_512": inference_rate, "stage1_v63_pairs_per_second": stage1_rate,
            "assumptions": ["Two epochs, nine candidates per list, existing training negatives reused.",
                            "Train and infer use the same per-pass sequence cap and repeated metadata.",
                            "Projected GPU ranges scale from quadratic to linear cost in padded length. "
                            "They are planning scenarios, excluding preprocessing, loading, and launch overhead.",
                            "Staged FINAL includes V6.3 at depth 200; validation assumes its score cache exists."],
            "rows": rows}


def recommend(report):
    result = []
    ensemble_report = report.get("ensemble")
    v63 = report.get("ceilings")
    if ensemble_report:
        comparison = []
        for k in (100, 200):
            rows = [r for r in ensemble_report["rows"] if r["depth"] == k and r["dense_fusion"]]
            baseline = next(r for r in rows if r["scoring"] == "raw" and r["V6.3_weight"] == 1.)
            combo = max((r for r in rows if 0. < r["V6.3_weight"] < 1.), key=lambda r: r["Recall@10"])
            comparison.append(f"depth {k}: {combo['Recall@10'] - baseline['Recall@10']:+.4f}")
        result.append("Review exploratory ensemble gains over fused V6.3 (" + ", ".join(comparison)
                      + "). Compare the gain with the cost of scoring both models at test time.")
    else:
        result.append("Complete the CPU ensemble check on AWS before spending GPU time. Keep V6.3 as the reference.")
    if v63:
        possible = [r for r in v63 if r["method"] == "fusion" and 15 <= r["depth"] <= 50
                    and r["targets"]["0.75"]["achievable"]]
        result.append((f"Consider a 3+2 staged proxy at depth {possible[0]['depth']} first; "
                       f"0.75 requires {possible[0]['targets']['0.75']['required_conditional']:.1%} conditional recall."
                       if possible else "The tested small fused shortlists cannot reach 0.75. Defer review-aware training."))
    else:
        result.append("Use V6.3 shortlist ceilings and conditional accuracy to screen the 3+2 staged design before training.")
    result.append("Defer five-pass training and full-depth review-aware inference until a grouped proxy justifies the extra cost.")
    return result


def markdown(report):
    def pct(x):
        return f"{x:.2%}" if x is not None else "—"

    out = ["# Post-V8.0 CPU diagnostics", "", "GPU budget for follow-up: 15 hours.", "",
           "## Artifact checks", ""]
    out.extend(f"- {item}" for item in report["issues"])
    if not report["issues"]:
        out.append("- Cached baselines reproduced at both depths.")
    out.append("- Legacy score shards lack row-level IDs. Alignment is checked via source fingerprints, "
               "reconstructed validation order, candidate arrays, and published Recall/MRR.")
    if "ensemble" in report:
        e = report["ensemble"]
        out.extend(["", "## Ensemble (exploratory)", "",
                    "| Depth | Dense fusion | V6.3 only | V8.0 only | Both | Neither | Oracle R@10 |",
                    "|---|---|---|---|---|---|---|"])
        out.extend(f"| {r['depth']} | {r['dense_fusion']} | {r['V6.3_only']} | {r['V8.0_only']} | {r['both']} | "
                   f"{r['neither']} | {pct(r['oracle_Recall@10'])} |" for r in e["oracle"])
        out.extend(["", "| Depth | Method | V6.3 weight | Dense fusion | R@10 | MRR@10 |",
                    "|---|---|---|---|---|---|"])
        out.extend(f"| {r['depth']} | {r['scoring']} | {pct(r['V6.3_weight'])} | {r['dense_fusion']} | "
                   f"{pct(r['Recall@10'])} | {r['MRR@10']:.5f} |" for r in e["rows"])
    if "ceilings" in report:
        out.extend(["", "## V6.3 shortlist ceilings", "",
                    "| Ranking | Cutoff | Gold retained | Ceiling | Required for 0.75 | 0.80 | 0.85 |",
                    "|---|---|---|---|---|---|---|"])
        for r in report["ceilings"]:
            targets = [pct(t["required_conditional"]) + (" (impossible)" if not t["achievable"] else "")
                       for t in r["targets"].values()]
            out.append(f"| {r['method']} | {r['depth']} | {r['retained']} | {pct(r['ceiling'])} | "
                       + " | ".join(targets) + " |")
    if "information_loss" in report:
        entry = report["information_loss"]
        out.extend(["", "## Information loss on gold pairs", "", entry["scope"], "",
                    "Ranks outside the cached depth are censored. The report compares fused top-10 outcomes at depth 200.", ""])
        for name, row in entry["outcomes"].items():
            out.extend([f"### {name.replace('_', ' ')} ({row['queries']} queries)", "",
                        "| Measure | Mean | Median |", "|---|---|---|"])
            data = {**row["stats"], **{f"review {i} allotted tokens": v
                                     for i, v in enumerate(row["per_review_allocation"], 1)}}
            for measure, value in data.items():
                mean = f"{value['mean']:.3f}" if value["mean"] is not None else "—"
                median = f"{value['median']:.3f}" if value["median"] is not None else "—"
                out.append(f"| {measure} | {mean} | {median} |")
            out.append(f"\nDense ranks censored: {row['dense_rank_unobserved']}. "
                       f"Cross-encoder ranks censored: {row['cross_rank_unobserved']}.")
        correlations = ", ".join(f"{key}={value:+.3f}" for key, value in entry["shortlisted_hit_correlations"].items()
                                 if value is not None)
        if correlations:
            out.append(f"\nCorrelation with fused top-10 success among retrieved gold products: {correlations}.")
        out.extend(["", "| Measure | Bucket [low, high) | Queries | Candidate recall | Fused R@10 | Conditional R@10 |",
                    "|---|---|---|---|---|---|"])
        out.extend(f"| {r['axis']} | {r['low']}–{r['high_exclusive'] if r['high_exclusive'] is not None else '∞'} | "
                   f"{r['queries']} | {pct(r['candidate_recall'])} | {pct(r['fused_Recall@10'])} | "
                   f"{pct(r['conditional_Recall@10'])} |" for r in entry["buckets"])
    out.extend(["", "## Review-aware GPU planning scenarios", "",
                "| Design | Depth | Padded tokens/pass | Mean metadata tokens across passes | Train GPU h | Validation GPU h | FINAL GPU h |",
                "|---|---|---|---|---|---|---|"])
    costs = report["costs"]
    for r in costs["rows"]:
        bands = ["–".join(f"{h:.2f}" for h in r[k])
                 for k in ("training_hours", "validation_hours_existing_stage1_cache", "final_hours_total")]
        name = ("staged " if r["staged"] else "single stage ") + r["architecture"]
        metadata = r["metadata_tokens_across_passes_gold_pairs"] or {}
        value = f"{metadata['mean']:.1f}" if metadata.get("mean") is not None else "—"
        out.append(f"| {name} | {r['depth']} | {r['assumed_padded_tokens_per_pass']} | {value} | "
                   + " | ".join(bands) + " |")
    out.extend(["", f"Throughput reference: {costs['reference']} (training "
                f"{costs['training_pairs_per_second_at_512']:.1f}, inference "
                f"{costs['inference_pairs_per_second_at_512']:.1f} pairs/s)."])
    out.extend(f"- {item}" for item in costs["assumptions"])
    stage1 = next(r["stage1_validation_hours_if_missing"] for r in costs["rows"] if r["staged"])
    out.append(f"- If stage-one validation scores ever need regeneration, the V6.3 pass adds about {stage1:.2f} GPU hours.")
    out.extend(["", "## Recovery estimates for unavailable diagnostics", ""])
    out.extend(f"- {item}" for item in report["recovery"])
    out.extend(["", "## Ranked next steps", ""])
    out.extend(f"{i}. {item}" for i, item in enumerate(report["recommendations"], 1))
    return "\n".join(out) + "\n"


def run_diagnostics(data_dir, output, tokenizer_path, *, verify_course_sizes=True):
    started = time.monotonic()
    output = Path(output)
    data_dir = Path(data_dir)
    tokenizer_path = Path(tokenizer_path)
    runs, issues = inventory(output)
    # Cache summaries only. Any source file modification creates a new audit key.
    paths = [data_dir / name for name in ("catalog.json", "train_gold.json")]
    paths.extend(tokenizer_path / name for name in ("vocab.txt", "tokenizer.json", "tokenizer_config.json"))
    paths.extend([Path(__file__), Path(__file__).with_name("balanced.py"),
                  Path(__file__).with_name("semantic_reviews.py")])
    for name, (parent, report) in runs.items():
        paths.append(parent / "report.json")
        paths.extend((parent / "cross" / f"full-epoch-{report.get('best_epoch')}").glob("*.npy"))
        try:
            pool, _ = candidate_source(output, runs, name)
            paths.extend(pool.glob("validation-*.npy"))
        except MissingArtifact:
            pass
        if name == "V8.0":
            path = report.get("artifacts", {}).get("mining")
            if path:
                paths.append(resolve(output, path) / "manifest.json")
    state = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else (str(p),)
             for p in sorted(set(paths))]
    key = fingerprint({"version": VERSION, "inputs": state})[:16]
    directory = output / "diagnostics" / key
    report_path = directory / "report.json"
    report = read_json(report_path) if report_path.is_file() else {}
    if report.get("status") in {"complete", "partial"}:
        print(f"CPU diagnostics already saved at {report_path}", flush=True)
        return report
    report.update(mode="DIAGNOSTIC", status="running", issues=issues,
                  artifacts={"json": str(report_path), "markdown": str(directory / "report.md")})

    def save(message):
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(report_path, report)
        write_json(output / "diagnostics" / "latest.json", {"status": report["status"], **report["artifacts"]})
        print(f"[{report['elapsed_seconds']:.1f}s] {message}", flush=True)

    save("CPU diagnostic inventory ready.")
    available, original = {}, None
    train_count, val_count = 16000, 4000
    try:
        catalog_path = required(data_dir / "catalog.json")
        gold_path = required(data_dir / "train_gold.json")
        records, query_ids = read_records(gold_path, "query_id")
        catalog, item_ids = read_records(catalog_path, "item_id")
        item_index = {item: i for i, item in enumerate(item_ids)}
        labels = np.asarray([item_index[r["item_id"]] for r in records])
        train, val, split = validation_split(labels, item_ids, query_ids, fraction=.2)
        train_count, val_count = len(train), len(val)
        if verify_course_sizes and (len(catalog), train_count, val_count) != (50000, 16000, 4000):
            raise MissingArtifact("Course data do not match the expected catalog and split sizes")
        labels = labels[val]
        hashes = {"catalog": auto_digest(catalog_path), "labels": auto_digest(gold_path)}
        report["alignment"] = {"split_id": split, "ordered_query_sha256":
                               hashlib.sha256(json.dumps([query_ids[i] for i in val]).encode()).hexdigest(),
                               "score_shards_contain_ids": False}
        for name in RUNS:
            try:
                available[name] = load_model_artifacts(name, runs, output, labels, len(catalog), split, hashes)
                model = available[name]
                report["alignment"][name] = {"candidate_cache": model["cache"], "checkpoint_epoch": model["epoch"],
                                             "verified_metrics": ["R@10", "MRR@10", "candidate recall"]}
            except MissingArtifact as error:
                report["issues"].append(f"{name}: {error}")
        save("Read available rankings and score shards.")
        if "V6.3" in available and "ceilings" not in report:
            report["ceilings"] = ceilings(available["V6.3"], labels)
            save("Saved shortlist ceilings.")
        if len(available) == 2 and "ensemble" not in report:
            try:
                report["ensemble"] = ensemble(available["V6.3"], available["V8.0"], labels)
                save("Saved ensemble grid and oracle counts.")
            except MissingArtifact as error:
                report["issues"].append(f"Ensemble: {error}")
        if "costs" not in report or ("information_loss" not in report and "V6.3" in available):
            try:
                original, kept = token_audit(tokenizer_path, labels, val, catalog, records,
                    lambda progress, total: print(f"[{time.monotonic() - started:.1f}s] Token counts {progress}/{total}",
                                                  flush=True) if progress == total or progress % 1024 == 0 else None)
                if "V6.3" in available:
                    report["information_loss"] = loss_analysis(original, kept, available["V6.3"], labels)
                report["costs"] = compute_costs(original, runs, train_count, val_count)
                save("Saved token retention and GPU planning scenarios.")
            except MissingArtifact as error:
                report["issues"].append(f"Token diagnostics: {error}")
    except (MissingArtifact, KeyError) as error:
        report["issues"].append(str(error) if isinstance(error, MissingArtifact) else "Missing label or artifact metadata field")
    if "costs" not in report:
        report["costs"] = compute_costs(None, runs, train_count, val_count)
    report["recovery_artifact_inventory"] = {
        "V5.1_checkpoint": (output / "V5.1" / "0db02d8e01e6b453" / "best.pt").is_file(),
        **{f"{name}_checkpoint": (parent / "cross" / "best.pt").is_file()
           for name, (parent, _) in runs.items()},
    }
    report["recovery"] = []
    for name in RUNS:
        if name in available:
            continue
        parent, ref = runs.get(name, (output / name / RUNS[name], {}))
        epoch = ref.get("best_epoch") or BASELINE_EPOCHS[name]
        folder = parent / "cross" / f"full-epoch-{epoch}"
        missing_pairs = 200 * sum(min(BLOCK, val_count - offset) for offset in range(0, val_count, BLOCK)
                                  if not (folder / f"{offset:06d}.npy").is_file())
        count = sum((folder / f"{offset:06d}.npy").is_file() for offset in range(0, val_count, BLOCK))
        rate = ref.get("full_validation_throughput", {}).get("pairs_per_second") or (278.82 if name == "V6.3" else 280.22)
        report["recovery"].append(f"{name}: {count}/{math.ceil(val_count / BLOCK)} score shards found at {folder}. "
                                  f"Copy intact artifacts first (CPU only). Regenerating all "
                                  f"{val_count * 200:,} pairs would take about {val_count * 200 / rate / 60:.0f} GPU minutes "
                                  "if matching candidates and sentence vectors are available."
                                  + (f" Missing shards alone represent about {missing_pairs / rate / 60:.1f} GPU minutes."
                                     if missing_pairs else ""))
    if not report["recovery"]:
        report["recovery"].append("No GPU score recovery needed for the available caches.")
    report["recommendations"] = recommend(report)
    report["issues"] = list(dict.fromkeys(report["issues"]))
    report["status"] = "partial" if report["issues"] else "complete"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "report.md").write_text(markdown(report), encoding="utf-8")
    save("Saved JSON and Markdown diagnostic reports.")
    return report


def notebook_summary(report):
    print(f"CPU diagnostic status: {report['status']} ({report['elapsed_seconds']:.1f}s)")
    for item in report["issues"]:
        print(f"Artifact issue: {item}")
    if "ensemble" in report:
        for depth, row in report["ensemble"]["best_by_depth"].items():
            print(f"Best exploratory ensemble at {depth}: R@10={row['Recall@10']:.5f}, MRR={row['MRR@10']:.5f}")
    if "ceilings" in report:
        print("V6.3 ceilings (cutoff: cross / fusion)")
        for cross, fused in zip(report["ceilings"][:7], report["ceilings"][7:]):
            print(f"  {cross['depth']}: {cross['ceiling']:.3f} / {fused['ceiling']:.3f}")
    if "information_loss" in report:
        for outcome, row in report["information_loss"]["outcomes"].items():
            median = row["stats"]["review_retention"]["median"]
            print(f"{outcome}: {row['queries']} queries, median review retention {median}")
    for item in report["recommendations"]:
        print(item)
    print(f"Full Markdown and JSON reports: {report['artifacts']}")
