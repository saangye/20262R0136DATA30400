"""Tune cached validation scores and generate Kaggle CSVs on CPU."""

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from .automation import auto_digest
from .common import check_rankings, configure, read_records, validation_split
from .diagnostics import MissingArtifact, load_model_artifacts, read_json, required
from .final_score_cache import load_bundle
from .v62 import fingerprint


MODELS = ("V6.3", "V8.0")
RUNS = ("69c6632b070bd37c", "ee9ea5647157b721")
SEED = 42


def normalize(scores, method, temperature):
    if method == "raw":
        return scores
    x = scores.astype(np.float64)
    if method == "softmax":
        exp = np.exp((x - x.max(axis=1, keepdims=True)) / temperature)
        return exp / exp.sum(axis=1, keepdims=True)
    if method == "minmax":
        x -= x.min(axis=1, keepdims=True)
        scale = x.max(axis=1, keepdims=True)
    elif method == "zscore":
        x -= x.mean(axis=1, keepdims=True)
        scale = x.std(axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown normalization {method}")
    return np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)


def ranks(score):
    return np.argsort(np.argsort(-score, axis=1, kind="stable"), axis=1, kind="stable") + 1


def rank_predictions(candidates, models, config, dense=None, *, limit=10):
    depth = config["depth"]
    weight_map = config["weights"]
    if type(depth) is not int or not 10 <= depth <= candidates.shape[1]:
        raise ValueError("Depth must be an integer from 10 to the maximum cached depth")
    if not weight_map or any(not np.isfinite(w) or w < 0 for w in weight_map.values()):
        raise ValueError("Model weights must be finite and nonnegative")
    active = [(models[name][:, :depth], weight) for name, weight in weight_map.items() if weight > 0]
    w_dense = float(config.get("dense_weight", 0))
    k = float(config.get("rank_constant", 20))
    t = float(config.get("temperature", 1))
    if not active or not 0 <= w_dense <= 1 or not np.isfinite(k) or k <= 0 or not np.isfinite(t) or t <= 0:
        raise ValueError("Invalid fusion weights, temperature, or rank constant")
    method = config.get("normalization", "raw")
    fusion = config.get("fusion", "score")
    mode = config.get("dense_mode", "joint")
    if fusion not in {"score", "rrf"} or mode not in {"joint", "rank_post"}:
        raise ValueError("Invalid fusion or dense mode")
    total = np.zeros_like(active[0][0], dtype=np.float64)
    scale = np.zeros((len(total), 1), dtype=np.float64)
    for scores, w in active:
        if config.get("adaptive"):
            z = normalize(scores, "zscore", t)
            top = np.partition(z, -2, axis=1)[:, -2:]
            w = w * (1 + np.minimum(np.abs(top[:, 1] - top[:, 0]), 5))[:, None]
        value = 1. / (k + ranks(scores)) if fusion == "rrf" else normalize(scores, method, t)
        total += w * value
        scale += w
    total /= scale
    if w_dense:
        if mode == "rank_post":
            dense_signal = 1. / (k + np.arange(1, depth + 1))
            total = (1 - w_dense) / (k + ranks(total)) + w_dense * dense_signal
        else:
            if dense is None:
                raise ValueError("Joint dense fusion requires cached dense scores")
            signal = dense[:, :depth]
            value = (1. / (k + ranks(signal)) if fusion == "rrf" else normalize(signal, method, t))
            total = (1 - w_dense) * total + w_dense * value
    order = np.argsort(-total, axis=1, kind="stable")[:, :limit]
    return np.take_along_axis(candidates[:, :depth], order, axis=1)


def predictions_digest(ranked):
    return hashlib.sha256(ranked.astype("<i8").tobytes()).hexdigest()


def measures(predictions, labels):
    hits = predictions == labels[:, None]
    return {"Recall@10": float(hits.any(axis=1).mean()),
            "MRR@10": float((hits / np.arange(1, 11)).sum(axis=1).mean())}


def validation_inputs(artifacts, data):
    configure({"SEED": SEED, "TOP_K": 10})
    catalog_path, labels_path = [required(data / name) for name in ("catalog.json", "train_gold.json")]
    corpus, catalog = read_records(catalog_path, "item_id")
    del corpus
    records, queries = read_records(labels_path, "query_id")
    index = {item: i for i, item in enumerate(catalog)}
    labels = np.asarray([index[row["item_id"]] for row in records])
    del records
    _, val, split = validation_split(labels, catalog, queries, fraction=.2)
    sources = {}
    for model, key in zip(MODELS, RUNS):
        folder = artifacts / model / key
        sources[model] = (folder, read_json(folder / "report.json"))
    digests = {"catalog": auto_digest(catalog_path), "labels": auto_digest(labels_path)}
    loaded = {name: load_model_artifacts(name, sources, artifacts, labels[val], len(catalog), split, digests)
              for name in MODELS}
    candidates = loaded[MODELS[0]]["ranks"][:, :200]
    if any(not np.array_equal(candidates, info["ranks"][:, :200]) for info in loaded.values()):
        raise MissingArtifact("V6.3 and V8.0 candidate IDs or order differ")
    provenance = {name: {"fingerprint": report["fingerprint"], "epoch": report["best_epoch"],
                         "checkpoint_sha256": auto_digest(required(folder / "cross" / "best.pt"))}
                  for name, (folder, report) in sources.items()}
    return candidates, {name: item["scores"] for name, item in loaded.items()}, labels[val], split, provenance


def search_grid():
    for depth in (50, 100, 150, 200):
        for w, dense, adaptive in product((0., .15, .25, .35, .5, .65, .75, .85, 1.),
                                         (0., .125, .25, .375), (False, True)):
            if w in (0., 1.) and adaptive:
                continue
            base = dict(depth=depth, weights={"V6.3": w, "V8.0": 1-w},
                        dense_weight=dense, dense_mode="rank_post", adaptive=adaptive)
            for norm, temp in (("raw", 1.), ("minmax", 1.), ("zscore", 1.),
                               ("softmax", .5), ("softmax", 1.), ("softmax", 2.)):
                yield {**base, "fusion": "score", "normalization": norm, "temperature": temp,
                       "rank_constant": 20}
            for k in (10, 20, 60):
                yield {**base, "fusion": "rrf", "normalization": "raw", "rank_constant": k}


def search(artifacts, data, out, count):
    candidates, models, labels, split, provenance = validation_inputs(artifacts, data)
    order = np.random.default_rng(SEED).permutation(len(labels))
    select, hold = np.split(order, [len(order)//2])
    unique, by_family, selection_signatures = {}, {}, {}
    rank_salts = np.random.default_rng(SEED).integers(1, np.iinfo(np.uint64).max, size=10, dtype=np.uint64)
    for cfg in search_grid():
        predictions = rank_predictions(candidates, models, cfg)
        key = predictions_digest(predictions)
        if key not in unique:
            selection_signatures[key] = np.bitwise_xor.reduce(
                predictions[select].astype(np.uint64) * rank_salts, axis=1)
            unique[key] = {"config": cfg, "rank_hash": key, "selection": measures(predictions[select], labels[select]),
                           "exploratory_full": measures(predictions, labels)}
        family = "ensemble" if all(cfg["weights"].values()) else next(k for k,v in cfg["weights"].items() if v)
        group = by_family.setdefault(family, {})
        group.setdefault(key, cfg)
    def order_by(row, subset):
        return row[subset]["Recall@10"], row[subset]["MRR@10"]

    # Rank by selection quality and expose held-out metrics only after selection.
    ordered = sorted(unique.values(), key=lambda r: order_by(r, "selection"), reverse=True)
    chosen = []
    for row in ordered:
        sig = selection_signatures[row["rank_hash"]]
        if all(np.mean(sig != selection_signatures[other["rank_hash"]]) >= .01 for other in chosen):
            chosen.append(row)
            if len(chosen) == count:
                break
    if len(chosen) < 30:
        raise ValueError(f"Only {len(chosen)} rankings differing on at least 1% of selection queries; need 30")
    for row in chosen:
        pred = rank_predictions(candidates, models, row["config"])
        row["held_out"] = measures(pred[hold], labels[hold])
    summary = {}
    for family, hashes in by_family.items():
        summary[family] = {}
        for key, subset in (("selected", "selection"), ("exploratory_best", "exploratory_full")):
            winner = max(hashes, key=lambda h: order_by(unique[h], subset))
            row = {**unique[winner], "config": hashes[winner]}
            if key == "selected":
                pred = rank_predictions(candidates, models, row["config"])
                row["held_out"] = measures(pred[hold], labels[hold])
            else:
                row.pop("held_out", None)
            summary[family][key] = row
    out.mkdir(parents=True, exist_ok=True)
    report = {"version": 1, "split_id": split, "sources": provenance, "seed": SEED,
              "selection_queries": len(select), "held_out_queries": len(hold), "unique_rankings": len(unique),
              "minimum_selection_query_difference": .01,
              "configurations": chosen, "family_results": summary,
              "note": "Historical validation scores support ordered ranks; search uses rank-post dense fusion. "
                      "Joint score/dense fusion is supported on portable test bundles."}
    write_new(out / "configurations.json", report)
    lines = ["# Cached validation parameter search", "",
             "Config selection uses one seeded half. Full-validation maxima are exploratory.", "",
             "| Model or ensemble | Selection R@10 | Held-out R@10 | Held-out MRR@10 | Exploratory R@10 | Exploratory MRR@10 |",
             "|---|---:|---:|---:|---:|---:|"]
    for family, values in summary.items():
        chosen_row, best = values["selected"], values["exploratory_best"]["exploratory_full"]
        held = chosen_row["held_out"]
        lines.append(f"| {family} | {chosen_row['selection']['Recall@10']:.5f} | {held['Recall@10']:.5f} | "
                     f"{held['MRR@10']:.5f} | {best['Recall@10']:.5f} | {best['MRR@10']:.5f} |")
    lines += ["", "The selected configurations are ranked by selection Recall@10 then MRR@10. "
              "Exact options, rank hashes and held-out results are in configurations.json."]
    write_text_new(out / "report.md", "\n".join(lines) + "\n")
    print(f"Saved {len(chosen)} distinct configurations from {len(unique)} validation rankings to {out}")
    return report


def write_new(path, data):
    content = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"{path} differs; choose a fresh output directory")
        return
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def write_text_new(path, content):
    if path.exists():
        if path.read_bytes() != content.encode("utf-8"):
            raise ValueError(f"{path} differs; choose a fresh output directory")
        return
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(content)


def csv_text(header, rows):
    import io

    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue()


def batch(config_file, paths, out, student_id="2022320108"):
    configure({"TOP_K": 10})
    if not student_id.isascii() or not student_id.isdigit():
        raise ValueError("Student ID must be ASCII digits")
    configs = read_json(config_file)
    from_search = "configurations" in configs
    entries = configs["configurations"] if from_search else [{"config": configs}]
    needed = {name for entry in entries for name, w in entry["config"]["weights"].items() if w > 0}
    if needed - paths.keys():
        raise MissingArtifact(f"Missing bundle arguments for {sorted(needed - paths.keys())}")
    if not needed:
        raise ValueError("Provide at least one nonzero model weight")
    sources = {name: load_bundle(paths[name]) for name in sorted(needed)}
    first = max(sources.values(), key=lambda bundle: bundle[3].shape[1])
    _, queries, catalog, ids, _, dense = first
    model_values = {}
    provenance = {}
    for name, (meta, q, c, cand, raw, values) in sources.items():
        expected = configs.get("sources", {}).get(name, {})
        width = cand.shape[1]
        if (meta.get("experiment_id") != name or any(meta.get(k) != v for k, v in expected.items())
                or meta["test_sha256"][:16] != first[0]["test_sha256"][:16]
                or (len(meta["test_sha256"]) == len(first[0]["test_sha256"])
                    and meta["test_sha256"] != first[0]["test_sha256"])
                or q != queries or c != catalog
                or not np.array_equal(cand, ids[:, :width])
                or not np.allclose(values, dense[:, :width], atol=2e-4, rtol=0)):
            raise ValueError(f"{name}: score bundle provenance, candidates, query IDs or dense scores differ")
        model_values[name] = raw
        provenance[name] = {k: meta.get(k) for k in ("fingerprint", "epoch", "checkpoint_sha256",
                                                    "test_sha256", "candidate_sha256")}
    header = ["query_id", *(f"item_id_{i}" for i in range(1, 11))]
    checksums, summary = {}, []
    out.mkdir(parents=True, exist_ok=True)
    for i, entry in enumerate(entries, 1):
        cfg = entry["config"]
        max_depth = min(model_values[name].shape[1] for name, w in cfg["weights"].items() if w > 0)
        ranked = rank_predictions(ids[:, :max_depth], model_values, cfg, dense=dense[:, :max_depth])
        check_rankings(ranked, len(queries), 10, len(catalog))
        content = csv_text(header, ([qid, *(catalog[j] for j in row)] for qid, row in zip(queries, ranked)))
        digest = hashlib.sha256(content.encode()).hexdigest()
        duplicate = checksums.get(digest)
        label = f"{i:03d}_d{cfg['depth']}_{cfg.get('fusion', 'score')}_{fingerprint(cfg)[:8]}"
        filename = f"{label}/{student_id}_final.csv"
        row = {"filename": duplicate or filename, "duplicate_of": duplicate, "sha256": digest,
               "configuration": cfg,
               "validation": {k: entry[k] for k in ("selection", "held_out", "exploratory_full") if k in entry}}
        if duplicate is None:
            folder = out / label
            folder.mkdir(exist_ok=True)
            write_text_new(out / filename, content)
            write_new(folder / "configuration.json", {**row, "score_sources": provenance})
            checksums[digest] = filename
        summary.append(row)
    cols = ["submission", "sha256", "duplicate_of", "configuration", "selection_R@10", "selection_MRR@10",
            "held_out_R@10", "held_out_MRR@10", "exploratory_R@10", "exploratory_MRR@10"]
    rows = []
    for row in summary:
        values = row["validation"]
        rows.append([row["filename"], row["sha256"], row["duplicate_of"], json.dumps(row["configuration"], sort_keys=True),
                     *(values.get(k, {}).get(m) for k in ("selection", "held_out", "exploratory_full")
                       for m in ("Recall@10", "MRR@10"))])
    write_text_new(out / "summary.csv", csv_text(cols, rows))
    print(f"Generated {len(checksums)} distinct submissions; {len(summary) - len(checksums)} duplicate configurations.")
    if from_search and len(checksums) < 30:
        raise ValueError("Fewer than 30 distinct test rankings; duplicate rows are recorded in summary.csv")
    return summary


def plan(artifacts, data):
    from .diagnostics import candidate_source
    from .final_score_cache import BLOCK, prefix_sources, score_block

    test = required(data / "test_queries.json")
    _, queries = read_records(test, "query_id")
    _, catalog = read_records(required(data / "catalog.json"), "item_id")
    test_hash = auto_digest(test)
    name = f"test-{test_hash[:16]}"
    reports = {m: (artifacts / m / key, read_json(artifacts / m / key / "report.json"))
               for m, key in zip(MODELS, RUNS)}
    output = {}
    for model, (folder, report) in reports.items():
        cache, _ = candidate_source(artifacts, reports, model)
        matrices = []
        for p in cache.glob(f"{name}-*.npy"):
            width = p.stem.rsplit("-", 1)[-1]
            if width.isdigit():
                rows = np.load(p, mmap_mode="r", allow_pickle=False)
                if rows.shape == (len(queries), int(width)) and rows.dtype.kind in "iu":
                    matrices.append(rows)
        candidates = max(matrices, key=lambda a: a.shape[1])[:, :200] if matrices else None
        checkpoint = required(folder / "cross" / "best.pt")
        sources = []
        if candidates is not None:
            manifest = {"experiment_id": model, "fingerprint": report["fingerprint"], "epoch": report["best_epoch"],
                        "checkpoint_sha256": auto_digest(checkpoint), "test_sha256": test_hash,
                        "query_order_sha256": fingerprint(queries), "catalog_order_sha256": fingerprint(catalog)}
            sources = prefix_sources(folder, folder / "final-depth-200" / name, cache, name, candidates,
                                     report, checkpoint, manifest, artifacts)
        reusable = 0
        for i in range(0, len(queries), BLOCK):
            rows = min(BLOCK, len(queries)-i)
            for depth, path, _ in sources:
                if score_block(path / f"{i:06d}.npy", (rows, depth)) is not None:
                    reusable += min(depth, candidates.shape[1]) * rows
                    break
        pairs = len(queries) * 200 - reusable
        rate = report.get("full_validation_throughput", {}).get("pairs_per_second")
        output[model] = {"reusable_pairs": reusable, "new_pairs": pairs, "pairs_per_second": rate,
                         "estimated_scoring_hours": pairs / rate / 3600 if rate else None,
                         "sources": [str(path) for _, path, _ in sources]}
    print(json.dumps(output, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("search", "plan"):
        command = modes.add_parser(mode)
        command.add_argument("--artifacts", type=Path, default=Path("artifacts"))
        command.add_argument("--data-dir", type=Path, default=Path("."))
        if mode == "search":
            command.add_argument("--out", type=Path, default=Path("artifacts/diagnostics/submission-search"))
            command.add_argument("--count", type=int, default=100)
    command = modes.add_parser("batch")
    command.add_argument("--config", required=True, type=Path)
    command.add_argument("--bundle", action="append", required=True, metavar="MODEL=PATH")
    command.add_argument("--out", required=True, type=Path)
    command.add_argument("--student-id", default="2022320108")
    args = parser.parse_args()
    try:
        if args.mode == "search":
            search(args.artifacts, args.data_dir, args.out, args.count)
        elif args.mode == "plan":
            plan(args.artifacts, args.data_dir)
        else:
            pairs = [v.split("=", 1) for v in args.bundle]
            paths = dict((name, Path(path)) for name, path in pairs)
            if len(paths) != len(pairs):
                raise ValueError("Each model may have only one bundle")
            batch(args.config, paths, args.out, args.student_id)
    except (MissingArtifact, KeyError, ValueError, OSError) as error:
        parser.exit(1, f"Blocked: {error}\n")


if __name__ == "__main__":
    main()
