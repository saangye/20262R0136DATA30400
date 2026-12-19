"""Package and replay the frozen V24-C1 test decision using CPU score caches."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from joblib import load
from threadpoolctl import threadpool_limits

from pipelines.final_score_cache import load_bundle
from tools.v19_matching import posterior
from tools.v22_recovery import baseline_csv
from tools.v23_adaptive import persist_csv
from tools.v24_consensus import ART, ORIGINAL, V15, V17, V19, V22, materialize, resolve

FINAL_SHA = "57a341e2aa7e0ccca5e93077dee8c2708724a4db35669fc672aac3f32b7f30ee"
A3_SHA = "9946ab9ae21931f6655c24997d637291e3ebc7e47220f48b07fdd662f94cd15e"
RUNS = {"V6.3": "69c6632b070bd37c", "V8.0": "ee9ea5647157b721"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(path):
    with np.load(V17 / "final-scores.npz", allow_pickle=False) as archive:
        ids, queries, items = (archive[k] for k in ("candidates", "query_ids", "catalog_item_ids"))
    with np.load(V15 / "final-alignment.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(ids[:, :200], archive["candidates"])
        np.testing.assert_array_equal(queries, archive["query_ids"])
        np.testing.assert_array_equal(items, archive["catalog_item_ids"])
    lookup = {item: i for i, item in enumerate(items)}
    query_list = queries.tolist()

    def ranking(source):
        return baseline_csv(source, query_list, lookup)

    if digest(ORIGINAL) != A3_SHA:
        raise ValueError("Archived V23-A3 checksum differs")
    cross = {}
    for model, run in RUNS.items():
        bundle = ART / model / run / "final-depth-200/test-3f175c4a9517df20"
        _, q, p, candidates, scores, _ = load_bundle(bundle)
        np.testing.assert_array_equal(q, queries)
        np.testing.assert_array_equal(p, items)
        np.testing.assert_array_equal(candidates, ids[:, :200])
        cross[model] = scores
    p = np.load(V22 / "test-matching.npy", allow_pickle=False)
    known = np.isfinite(p)
    _, _, calibration, _ = load(V19 / "correction-D.joblib")
    p[known] = posterior(p[known], calibration)
    raw = np.load(V15 / "final-R_top10.npy", allow_pickle=False)
    branches = {m: ranking(V22 / m / "2022320108_final.csv") for m in ("V19-C", "V20-C", "V20-D")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, ids=ids.astype("i4"), queries=queries, items=items,
                            raw=raw, p=p, anchor=ranking(V17 / "2022320108_final.csv"),
                            a3=ranking(ORIGINAL), **cross, **branches)
    print(f"Bundle SHA-256 {digest(path)}")


def replay(bundle, output):
    if output.exists():
        if digest(output) != FINAL_SHA:
            raise FileExistsError(output)
        print(f"Already verified {output}")
        return
    print("Loading cached scores...", flush=True)
    with np.load(bundle, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}
    ids = a["ids"]
    if ids.shape != (19858, 500) or len(set(a["queries"])) != 19858 or len(set(a["items"])) != 50000:
        raise ValueError("Unexpected test or catalog dimensions")
    predictions = []
    total = len(ids)
    next_progress = 10
    print(f"Ranking {total:,} queries on CPU...", flush=True)
    for start in range(0, total, 256):
        stop = min(start + 256, total)
        sl = slice(start, stop)
        c, raw, p, bert, electra, anchor, old19, old20, old20d = (
            a[k][sl] for k in ("ids", "raw", "p", "V6.3", "V8.0", "anchor", "V19-C", "V20-C", "V20-D")
        )
        # C1 uses finite reference-backed match evidence. The original pack
        # computes temporal and signed channels for other variants only.
        blank = np.zeros(c.shape, dtype="f")
        refs = np.isfinite(p)
        ready = materialize(c, raw, p, bert, electra, blank, anchor, old19, old20, old20d,
                            anchor, blank, refs)
        np.testing.assert_array_equal(ready[0], a["a3"][sl])
        answer = resolve(c, raw, p, bert, electra, blank, refs, ready, None, None,
                         .32, ("C1-relative-metadata",))
        predictions.append(answer["C1-relative-metadata"][0])
        percent = 100 * stop // total
        if percent >= next_progress:
            print(f"  {stop:,}/{total:,} queries ({percent}%)", flush=True)
            next_progress = (percent // 10 + 1) * 10
    candidate = output.with_name("." + output.name + ".verify.csv")
    if candidate.exists():
        raise FileExistsError(candidate)
    persist_csv(candidate, a["queries"].tolist(), a["items"].tolist(), np.vstack(predictions))
    if digest(candidate) != FINAL_SHA:
        raise ValueError(f"Reproduction checksum differs. Inspect {candidate}")
    candidate.rename(output)
    print(f"Verified {output} · SHA-256 {FINAL_SHA}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("pack", "replay"))
    cli.add_argument("bundle", type=Path)
    cli.add_argument("output", type=Path, nargs="?", default=Path("2022320108_final.csv"))
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.action == "pack":
            pack(args.bundle)
        else:
            replay(args.bundle, args.output)
