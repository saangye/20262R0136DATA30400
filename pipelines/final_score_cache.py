"""Ordered, resumable FINAL score bundles and compatible prefix reuse."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .automation import auto_cache_array, auto_digest, auto_guard
from .common import write_json
from .diagnostics import MissingArtifact, read_json, resolve
from .v62 import fingerprint, score_pairs


BLOCK = 32


def candidate_digest(ids):
    return hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()


def bind_bundle(bundle, candidates, query_ids, item_ids, report, checkpoint_hash, test_hash):
    bundle.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 1, "experiment_id": report["experiment_id"], "fingerprint": report["fingerprint"],
                "epoch": report["best_epoch"], "checkpoint_sha256": checkpoint_hash, "test_sha256": test_hash,
                "depth": candidates.shape[1], "candidate_sha256": candidate_digest(candidates),
                "query_order_sha256": fingerprint(query_ids), "catalog_order_sha256": fingerprint(item_ids)}
    for name, payload in (("manifest.json", manifest), ("query_ids.json", query_ids),
                          ("catalog_item_ids.json", item_ids)):
        path = bundle / name
        if path.exists():
            if read_json(path) != payload:
                raise ValueError(f"{path}: existing bundle metadata does not match")
        else:
            write_json(path, payload)
    path = bundle / "candidates.npy"
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), candidates):
            raise ValueError(f"{path}: existing candidate order differs")
    else:
        auto_cache_array(path, lambda: candidates, lambda a: np.array_equal(a, candidates))
    return manifest


def score_block(path, shape):
    if not path.is_file():
        return None
    try:
        x = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    return x if x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all() else None


def prefix_sources(folder, bundle, cache, name, candidates, report, checkpoint, manifest, output_dir):
    """Return score dirs with proven candidate prefixes, newest format preferred."""
    sources = []
    for depth_dir in sorted(folder.glob("final-depth-*")):
        other = depth_dir / name
        if other != bundle and (other / "manifest.json").is_file() and (other / "candidates.npy").is_file():
            previous = read_json(other / "manifest.json")
            keys = ("experiment_id", "fingerprint", "epoch", "checkpoint_sha256", "test_sha256",
                    "query_order_sha256", "catalog_order_sha256")
            if any(previous.get(k) != manifest.get(k) for k in keys):
                continue
            ids = np.load(other / "candidates.npy", allow_pickle=False)
            depth = previous["depth"]
            width = min(depth, candidates.shape[1])
            if (ids.shape != (len(candidates), depth) or ids.dtype.kind not in "iu"
                    or candidate_digest(ids) != previous.get("candidate_sha256")
                    or not np.array_equal(ids[:, :width], candidates[:, :width])):
                continue
            sources.append((depth, other / "relevance", "manifest"))
        # Historical V6.3/V8.0 used final.json at the depth root and raw shards directly under test-<hash>.
        legacy = depth_dir / "final.json"
        if not legacy.is_file() or not list(other.glob("[0-9]*.npy")):
            continue
        old = read_json(legacy)
        depth = old.get("depth")
        if (type(depth) is not int or old.get("status") not in {"complete", "budget_paused"}
                or old.get("experiment_id") != report["experiment_id"]
                or old.get("candidate_generator") != "V5.1"
                or depth_dir.name != f"final-depth-{depth}"
                or not old.get("checkpoint")
                or resolve(output_dir, old["checkpoint"]).resolve() != checkpoint.resolve()):
            continue
        cached = []
        for path in cache.glob(f"{name}-*.npy"):
            suffix = path.stem.rsplit("-", 1)[-1]
            if suffix.isdigit() and int(suffix) >= depth:
                width = int(suffix)
                rows = np.load(path, mmap_mode="r", allow_pickle=False)
                if rows.shape == (len(candidates), width) and rows.dtype.kind in "iu":
                    cached.append(rows)
        width = min(depth, candidates.shape[1])
        if cached and all(np.array_equal(rows[:, :width], candidates[:, :width]) for rows in cached):
            sources.append((depth, other, "legacy checkpoint path / test hash / shared shortlist"))
    return sorted(sources, key=lambda entry: entry[0], reverse=True)


def fill_scores(bundle, candidates, sources, score_suffix, deadline, *, kind="relevance"):
    folder = bundle / kind
    folder.mkdir(parents=True, exist_ok=True)
    blocks, reused, new = [], 0, 0
    start_time = time.monotonic()
    timing_file = folder / "timing.json"
    timing = read_json(timing_file) if timing_file.is_file() else {"pairs": 0, "seconds": 0.}
    for start in range(0, len(candidates), BLOCK):
        auto_guard(deadline)
        rows = candidates[start:start + BLOCK]
        path = folder / f"{start:06d}.npy"
        complete = score_block(path, rows.shape)
        if complete is not None:
            reused += rows.size
            blocks.append(complete)
            continue
        if path.exists():
            raise ValueError(f"{path}: invalid destination shard; preserve and investigate it")
        width = 0
        prefix = None
        for old_depth, source, _ in sources:
            saved = score_block(source / path.name, (len(rows), old_depth))
            if saved is not None:
                width = min(old_depth, rows.shape[1])
                prefix = saved[:, :width]
                break
        reused += len(rows) * width
        if width < rows.shape[1]:
            began = time.monotonic()
            suffix = score_suffix(start, rows[:, width:])
            timing["pairs"] += suffix.size
            timing["seconds"] += time.monotonic() - began
            new += suffix.size
            complete = np.concatenate((prefix, suffix), axis=1) if prefix is not None else suffix
        else:
            complete = prefix
        blocks.append(auto_cache_array(path, lambda: complete, lambda a: a.shape == rows.shape
                                       and a.dtype == np.float32 and np.isfinite(a).all()))
        write_json(timing_file, timing)
    return np.vstack(blocks), {"reused_pairs": reused, "new_pairs": new, "runtime_seconds": time.monotonic()-start_time,
                               "pairs_per_second": timing["pairs"] / timing["seconds"] if timing["seconds"] else None}


def incremental_scores(bundle, candidates, sources, reviews, products, tokenizer, model, device,
                       bf16, batch_size, deadline, forward):
    def suffix(start, rows):
        return score_pairs(reviews[start:start+len(rows)], rows, products, tokenizer, model,
                           device, bf16, batch_size, deadline, forward=forward)

    return fill_scores(bundle, candidates, sources, suffix, deadline)


def incremental_dense(bundle, cache, test_hash, candidates, records, tokenizer, encoder, device, deadline):
    """Use the same V5.1 cosine shards across rerankers and candidate depths."""
    import torch
    from .bert import bert_batch_vectors
    from .common import settings

    root = cache / "ensemble-dense" / test_hash
    shared = root / candidate_digest(candidates)
    shared.mkdir(parents=True, exist_ok=True)
    path = shared / "candidates.npy"
    if path.exists() and not np.array_equal(np.load(path, allow_pickle=False), candidates):
        raise ValueError(f"{path}: existing dense shortlist differs")
    if not path.exists():
        auto_cache_array(path, lambda: candidates, lambda a: np.array_equal(a, candidates))
    sources = []
    for p in root.glob("*/candidates.npy"):
        ids = np.load(p, mmap_mode="r", allow_pickle=False)
        if ids.ndim != 2 or len(ids) != len(candidates) or ids.dtype.kind not in "iu":
            continue
        width = min(ids.shape[1], candidates.shape[1])
        if p.parent.name == candidate_digest(ids) and np.array_equal(ids[:, :width], candidates[:, :width]):
            sources.append((ids.shape[1], p.parent / "dense", "aligned dense shortlist"))
    sources.sort(key=lambda entry: entry[0], reverse=True)
    vectors = np.load(cache / "catalog.npy", mmap_mode="r", allow_pickle=False)

    def suffix(start, rows):
        texts = [review["text"] for record in records[start:start+len(rows)] for review in record["reviews"]]
        bs = settings.BERT_BATCH_SIZE
        with torch.inference_mode():
            values = np.concatenate([bert_batch_vectors(texts[i:i+bs], tokenizer, encoder, device).cpu().numpy()
                                     for i in range(0, len(texts), bs)])
        pooled = values.reshape(len(rows), 5, -1).mean(axis=1)
        pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        return np.einsum("bd,bkd->bk", pooled, vectors[rows]).astype(np.float32)

    fill_scores(shared, candidates, sources, suffix, deadline, kind="dense")
    fill_scores(bundle, candidates, [(candidates.shape[1], shared / "dense", "shared dense")],
                suffix, deadline, kind="dense")


def load_bundle(bundle):
    manifest = read_json(bundle / "manifest.json")
    if "test_sha256" not in manifest:
        final = read_json(bundle / "final.json")
        subset = manifest.get("subset", "")
        if (final.get("status") != "complete" or not subset.startswith("test-")
                or len(subset) != 21 or not final.get("experiment_id")):
            raise ValueError(f"{bundle}: older score bundle lacks a completed test identity")
        manifest = {**manifest, "test_sha256": subset[5:], "experiment_id": final["experiment_id"]}
    queries = read_json(bundle / "query_ids.json")
    catalog = read_json(bundle / "catalog_item_ids.json")
    ids = np.load(bundle / "candidates.npy", allow_pickle=False)
    shape = (len(queries), manifest["depth"])
    if (ids.shape != shape or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(catalog)
            or len(set(queries)) != len(queries) or len(set(catalog)) != len(catalog)
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
            or candidate_digest(ids) != manifest["candidate_sha256"]
            or fingerprint(queries) != manifest["query_order_sha256"]
            or fingerprint(catalog) != manifest["catalog_order_sha256"]):
        raise ValueError(f"{bundle}: invalid candidate or ID alignment")

    def read(name):
        chunks = []
        for i in range(0, len(ids), BLOCK):
            path = bundle / name / f"{i:06d}.npy"
            chunk = score_block(path, (min(BLOCK, len(ids)-i), shape[1]))
            if chunk is None:
                raise MissingArtifact(str(path))
            chunks.append(chunk)
        return np.vstack(chunks)

    return manifest, queries, catalog, ids, read("relevance"), read("dense")
