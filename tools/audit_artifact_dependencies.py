"""Read-only SageMaker artifact inventory. Reads run metadata and file stats only."""

import argparse
import json
import os
from pathlib import Path
import shutil
import stat


V63 = "V6.3/69c6632b070bd37c"
V51 = "V5.1/0db02d8e01e6b453"
V8 = "V8.0/ee9ea5647157b721"
MINING = "hard_negative_mining/45536f0bddd5411a"
TARGETS = (f"{V63}/V7", "V6.4", "V6.5", "auto", "V6.2", "V2", "v2_lr_5e-6", "V3")
CORE = (
    "experiment_registry.json", "V5.1/latest.json", f"{V51}/best.pt", f"{V51}/report.json",
    f"{V63}/report.json", f"{V63}/cross/best.pt", f"{V63}/cross/resume.pt",
    f"{V63}/sentences/train", f"{V63}/sentences/validation",
    f"{V8}/report.json", f"{V8}/cross/best.pt", f"{MINING}/manifest.json", "diagnostics",
    "models/bert-base-uncased-26c976d", "models/electra-base-discriminator-1ae76a9",
)
REPORT_NAMES = {"report.json", "reports.json", "latest.json", "manifest.json",
                "experiment_registry.json", "final.json", "progress.json", "timing.json"}


def read_report(path):
    try:
        obj = json.loads(path.read_text())
        return obj if isinstance(obj, dict) else {}
    except (ValueError, OSError):
        return {}


def contains(ancestor, child):
    return child == ancestor or ancestor in child.parents


def walk(folder):
    if not folder.is_dir() or folder.is_symlink():
        return
    for directory, subdirs, files in os.walk(folder, followlinks=False):
        base = Path(directory)
        for name in subdirs + files:
            p = base / name
            try:
                info = p.lstat()
            except OSError:
                continue
            if not stat.S_ISDIR(info.st_mode):
                yield p, info


def targets(path, root):
    return [name for name in TARGETS if contains(root / name, path)]


def reported_paths(obj, root):
    """Yield only references to the listed cleanup paths. Never echo arbitrary metadata."""
    if isinstance(obj, dict):
        for value in obj.values():
            yield from reported_paths(value, root)
    elif isinstance(obj, list):
        for value in obj:
            yield from reported_paths(value, root)
    elif isinstance(obj, str) and "/" in obj and "\n" not in obj and len(obj) < 1000:
        parts = Path(obj).parts
        if "artifacts" in parts:
            path = root.joinpath(*parts[parts.index("artifacts") + 1:])
        elif Path(obj).is_absolute():
            path = Path(obj)
        else:
            return
        for name in targets(path, root):
            yield name


def preserve_evidence(relative):
    if relative.suffix in {".json", ".md", ".csv", ".txt", ".yaml", ".yml"}:
        return True
    # Keep score and rank arrays for reading existing validation results on CPU.
    return relative.suffix == ".npy" and any(
        part == "validation" or part.startswith(("validation-", "proxy-epoch-", "full-epoch-"))
        for part in relative.parts
    )


def directory_stats(path):
    allocated = evidence = potential = model_files = cache_files = link_count = 0
    seen = set()
    for file, info in walk(path):
        if stat.S_ISLNK(info.st_mode):
            link_count += 1
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        inode = (info.st_dev, info.st_ino)
        if inode in seen:
            continue
        seen.add(inode)
        size = info.st_blocks * 512
        allocated += size
        if preserve_evidence(file.relative_to(path)):
            evidence += size
        elif info.st_nlink == 1 and file.suffix in {".pt", ".safetensors", ".npy", ".npz"}:
            potential += size
        model_files += file.suffix in {".pt", ".safetensors"}
        cache_files += file.suffix in {".npy", ".npz"}
    return {"exists": path.exists(), "is_symlink": path.is_symlink(), "allocated_bytes": allocated,
            "evidence_bytes": evidence, "candidate_binary_bytes_excluding_hardlinks": potential,
            "model_files": model_files, "array_files": cache_files, "symlinks": link_count}


def score_shards(parent, report, subset, expected):
    epoch = report.get("best_epoch")
    if type(epoch) is not int:
        return {"report_has_selected_epoch": False, "found": 0, "expected": expected}
    path = parent / "cross" / f"{subset}-epoch-{epoch}"
    present = sum((path / f"{offset:06d}.npy").is_file() for offset in range(0, 32 * expected, 32))
    return {"directory": str(path), "found": present, "expected": expected}


def audit(root):
    root = root.resolve(strict=True)
    v63 = read_report(root / V63 / "report.json")
    v8 = read_report(root / V8 / "report.json")
    v7 = v63.get("v7", {}).get("selection", {}).get("generator")
    completed = v63.get("status") == "complete"
    references, inbound_links = set(), set()
    for file, info in walk(root):
        if stat.S_ISLNK(info.st_mode):
            try:
                destination = file.resolve()
            except (RuntimeError, OSError):
                continue
            for name in targets(destination, root):
                if not contains(root / name, file):
                    inbound_links.add((name, str(file.relative_to(root))))
        elif file.name in REPORT_NAMES:
            for name in reported_paths(read_report(file), root):
                if not contains(root / name, file):
                    references.add((name, str(file.relative_to(root))))
    classifications = {
        TARGETS[0]: "SAFE" if completed and v7 == "V5.1" else "REQUIRED" if v7 == "V7" else "UNVERIFIED",
        "V6.4": "SAFE", "V6.5": "CONDITIONAL", "auto": "CONDITIONAL",
        "V6.2": "CONDITIONAL", "V2": "CONDITIONAL", "v2_lr_5e-6": "UNVERIFIED", "V3": "CONDITIONAL",
    }
    for name, _ in inbound_links:
        if classifications[name] == "SAFE":
            classifications[name] = "CONDITIONAL"
    result = {}
    for name in TARGETS:
        result[name] = {**directory_stats(root / name), "classification": classifications[name],
                        "external_report_mentions": sorted(p for target, p in references if target == name),
                        "inbound_symlinks": sorted(p for target, p in inbound_links if target == name)}
        if result[name]["is_symlink"]:
            result[name]["classification"] = "UNVERIFIED"
    retrieval = v63.get("artifacts", {}).get("retrieval_cache")
    cache = None
    if isinstance(retrieval, str) and "artifacts" in Path(retrieval).parts:
        parts = Path(retrieval).parts
        cache = root.joinpath(*parts[parts.index("artifacts") + 1:])
    free = shutil.disk_usage(root).free
    return {
        "free_bytes": free, "free_GiB": round(free / 1024**3, 2),
        "V6.3_complete": completed, "V6.3_selected_generator": v7 if v7 in {"V5.1", "V7"} else None,
        "V6.3_and_V8.0_split_ids_match": bool(v63.get("split_id") and v63.get("split_id") == v8.get("split_id")),
        "cleanup_candidates": result, "core_paths_exist": {p: (root / p).exists() for p in CORE},
        "shared_v51_cache": ({"path": str(cache), "catalog.npy": (cache / "catalog.npy").is_file(),
                              "validation_shortlists": sorted(p.name for p in cache.glob("validation-*.npy"))}
                             if cache else None),
        "score_shards": {"V6.3_proxy": score_shards(root / V63, v63, "proxy", 8),
                         "V6.3_full": score_shards(root / V63, v63, "full", 125),
                         "V8.0_full": score_shards(root / V8, v8, "full", 125)},
        "scope": "SAFE refers to the active pipeline chain, with evidence retained; mentions can be historical."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    print(json.dumps(audit(args.artifacts.resolve(strict=True)), indent=2))
