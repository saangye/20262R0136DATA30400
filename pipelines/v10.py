"""CPU-only lexical retrieval and rank fusion with transferred V5.1 candidates."""

from contextlib import contextmanager
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
from zipfile import ZipFile

import numpy as np
from tqdm.auto import tqdm

from .common import check_course_counts, check_rankings, load_data, query_text, settings, top_k, validation_split, write_json

RUN = "0db02d8e01e6b453"
CACHE = Path("V6/cache/69397e30f2b3365d")
SPLIT = "product-grouped-42-65da12723c06f9e17362cfed8149b0336a89f231ceeacf6d2621d0d9ad5934d4"
REFERENCE = {10:.40750, 50:.72025, 100:.83875, 200:.92675, 500:.97800}
CUTOFFS = (10,50,100,150,200,500)
WEIGHTS = (100,95,90,85,80,70,60,50,30,0)
CONSTANTS = (10,30,60,100)
FIELDS = ("title", "features", "description", "store")
BLOCK = 64


def sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024**2), b""):
        digest.update(block)
    return digest.hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return sha(stream)


def key(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


@contextmanager
def migration(output, archive):
    """Read a coherent source set. Prefer a fully staged local bundle."""
    needed = (Path(f"V5.1/{RUN}/best.pt"), Path(f"V5.1/{RUN}/report.json"),
              CACHE / "validation-500.npy")
    if all((output / path).is_file() for path in needed):
        yield lambda path: (output / path).open("rb"), [
            p.relative_to(output).as_posix() for p in (output / CACHE).glob("*.npy")
        ], "repository"
    else:
        if archive is None:
            missing = ", ".join(str(output / path) for path in needed if not (output / path).is_file())
            raise FileNotFoundError(f"Missing extracted V10 inputs: {missing}")
        if not archive.is_file():
            raise FileNotFoundError(f"Place migration.zip at {archive} or restore the three staged files: {needed}")
        with ZipFile(archive) as bundle:
            missing = [str(p) for p in needed if f"artifacts/{p}" not in bundle.namelist()]
            if missing:
                raise ValueError(f"Migration archive lacks required artifacts: {missing}")
            yield lambda path: bundle.open(f"artifacts/{path}"), [
                name.removeprefix("artifacts/") for name in bundle.namelist()
                if name.startswith(f"artifacts/{CACHE}/")
            ], "migration.zip"


def checkpoint_provenance(open_file, output, source, report):
    import torch

    relative = Path(f"V5.1/{RUN}/best.pt")
    def inspect(path):
        digest = file_sha(path)
        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (weights.get("fingerprint") != report["fingerprint"] or weights.get("epoch") != report["best_epoch"]
                or not isinstance(weights.get("model"), dict) or not weights["model"]):
            raise ValueError("V5.1 checkpoint fingerprint or epoch disagrees with report")
        return digest
    if source == "repository":
        return inspect(output / relative)
    with NamedTemporaryFile(suffix=".pt") as temporary, open_file(relative) as stream:
        shutil.copyfileobj(stream, temporary)
        temporary.flush()
        return inspect(Path(temporary.name))


def gold_ranks(ids, labels):
    matches = ids == labels[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1)+1, 0)


def metrics(ranks):
    result = {f"Recall@{k}":float(((ranks>0)&(ranks<=k)).mean()) for k in CUTOFFS}
    result["MRR@10"] = float(np.where((ranks>0)&(ranks<=10),1/np.maximum(ranks,1),0).mean())
    return result


def check_inputs(data_dir, output, base, archive, data, valid, split):
    if split != SPLIT or len(valid) != 4000 or settings.SEED != 42:
        raise ValueError("V10 requires the original 4,000-query V5.1 validation split and seed 42")
    hashes = {name:file_sha(data_dir / name) for name in
              ("catalog.json","train_gold.json","category_taxonomy.txt","test_queries.json")}
    with migration(output, archive) as (open_file, cache_files, source):
        with open_file(Path(f"V5.1/{RUN}/report.json")) as stream:
            report = json.load(stream)
        configuration = report["configuration"]
        if (report["status"] != "complete" or report["split_id"] != split
                or report["fingerprint"][:16] != RUN or report["best_epoch"] != 3
                or configuration["seed"] != 42 or configuration["max_tokens"] != 128):
            raise ValueError("Expected the completed V5.1 epoch-3 report on the original split")
        started = time.perf_counter()
        with open_file(CACHE / "validation-500.npy") as stream:
            dense = np.load(stream,allow_pickle=False)
        check_rankings(dense,len(valid),500,len(data["item_ids"]))
        measured = metrics(gold_ranks(dense,data["labels"][valid]))
        dense_seconds = time.perf_counter()-started
        expected = {f"Recall@{k}": value for k,value in REFERENCE.items()}
        expected["MRR@10"] = report["metrics"]["MRR@10"]
        if any(abs(measured[name]-value)>1e-12 or abs(report["metrics"][name]-value)>1e-12
               for name,value in expected.items()):
            raise ValueError(f"V5.1 reference mismatch. Measured {measured}; expected {expected}")
        test_paths = sorted(name for name in cache_files if Path(name).name.startswith("test-"))
        if any(not Path(name).name.startswith(f"test-{hashes['test_queries.json'][:16]}-") for name in test_paths):
            raise ValueError("Transferred test candidate filename does not match the local test file hash")
        candidate_shapes = {}
        expected_rows = {"validation":len(valid),"train":len(data["labels"])-len(valid),"test":len(data["test_ids"])}
        for name in sorted(cache_files):
            path = Path(name)
            subset = path.name.split("-")[0]
            if path.parent != CACHE or subset not in expected_rows or path.suffix != ".npy":
                continue
            width = int(path.stem.rsplit("-",1)[-1])
            with open_file(path) as stream:
                header_version = np.lib.format.read_magic(stream)
                reader = (np.lib.format.read_array_header_1_0 if header_version==(1,0)
                          else np.lib.format.read_array_header_2_0)
                shape,_,dtype = reader(stream)
            if shape != (expected_rows[subset],width) or dtype.kind not in "iu":
                raise ValueError(f"Candidate cache shape or dtype mismatch: {path.name}")
            candidate_shapes[path.name] = list(shape)
        print("V5.1 recalls match. Checking the transferred checkpoint identity.",flush=True)
        checkpoint = checkpoint_provenance(open_file,output,source,report)
    base_files = {path.name:file_sha(path) for path in sorted(base.iterdir())
                  if path.is_file() and path.suffix in {".json",".txt",".safetensors",".bin"}} if base.is_dir() else {}
    info = {"source":source, "source_run":RUN, "source_fingerprint":report["fingerprint"],
            "checkpoint_sha256":checkpoint,"split_id":split,"dataset_sha256":hashes,
            "base_snapshot_name":base.name,"local_base_file_sha256":base_files,
            "dense_candidate_sha256":hashlib.sha256(dense.astype("<i8",copy=False).tobytes()).hexdigest(),
            "validation_query_order_sha256":key([data["train_ids"][i] for i in valid]),
            "catalog_order_sha256":key(data["item_ids"]),
            "available_candidate_files":candidate_shapes,
            "dense_baseline":measured,"dense_cache_load_and_evaluation_seconds":dense_seconds,
            "provenance_limit":"Legacy validation NPY has no ordered-ID manifest. Checked split, candidate structure, "
                               "checkpoint/report identity and exact baseline parity; recorded local byte and order hashes.",
            "dense_cosine":"The migration contains test cosine shards only. Validation uses weighted rank fusion."}
    return dense.astype(np.int32),info


def atomic_npz(path, **arrays):
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        np.savez(temporary,**arrays)
        temporary.replace(path)


def inspect_lexical(path, rows, size, depth):
    with np.load(path,allow_pickle=False) as bundle:
        ids,scores = bundle["ids"],bundle["scores"]
    check_rankings(ids,rows,depth,size)
    if (scores.shape != ids.shape or scores.dtype != np.float64 or not np.isfinite(scores).all()
            or (np.diff(scores,axis=1)>0).any()
            or ((np.diff(scores,axis=1)==0)&(np.diff(ids,axis=1)<0)).any()):
        raise ValueError(f"Invalid lexical score cache: {path}")
    return ids,scores


def lexical(data, queries, root, depth, field_weighted):
    from sklearn.feature_extraction.text import CountVectorizer
    from .bm25 import build_bm25

    name = "title_bm25" if field_weighted else "bm25"
    folder = root / name
    folder.mkdir(exist_ok=True)
    size = len(data["documents"])
    paths = [folder / f"{i:06d}.npz" for i in range(0,len(queries),BLOCK)]
    started = time.perf_counter()
    preexisting = sum(path.is_file() for path in paths)
    indexes = []
    if preexisting != len(paths):
        corpora = ([([parts[0] for parts in data["product_fields"]],3.),
                    ([" ".join(parts[1:]) for parts in data["product_fields"]],1.)]
                   if field_weighted else [(data["documents"],1.)])
        for documents, weight in corpora:
            vectorizer, _, index = build_bm25(documents)
            transform = CountVectorizer(analyzer=lambda tokens:tokens,vocabulary=vectorizer.vocabulary_,dtype=np.float64)
            indexes.append((transform,index,weight))
    parts = []
    for path in tqdm(paths,desc=f"V10 {name} candidate batches",unit="batch"):
        start = int(path.stem)
        block = queries[start:start+BLOCK]
        if not path.is_file():
            scores = np.zeros((len(block),size),dtype=np.float64)
            for vectorizer,index,weight in indexes:
                scores += weight*(vectorizer.transform(block)@index).toarray()
            ids = np.stack([top_k(row,depth) for row in scores]).astype(np.int32)
            atomic_npz(path,ids=ids,scores=np.take_along_axis(scores,ids,axis=1))
        ids,_ = inspect_lexical(path,len(block),size,depth)
        parts.append(ids)
    return np.vstack(parts),{"seconds":time.perf_counter()-started,"reused_batches":preexisting,
                             "peak_process_rss_bytes":rss_bytes(),"files":str(folder)}


def aligned_union(dense, sparse):
    # Sorting IDs brings duplicates together while preserving the rank of each source.
    width = dense.shape[1]
    combined = np.concatenate((dense,sparse),axis=1)
    origins = np.argsort(combined,axis=1,kind="stable")
    ids = np.take_along_axis(combined,origins,axis=1)
    duplicate = ids[:,1:] == ids[:,:-1]
    dense_rank = np.where(origins<width,origins+1,0).astype(np.int16)
    sparse_rank = np.where(origins>=width,origins-width+1,0).astype(np.int16)
    sparse_rank[:,:-1] += np.where(duplicate,sparse_rank[:,1:],0)
    keep = np.ones(ids.shape,dtype=bool)
    keep[:,1:] = ~duplicate
    return ids,dense_rank,sparse_rank,keep


def fuse(union, weight, constant, depth):
    ids,dense,sparse,keep = union
    score = np.where(dense>0,weight/(constant+dense),0.)
    score += np.where(sparse>0,(100-weight)/(constant+sparse),0.)
    score[~keep] = -1
    # Input IDs are sorted, so a stable sort breaks exact fusion ties by catalog index.
    order = np.argsort(-score,axis=1,kind="stable")[:,:depth]
    return np.take_along_axis(ids,order,axis=1)


def complement(dense, sparse, hybrid, rows):
    results = {}
    for depth in (50,100,150,200):
        d,s,h = [(r[rows]>0)&(r[rows]<=depth) for r in (dense,sparse,hybrid)]
        recovered,lost = int((h&~d).sum()),int((d&~h).sum())
        results[str(depth)] = {"both":int((d&s).sum()),"dense_only":int((d&~s).sum()),
                               "bm25_only":int((s&~d).sum()),"neither":int((~d&~s).sum()),
                               "union_oracle_recall":float((d|s).mean()),
                               "hybrid_recovered_vs_dense":recovered,"hybrid_lost_vs_dense":lost,
                               "net_recall_change":(recovered-lost)/len(rows)}
    return results


def compare(dense, lexical_ids, labels, selection, held, root):
    dense_gold = gold_ranks(dense,labels)
    depth = dense.shape[1]
    rows = {"selection":selection,"held_out":held,"full":np.arange(len(labels))}
    records, diagnostics = [], {}
    winners = {}
    def record(method, ranked, seconds, weight=None, constant=None):
        ranks = gold_ranks(ranked,labels)
        result = {"method":method,"dense_weight":weight,"rrf_constant":constant,
                  "seconds":seconds,"peak_process_rss_bytes":rss_bytes(),
                  **{part:metrics(ranks[pick]) for part,pick in rows.items()}}
        records.append(result)
        return result
    def order(entry, part):
        return tuple(entry[part][metric] for metric in ("Recall@100","Recall@150","Recall@200","Recall@10","MRR@10"))

    record("dense",dense,0.)
    for name, sparse in lexical_ids.items():
        record(name,sparse,0.)
        sparse_gold = gold_ranks(sparse,labels)
        method = f"dense_plus_{name}"
        union = aligned_union(dense,sparse)
        best, exploratory, best_ids = None,None,None
        for constant,weight in tqdm([(k,w) for k in CONSTANTS for w in WEIGHTS],desc=f"V10 {method} sweep"):
            start = time.perf_counter()
            ranked = dense if weight==100 else sparse if weight==0 else fuse(union,weight,constant,depth)
            result = record(method,ranked,time.perf_counter()-start,weight,constant)
            if weight in (0,100):
                continue
            if best is None or order(result,"selection") > order(best,"selection"):
                best,best_ids = result,ranked
            if exploratory is None or order(result,"full") > order(exploratory,"full"):
                exploratory = result
        winners[method] = {"selected":best,"exploratory_full_validation":exploratory}
        hybrid_gold = gold_ranks(best_ids,labels)
        diagnostics[method] = {part:complement(dense_gold,sparse_gold,hybrid_gold,pick)
                               for part,pick in rows.items()}
        diagnostics[method]["held_out_replacement"] = {
            str(k):{"hybrid_recall":best["held_out"][f"Recall@{k}"],
                    "dense_200_recall":records[0]["held_out"]["Recall@200"],
                    "recall_delta":best["held_out"][f"Recall@{k}"]-records[0]["held_out"]["Recall@200"],
                    "pair_reduction_fraction":1-k/200,
                    "matches_dense_200_coverage":best["held_out"][f"Recall@{k}"]>=records[0]["held_out"]["Recall@200"]}
            for k in (100,150)}
        atomic_npz(root/f"{method}_selected.npz",candidates=best_ids)
    preferred = max(winners,key=lambda method:order(winners[method]["selected"],"selection"))
    return records,winners,diagnostics,preferred


def run_v10(data_dir, output, mode, base, archive=None):
    if mode not in {"SMOKE","PREFLIGHT","EXPERIMENT"}:
        raise ValueError("V10 supports SMOKE, PREFLIGHT or EXPERIMENT")
    if mode == "SMOKE":
        dense = np.array([[3,2,1],[2,0,1]])
        sparse = np.array([[1,3,0],[1,2,3]])
        ranked = fuse(aligned_union(dense,sparse),50,10,3)
        np.testing.assert_array_equal(ranked,[[3,1,2],[2,1,0]])
        return {"experiment_id":"V10","status":"smoke_passed"}
    if tuple(settings.FIELDS) != FIELDS:
        raise ValueError("V10 requires title, features, description and store in that order")
    begin = time.perf_counter()
    print("V10 is reading local course data and checking the transferred cache.",flush=True)
    data = load_data(data_dir,include_product_fields=True)
    check_course_counts(data["stats"])
    _,valid,split = validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    archive = Path(archive).expanduser() if archive is not None else None
    dense,provenance = check_inputs(data_dir,output,Path(base).expanduser(),archive,data,valid,split)
    result = {"experiment_id":"V10","status":"preflight_passed","artifact_checks":provenance,
              "preflight_seconds":time.perf_counter()-begin}
    if mode == "PREFLIGHT":
        return result
    from .bm25 import tokenize

    configuration = {"implementation":file_sha(Path(__file__)),"bm25_source":file_sha(Path(__file__).with_name("bm25.py")),
                     "k1":settings.K1,"b":settings.B,"epsilon":settings.EPSILON,"title_weight":3,
                     "numpy":np.__version__,"scikit_learn":version("scikit-learn"),
                     "other_fields_weight":1,"depth":500,"seed":42,"rrf_constants":CONSTANTS,
                     "dense_weights":WEIGHTS,"batch":BLOCK}
    identity = {"source":{k:provenance[k] for k in
                    ("split_id","dataset_sha256","checkpoint_sha256","dense_candidate_sha256")},
                "configuration":configuration}
    root = output/"V10"/key(identity)[:16]
    root.mkdir(parents=True,exist_ok=True)
    labels = data["labels"][valid]
    selection,held,inner = validation_split(labels,data["item_ids"],
                                            [data["train_ids"][i] for i in valid],fraction=.5)
    atomic_npz(root/"alignment.npz",query_ids=np.asarray([data["train_ids"][i] for i in valid]),
               catalog_item_ids=np.asarray(data["item_ids"]),validation_rows=valid,selection=selection,held_out=held)
    tokenized = [tokenize(query_text(data["train"][i])) for i in valid]
    lexical_ids,lexical_stats = {},{}
    for name, weighted in (("bm25",False),("title_bm25",True)):
        lexical_ids[name],lexical_stats[name] = lexical(data,tokenized,root,500,weighted)
    records,winners,analysis,preferred = compare(dense,lexical_ids,labels,selection,held,root)
    for row in records:
        if row["method"] == "dense":
            row["seconds"] = provenance["dense_cache_load_and_evaluation_seconds"]
        elif row["method"] in lexical_stats:
            row["seconds"] = lexical_stats[row["method"]]["seconds"]
    report = {**result,"status":"complete","configuration":configuration,"fingerprint":key(identity),
              "selection_split_id":inner,"selection_queries":len(selection),"held_out_queries":len(held),
              "report_path":str(root/"report.json"),"lexical_cache":lexical_stats,
              "preferred_hybrid":preferred,"winners":winners,"metrics_table":records,
              "complementarity":analysis,"runtime_seconds":time.perf_counter()-begin,
              "peak_process_rss_bytes":rss_bytes()}
    write_json(root/"report.json",report)
    return report
