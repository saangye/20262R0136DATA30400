"""Portable V21 input audit, CUDA scoring, and verified archive transfer."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from pipelines.common import configure, load_data, validation_split, top_k, write_json
CACHE = Path("V6/cache/69397e30f2b3365d")

OUT=Path("artifacts/V21")
BERT=Path("artifacts/models/bert-base-uncased-26c976d")
ELECTRA=Path("artifacts/models/electra-base-discriminator-1ae76a9")
RETRIEVER=Path("artifacts/V5.1/0db02d8e01e6b453")
CROSS={"V6.3":Path("artifacts/V6.3/69c6632b070bd37c"),"V8.0":Path("artifacts/V8.0/ee9ea5647157b721")}
EMBED=Path("artifacts")/CACHE/"catalog.npy"
EXPECTED_CROSS_SHA={
    "V6.3":"a17d3ba0c7af947a7ff31170c7567c58b198f4f3e2f67d768d38910ea53e23d0",
    "V8.0":"7705e770b6662dd2676d7062b76d9b27b30ebce7a499f2a855c6afb40b593a2e",
}
DATA=("catalog.json","train_gold.json","test_queries.json","category_taxonomy.txt")


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def key(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def inputs():
    paths=[EMBED,RETRIEVER/"best.pt",RETRIEVER/"report.json"]
    for folder in CROSS.values():
        paths.extend((folder/"report.json",folder/"cross/best.pt"))
    for folder,weights in ((BERT,"model.safetensors"),(ELECTRA,"pytorch_model.bin")):
        paths.extend(folder/n for n in ("config.json","tokenizer.json","tokenizer_config.json","vocab.txt",weights))
    return paths


def manifest():
    return {str(p):{"bytes":p.stat().st_size,"sha256":file_sha(p)} if p.is_file() else None for p in inputs()}


def dataset():
    configure(dict(FIELDS=("title","features","description","store"),SEED=42,TOP_K=10,
                   BERT_MAX_LENGTH=128,BERT_BATCH_SIZE=64,BATCH_SIZE=64))
    return load_data(Path("."),include_product_fields=True)


def proxy(data,count=2000):
    from tools.v13_memory import clean

    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    counts={}
    for row in data["train"]:
        for review in row["reviews"]:
            t=clean(review["text"])
            counts[t]=counts.get(t,0)+1
    grouped={}
    for i in val:
        p=int(data["labels"][i])
        grouped.setdefault(p,[]).append(int(i))
    eligible=[group[0] for group in grouped.values() if len(group)==1 and
              all(clean(r["text"]) and counts[clean(r["text"])]==1 for r in data["train"][group[0]]["reviews"])]
    if len(eligible)<count:
        raise ValueError(f"Only {len(eligible)} eligible validation products")
    rng=np.random.default_rng(42)
    rows=[]
    for j,i in enumerate(rng.permutation(eligible)[:count]):
        # Preserve review order after assigning the query subset.
        q=sorted(rng.choice(5,3,replace=False).tolist())
        rows.append({"row":int(i),"query_id":data["train_ids"][i],"gold":int(data["labels"][i]),
                     "query_reviews":q,"reference_reviews":[k for k in range(5) if k not in q],
                     "partition":"selection" if j<count//2 else "holdout"})
    assert len({p["gold"] for p in rows})==count
    return {"split":split,"rows":rows,"catalog_ids":data["item_ids"],"seed":42,
            "references":"Same scores for both conditions. Unseen masks only the designated gold reference.",
            "exposure":"Original product-disjoint validation. V17/V15 supervised layers have seen these products and are excluded from the proxy baseline."}


def pack(path,files,kind):
    if path.exists(): raise FileExistsError(path)
    missing=[str(p) for p in files.values() if not p.is_file()]
    if missing: raise FileNotFoundError(", ".join(missing))
    path.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(path,"x",compression=ZIP_DEFLATED,compresslevel=1) as z:
        checks={}
        for logical,local in files.items():
            checks[logical]=file_sha(local)
            z.write(local,logical)
        z.writestr("checksums.json",json.dumps({"kind":kind,"files":checks}))


def unpack(path,destination,kind):
    with ZipFile(path) as z, TemporaryDirectory(dir=destination.parent) as temp:
        checks=json.loads(z.read("checksums.json"))
        names=checks["files"]
        if checks["kind"]!=kind or sorted(z.namelist())!=sorted([*names,"checksums.json"]):
            raise ValueError("Archive manifest differs")
        for name,digest in names.items():
            p=Path(name)
            allowed=(p in inputs()) if kind=="inputs" else (
                len(p.parts)==1 and (p.name in {"proxy.json","inference.json","execution.log","summary.json"} or
                                      p.match("shard-*.npz")))
            if p.is_absolute() or ".." in p.parts or not allowed:
                raise ValueError("Unexpected archive path")
            out=Path(temp)/p
            out.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,out.open("wb") as dst: shutil.copyfileobj(src,dst)
            if file_sha(out)!=digest: raise ValueError(f"Checksum mismatch: {p}")
            target=destination/p
            if target.exists() and file_sha(target)!=digest: raise FileExistsError(target)
        for name in names:
            target=destination/name
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                (Path(temp)/name).replace(target)
        if kind=="results": write_json(destination/"checksums.json",checks)


def verify_shard(path,n,size):
    from pipelines.common import check_rankings
    with np.load(path,allow_pickle=False) as s:
        ids=s["ids"]
        check_rankings(ids,n,500,size)
        for name,shape in (("dense",(n,500)),("V6.3",(n,200)),("V8.0",(n,200))):
            if s[name].shape!=shape or s[name].dtype!=np.float32 or not np.isfinite(s[name]).all():
                raise ValueError(f"Invalid {name} in {path}")
        if (np.diff(s["dense"],axis=1)>1e-6).any(): raise ValueError("Dense scores are unordered")


def infer(smoke,batch):
    from pipelines.v10 import atomic_npz

    import torch
    from transformers import __version__ as transformers_version
    from pipelines.bert import encode_bert
    from pipelines.semantic_reviews import prepare_sentences, split_reviews, SemanticForward
    from pipelines.v62 import score_pairs
    from pipelines.v63 import frozen_encoder, semantic_products, load_cross
    from pipelines.v6 import load_reranker
    from pipelines.v8 import load_electra, verify_tokenizer, OFFICIAL_WEIGHTS_SHA256

    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required")
    files=manifest()
    missing=[p for p,m in files.items() if m is None]
    if missing: raise FileNotFoundError(", ".join(missing))
    for name,folder in CROSS.items():
        if files[str(folder/"cross/best.pt")]["sha256"]!=EXPECTED_CROSS_SHA[name]:
            raise ValueError(f"{name} weights do not match the archived depth-200 FINAL fingerprint")
    if files[str(ELECTRA/"pytorch_model.bin")]["sha256"]!=OFFICIAL_WEIGHTS_SHA256:
        raise ValueError("Unexpected ELECTRA weights")
    data=dataset()
    p=proxy(data)
    if smoke: p["rows"]=p["rows"][:8]
    metadata={"inputs":files,"data":{n:file_sha(Path(n)) for n in DATA},"proxy":key(p),
              "torch":str(torch.__version__),"transformers":transformers_version,
              "bf16":torch.cuda.is_bf16_supported(),"gpu":torch.cuda.get_device_name(),
              "batch":batch,"depths":[500,200],"shard_rows":32,"source":file_sha(Path(__file__)),"smoke":smoke}
    work=OUT/("gpu-smoke" if smoke else "gpu")
    work.mkdir(parents=True,exist_ok=True)
    log=work/"execution.log"
    def emit(message):
        print(message,flush=True)
        with log.open("a") as f: f.write(message+"\n")
    for name,obj in (("inference.json",metadata),("proxy.json",p)):
        dest=work/name
        if dest.exists() and json.loads(dest.read_text())!=obj:
            raise ValueError(f"Existing {dest} is incompatible")
        write_json(dest,obj)
    dev=torch.device("cuda")
    vr=np.load(EMBED,mmap_mode="r",allow_pickle=False)
    if vr.shape!=(len(data["item_ids"]),768) or vr.dtype!=np.float32 or not np.isfinite(vr).all(): raise ValueError("Catalog vector shape differs")
    source=json.loads((RETRIEVER/"report.json").read_text())
    reports={n:json.loads((f/"report.json").read_text()) for n,f in CROSS.items()}
    if any(r["split_id"]!=p["split"] for r in [source,*reports.values()]): raise ValueError("Split mismatch")
    if source["best_epoch"]!=3 or reports["V6.3"]["best_epoch"]!=2 or reports["V8.0"]["best_epoch"]!=1:
        raise ValueError("Unexpected checkpoint epoch")
    if reports["V6.3"]["v7"]["selection"]["generator"]!="V5.1":
        raise ValueError("V6.3 expects different candidates")
    pending=[]
    for j in range(0,len(p["rows"]),32):
        dest=work/f"shard-{j:05d}.npz"
        count=min(32,len(p["rows"])-j)
        if dest.exists(): verify_shard(dest,count,len(vr))
        else: pending.append((j,dest))
    if pending:
        bt,encoder=frozen_encoder(BERT,RETRIEVER/"best.pt",source,dev)
        products=semantic_products(EMBED.parent,bt,encoder,data,dev)
        t1,m1=load_reranker(BERT,dev)
        t2,m2=load_electra(ELECTRA,dev)
        verify_tokenizer(bt,t2)
        for name,model in (("V6.3",m1),("V8.0",m2)):
            load_cross(CROSS[name]/"cross",reports[name],model)
        catalog=torch.tensor(vr,device=dev).T
        forward=SemanticForward(.25)
        for j,dest in pending:
            tick=time.monotonic()
            rows=[{"reviews":[data["train"][r["row"]]["reviews"][i] for i in r["query_reviews"]]}
                  for r in p["rows"][j:j+32]]
            q=encode_bert([r["text"] for row in rows for r in row["reviews"]],bt,encoder,dev,"Three-review embeddings")
            q=q.reshape(len(rows),3,-1).mean(1)
            q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
            with torch.inference_mode(): cosine=(torch.as_tensor(q,device=dev)@catalog).cpu().numpy()
            ids=np.stack([top_k(s,500) for s in cosine]).astype("i4")
            semantic=prepare_sentences(work/"sentences"/f"{j:05d}",split_reviews(rows),bt,encoder,dev,float("inf"))
            result={}
            if smoke:
                for n,t,m in (("V6.3",t1,m1),("V8.0",t2,m2)):
                    for b in sorted({max(1,batch//2),batch}):
                        torch.cuda.reset_peak_memory_stats()
                        t0=time.monotonic()
                        sample=ids[:2,:64]
                        score_pairs(semantic,sample,products,t,m,dev,metadata["bf16"],b,float("inf"),forward=forward)
                        emit(f"{n} batch={b} pairs/s={sample.size/(time.monotonic()-t0):.1f} peak_bytes={torch.cuda.max_memory_allocated()}")
            for name,t,m in (("V6.3",t1,m1),("V8.0",t2,m2)):
                result[name]=score_pairs(semantic,ids[:,:200],products,t,m,dev,metadata["bf16"],batch,float("inf"),forward=forward)
            atomic_npz(dest,ids=ids,dense=np.take_along_axis(cosine,ids,axis=1).astype("f"),**result)
            verify_shard(dest,len(rows),len(vr))
            emit(f"shard {j} complete in {time.monotonic()-tick:.1f}s")
    gold=np.array([r["gold"] for r in p["rows"]])
    ids=np.concatenate([np.load(work/f"shard-{j:05d}.npz")["ids"] for j in range(0,len(gold),32)])
    write_json(work/"summary.json",{"queries":len(gold),"candidate_recall":{str(k):float((ids[:,:k]==gold[:,None]).any(1).mean())
                for k in (50,100,200,500)},"gpu":metadata["gpu"]})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","pack-input","unpack-input","smoke","infer","export","import"))
    parser.add_argument("archive",nargs="?",type=Path)
    parser.add_argument("--batch",type=int,default=32)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="prepare":
        p=proxy(dataset()); p["dataset_sha256"]={n:file_sha(Path(n)) for n in DATA}
        write_json(OUT/"proxy.json",p)
        files=manifest()
        write_json(OUT/"transfer-input.json",files)
        print(f"{len(p['rows'])} proxy queries; {sum(v is None for v in files.values())} missing manual files")
    elif args.action=="pack-input":
        pack(args.archive,{str(p):p for p in inputs()},"inputs")
    elif args.action=="unpack-input":
        unpack(args.archive,Path("."),"inputs")
    elif args.action=="import":
        unpack(args.archive,OUT/"imported","results")
    elif args.action=="export":
        root=OUT/"gpu"
        p=json.loads((root/"proxy.json").read_text())
        shards=[]
        for j in range(0,len(p["rows"]),32):
            path=root/f"shard-{j:05d}.npz"
            verify_shard(path,min(32,len(p["rows"])-j),len(p["catalog_ids"]))
            shards.append(path)
        files=shards+[root/n for n in ("proxy.json","inference.json","summary.json","execution.log")]
        pack(args.archive,{p.name:p for p in files},"results")
    else:
        infer(args.action=="smoke",args.batch)


if __name__=="__main__":
    main()
