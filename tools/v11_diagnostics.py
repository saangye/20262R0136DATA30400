"""Targeted held-out audit using V11 feature caches only."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from pipelines.common import configure, load_data, validation_split, write_json
from pipelines.ensemble_submit import rank_predictions, ranks
from pipelines import v11


def audit(data_dir, artifacts, root):
    start = time.monotonic()
    configure({"FIELDS":v11.eda.FIELDS,"SEED":42,"TOP_K":10})
    report=json.loads((root/"report.json").read_text())
    trial=report["selected"][0]
    depth,kind,family,weight=(trial[k] for k in ("depth","kind","family","weight"))
    data=load_data(data_dir)
    _,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    ids,scores,cfg=v11.sources(data_dir,artifacts,data,val,split,False)
    if (v11.key_digest(ids)!=report["identity"]["candidates"] or
            any(v11.key_digest(a)!=report["identity"]["validation_scores"][m] for m,a in scores.items())):
        raise ValueError("Validation cache identity differs")
    gold=data["labels"][val]
    del data
    names=json.loads((root/"validation/features.json").read_text())
    x,base,names=v11.design(root/"validation",names,ids,scores,cfg,depth,family)
    select,hold=np.array_split(np.random.default_rng(42).permutation(len(ids)),2)
    reference=rank_predictions(ids,scores,cfg)[hold]
    ids=ids[:,:depth]
    y=(ids==gold[:,None]).astype("i1")
    xt,xh=x[select],x[hold]
    del x
    yh=y[hold].astype(bool)
    model=v11.fit(xt,y[select],kind)
    score=v11.predict(model,xh)
    pred=v11.blend(ids[hold],score,base[hold],weight)
    with np.load(root/f"held-{depth}-{family}-{kind}-{weight}.npz") as saved:
        if not np.array_equal(hold,saved["rows"]) or not np.array_equal(pred,saved["candidates"]):
            raise ValueError("Selection-only refit did not reproduce held-out predictions")
    final_scores=weight/(20+ranks(score))+(1-weight)/(20+base[hold])
    final_rank=ranks(final_scores)
    present=yh.any(1)
    gold_rank=np.where(present,(final_rank*yh).sum(1),0)
    ranking_miss=present & (gold_rank>10)
    miss_rows,gold_cols=np.where(yh & ranking_miss[:,None])
    wrong=np.argsort(final_rank[ranking_miss],axis=1)[:,:10]
    missed=xh[miss_rows,gold_cols]
    negatives=xh[np.flatnonzero(ranking_miss)[:,None],wrong].reshape(-1,len(names))
    def group(name):
        if name.startswith("D_review_stat_"): return "query_metadata"
        if name.startswith("D_"): return "candidate_temporal"
        if name.startswith(("C_model","C_numeric","C_brand")): return "attributes"
        if name.startswith("C_"): return "lexical"
        if name.startswith("E_"): return "category"
        return "neural"
    groups=np.array([group(n) for n in names])
    imp={}
    for j,name in enumerate(names):
        def summary(a):
            a=a[np.isfinite(a)]
            return {"n":len(a),"mean":float(a.mean()) if len(a) else None}
        imp[name]={"gain":float(model.booster_.feature_importance("gain")[j]),
                   "splits":int(model.booster_.feature_importance("split")[j]),
                   "missed_gold":summary(missed[:,j]),"incorrect_top10":summary(negatives[:,j]),
                   "group":groups[j]}
    results={"held_out":v11.paired(pred,gold[hold],reference),"retrieval_misses":int((~present).sum()),
             "ranking_misses":int(ranking_miss.sum()),
             "gold_ranks":{"missing":int((~present).sum()),**{f"{lo}-{hi}":int(((gold_rank>=lo)&(gold_rank<=hi)).sum())
                    for lo,hi in ((1,1),(2,5),(6,10),(11,15),(16,20),(21,50),(51,100),(101,200))}},
             "importance":imp,"permutation":{},"ablations":{}}
    for label in sorted(set(groups)):
        cols=np.flatnonzero(groups==label)
        values=[]
        for seed in (42,43,44):
            shuffled=xh.copy()
            order=np.random.default_rng(seed).permutation(len(hold))
            shuffled[:,:,cols]=xh[order][:,:,cols]
            ranked=v11.blend(ids[hold],v11.predict(model,shuffled),base[hold],weight)
            values.append(v11.paired(ranked,gold[hold],pred))
            del shuffled
        results["permutation"][label]=values
        print("Permutation",label,flush=True)
    for label,removed in (("query_metadata",["query_metadata"]),
                          ("all_metadata",["query_metadata","candidate_temporal"])):
        keep=~np.isin(groups,removed)
        smaller=v11.fit(xt[:,:,keep],y[select],kind)
        ranked=v11.blend(ids[hold],v11.predict(smaller,xh[:,:,keep]),base[hold],weight)
        results["ablations"][label]=v11.paired(ranked,gold[hold],pred)
    results["seconds"]=time.monotonic()-start
    output=root/"diagnostics"/("held-out-"+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]+".json")
    write_json(output,results)
    print(output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    audit(Path("."),Path("artifacts"),args.run)
