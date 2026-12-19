"""Audit the frozen V22 ranker on unused original five-review products."""
import json
from pathlib import Path
import time

import numpy as np
from joblib import load
from lightgbm import Booster
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.common import validation_split, write_json
from pipelines.ensemble_submit import ranks
from pipelines.v10 import CACHE
from tools.v13_memory import clean
from tools.v16_metadata_memory import index_profiles,measurements
from tools.v19_matching import V15,V17,base_scores
from tools.v21_cpu import corrections,identifiers,rank_score,score
from tools.v22_recovery import ART,V21,dataset,fusion,masked_matrix,protect


def main(out):
    start=time.monotonic()
    data=dataset()
    tr,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    _,cross,_=v11.sources(Path("."),ART,data,val,split,False)
    with np.load(ART/"V21/imported/shard-00000.npz") as z:
        assert z["ids"].shape[1]==500
    proxy=json.loads((ART/"V21/imported/proxy.json").read_text())
    excluded={r["gold"] for r in proxy["rows"]}
    _,hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)
    keep=np.array([p not in excluded for p in data["labels"][val[hold]]])
    original=val[hold[keep]]
    gold=data["labels"][original]
    ids=np.load(ART/CACHE/"validation-500.npy",mmap_mode="r")[hold[keep]]
    with np.load(V17/"held-D.npz") as s: baseline=s["candidates"][keep]
    with np.load(V15/"validation-R_top10.npz") as s: raw=s["held_out"][keep]
    report21=json.loads((V21/"report.json").read_text())
    param=report21["match_selection"][report21["selected_match"]]
    rows=[data["train"][i]["reviews"] for i in original]
    blocked={clean(r["text"]) for row in rows for r in row}
    refs=np.full((len(data["item_ids"]),5,5),np.nan,dtype="f")
    for p,rs in index_profiles(data,tr).items():
        allowed=[r for r in rs if clean(r["text"]) not in blocked]
        if len(allowed)>=5: refs[p]=measurements(allowed[:5])
    matcher,cols=load(V21/"matcher.joblib")
    p=score(ids,np.stack([measurements(r) for r in rows]),refs,matcher,cols,True)
    b17=base_scores(ids,baseline,raw)
    outer=(baseline[:,9,None]==ids[:,200:]).any(1)
    b17[:,200:]=-100
    for i in np.flatnonzero(outer): b17[i,ids[i]==baseline[i,9]]=-np.log(10)
    v21c=protect(ids,identifiers(corrections(b17,p,param["center"],param["alpha"],param["adaptive"]),ids),baseline)
    a,z=[cross[n][hold[keep]] for n in ("V6.3","V8.0")]
    # No aligned five-review validation cosine scores are available. Missing
    # inputs follow the fitted tree default routes in this separate stress test.
    dense=np.full(ids.shape,np.nan,dtype="f")
    b=rank_score(ids,dense,a,z)
    x=masked_matrix(b,p,dense,a,z)
    model=Booster(model_file=str(out/"missing-aware.txt"))
    pred=model.predict(x.reshape(-1,x.shape[-1]),num_threads=1).reshape(ids.shape)
    anchor=base_scores(ids,v21c,raw)
    report=json.loads((out/"report.json").read_text())
    r={"queries":len(ids),"baseline_v21c":v11.measures(v21c,gold),"V22-B":v11.paired(identifiers(pred,ids),gold,v21c),
       **{"V22-C-"+m:v11.paired(fusion(ids,anchor,pred,w,m),gold,v21c) for m,w in report["validation"]["selected"]},
       "note":"All five-review validation cosines are treated as missing. Test cosines are present through rank 200.",
       "seconds":time.monotonic()-start}
    write_json(out/"five-review-stress.json",r)
    print(out/"five-review-stress.json")


if __name__=="__main__":
    import sys
    with threadpool_limits(limits=1):
        main(Path(sys.argv[1]))
