"""Separate review-disjoint metadata-memory stress test."""
import json
from pathlib import Path
import time

import numpy as np

from pipelines import v11
from pipelines.bm25 import build_bm25
from pipelines.common import configure, load_data, validation_split, write_json
from pipelines.v10 import key
from tools.v13_memory import clean


def run():
    start=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42,TOP_K=10,K1=1.5,B=.75,EPSILON=.25))
    data=load_data(Path("."))
    train,_,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    rng=np.random.default_rng(42)
    sample=rng.permutation(train)[:1000]
    frequency={}
    for i in train:
        for r in data["train"][i]["reviews"]:
            t=clean(r["text"])
            frequency[t]=frequency.get(t,0)+1
    pairs=[]
    for i in sample:
        reviews=[r for r in data["train"][i]["reviews"] if clean(r["text"]) and frequency[clean(r["text"])]==1]
        if len(reviews)==5:
            shuffled=[reviews[j] for j in rng.permutation(5)]
            pairs.append((int(data["labels"][i]),shuffled[:3],shuffled[3:]))
    assert len({p for p,_,_ in pairs})==len(pairs)
    del data
    order=rng.permutation(len(pairs))
    select,hold=np.array_split(order,2)
    withheld=np.zeros(len(pairs),bool)
    for part in (select,hold):
        withheld[part[:len(part)//2]]=True
    gallery=order[~withheld[order]]
    # The two modalities score the identical gallery and query reviews.
    vec,_,index=build_bm25([" ".join(r["text"] for r in pairs[i][1]) for i in gallery])
    queries=[" ".join(r["text"] for r in row[2]) for row in pairs]
    lexical=(vec.transform(queries)@index).toarray()
    lex_rank=np.argsort(np.argsort(-lexical,axis=1,kind="stable"),axis=1)+1
    fields=[1,7,10,13]
    ref=np.stack([v11.review_stats({"reviews":pairs[i][1]})[fields] for i in gallery])
    query=np.stack([v11.review_stats({"reviews":row[2]})[fields] for row in pairs])
    # Variance scaling from eligible selection-side profiles only.
    source=np.isin(gallery,select)
    transformed=lambda a:np.column_stack((a[:,:3],np.log1p(a[:,3])))
    ref,query=transformed(ref),transformed(query)
    scale=np.maximum(np.nanstd(ref[source],axis=0),.05)
    dist=abs(query[:,None,:]-ref[None,:,:])/scale
    observed=np.isfinite(dist)
    cost=np.divide(np.nansum(np.minimum(dist,5),axis=2),observed.sum(2),
                   out=np.full(dist.shape[:2],np.inf),where=observed.sum(2)>0)
    meta_rank=np.argsort(np.argsort(cost,axis=1,kind="stable"),axis=1)+1
    def top(w):
        return gallery[np.argsort(-(1-w)/(20+lex_rank)-w/(20+meta_rank),axis=1,kind="stable")[:,:10]]
    baseline=top(0)
    base=v11.measures(baseline[select],select)
    candidates=[(w,v11.measures(top(w)[select],select)) for w in (0,.05,.1,.2)]
    w,_=max(candidates,key=lambda item:(item[1]["Recall@10"],item[1]["MRR@10"]))
    fused=top(w)
    no_profile=hold[withheld[hold]]
    out=Path("artifacts/V14")/"metadata-proxy"
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/"report.json",dict(split=split,selection=candidates,selection_baseline=base,weight=w,
               held_out_baseline=v11.measures(baseline[hold],hold),
               held_out_metadata_only=v11.measures(top(1)[hold],hold),
               held_out_fusion=v11.paired(fused[hold],hold,baseline[hold]),
               withheld_queries=len(no_profile),
               withheld_top10_changes=int(np.any(fused[no_profile]!=baseline[no_profile],axis=1).sum()),
               held_out_queries=len(hold),gallery_products=len(gallery),runtime_seconds=time.monotonic()-start,
               note="Half have references withheld by design. Ranking changes there cannot recover gold. Smaller gallery, 3+2 reviews, training-only proxy."))
    print(out/"report.json")


if __name__=="__main__":
    run()
