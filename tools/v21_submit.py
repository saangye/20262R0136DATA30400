"""Generate the two frozen V21 CPU submissions from existing test caches."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from joblib import load
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.common import validation_split, write_submission
from pipelines.ensemble_submit import ranks
from tools.v13_memory import clean
from tools.v16_metadata_memory import index_profiles, measurements
from tools.v19_matching import V15, V17, base_scores
from tools.v21_cpu import corrections, identifiers, matrix, rank_score, ranker_predict, score
from tools.v21_neural import OUT, dataset

RUN=OUT/"cpu/521bbd06f423f956"


def main():
    started=time.monotonic()
    data=dataset()
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    _,cross,_=v11.sources(Path("."),Path("artifacts"),data,val,split,True)
    with np.load(V17/"final-scores.npz",allow_pickle=False) as z:
        ids=z["candidates"]
        assert z["query_ids"].tolist()==data["test_ids"]
        assert z["catalog_item_ids"].tolist()==data["item_ids"]
    with np.load(V15/"final-alignment.npz",allow_pickle=False) as z:
        assert np.array_equal(z["candidates"],ids[:,:200])
    assert len(ids)==19858
    args=argparse.ArgumentParser()
    args.add_argument("--only",choices=("C","D"))
    only=args.parse_args().only
    report=json.loads((RUN/"report.json").read_text())
    learned=None
    if only!="C":
        from pipelines.final_score_cache import load_bundle
        bundle=Path("artifacts/V6.3/69c6632b070bd37c/final-depth-200/test-3f175c4a9517df20")
        _,qids,items,cached_ids,_,cosine=load_bundle(bundle)
        assert qids==data["test_ids"] and items==data["item_ids"] and np.array_equal(cached_ids,ids[:,:200])
        learned=load(RUN/"ranker.joblib")
        # Missing outer cosine contributes zero after the fitted logistic scaler.
        neutral=learned.named_steps["standardscaler"].mean_[1]
    lookup={name:i for i,name in enumerate(data["item_ids"])}
    with (V17/"2022320108_final.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    assert [r["query_id"] for r in rows]==data["test_ids"]
    original=np.array([[lookup[r[f"item_id_{j}"]] for j in range(1,11)] for r in rows])
    raw=np.load(V15/"final-R_top10.npy",mmap_mode="r",allow_pickle=False)
    refs=np.full((len(lookup),5,5),np.nan,dtype="f")
    test=[r["reviews"] for r in data["test"]]
    forbidden={clean(r["text"]) for row in test for r in row}
    for item,records in index_profiles(data,train).items():
        eligible=[r for r in records if clean(r["text"]) not in forbidden]
        if len(eligible)>=5: refs[item]=measurements(eligible[:5])
    report=json.loads((RUN/"report.json").read_text())
    cfg=report["match_selection"][report["selected_match"]]
    matcher,cols=load(RUN/"matcher.joblib")
    signed,reranked=[],[]
    for i in range(0,len(ids),128):
        sl=slice(i,i+128)
        c=ids[sl]
        p=score(c,np.stack([measurements(r) for r in test[sl]]),refs,matcher,cols,True)
        if only!="D":
            previous=original[sl]
            b=base_scores(c,previous,1/(20+ranks(raw[sl])))
            outer=(previous[:,9,None]==c[:,200:]).any(1)
            b[:,200:]=-100
            for j in np.flatnonzero(outer): b[j,c[j]==previous[j,9]]=-np.log(10)
            pred=identifiers(corrections(b,p,cfg["center"],cfg["alpha"],cfg["adaptive"]),c)
            for j in np.flatnonzero(outer):
                last=previous[j,9]
                pred[j]=np.r_[pred[j][pred[j]!=last][:9],last]
            signed.append(pred)
        if learned is not None:
            a,z=(cross[n][sl] for n in ("V6.3","V8.0"))
            dense=np.full(c.shape,neutral,dtype="f")
            dense[:,:200]=cosine[sl]
            base=rank_score(c,dense,a,z)
            x=matrix(base,p,dense,a,z)
            reranked.append(identifiers(ranker_predict(report["selected_ranker"],learned,x),c))
    for name,parts in (("V21-C",signed),("V21-D",reranked)):
        if not parts: continue
        dest=OUT/name/"2022320108_final.csv"
        if dest.exists(): raise FileExistsError(dest)
        write_submission(dest,data["test_ids"],np.vstack(parts),data["item_ids"])
        print(dest.resolve(),"validated",flush=True)
    print("seconds",time.monotonic()-started)
    if learned is not None: print("V21-D outer cosine contribution neutralized")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
