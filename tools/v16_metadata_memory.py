"""Review-disjoint product metadata memory and guarded CPU reranking."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from pipelines import v11
from pipelines.common import configure, load_data, validation_split, write_json, write_submission
from pipelines.ensemble_submit import ranks
from pipelines.v10 import atomic_npz, file_sha, key
from tools.v13_memory import clean, lexical_baseline
from tools.v14_temporal import interval
from tools.v15_metadata import PREV, ROOT, top

V15=Path("artifacts/V15/5993f9a663ff223f")
ART=Path("artifacts")
FIELDS=("timestamp","rating","helpful_vote","length","verified_purchase")


def measurements(reviews):
    values=[]
    for row in reviews:
        try:
            helpful=np.log1p(max(float(row.get("helpful_vote",np.nan)),0))
        except (ValueError,TypeError):
            helpful=np.nan
        values.append([v11.eda.review_year(row.get("timestamp")),row.get("rating",np.nan),
                       helpful,np.log1p(len(v11.eda.words(row["text"]))),
                       row.get("verified_purchase",np.nan)])
    return np.array(values,dtype="f")


def summarize(values):
    if not len(values):
        return np.full((5,5),np.nan,dtype="f")
    out=np.full((5,5),np.nan,dtype="f")
    for j,col in enumerate(values.T):
        observed=col[np.isfinite(col)]
        if len(observed):
            lo,median,hi=np.quantile(observed,[.25,.5,.75])
            out[j]=[median,lo,hi,observed.std(),len(observed)]
    return out


def index_profiles(data,train):
    counts={}
    groups={}
    for i in train:
        p=int(data["labels"][i])
        bucket=groups.setdefault(p,[])
        for row in data["train"][i]["reviews"]:
            t=clean(row["text"])
            if t:
                counts[t]=counts.get(t,0)+1
                bucket.append((t,row))
    return {p:[r for t,r in rows if counts[t]==1] for p,rows in groups.items()}


def profile_array(pool,n):
    stats=np.full((n,5,5),np.nan,dtype="f")
    for item,rows in pool.items():
        stats[item]=summarize(measurements(rows))
    return stats


def compatibility(rows,ids,stats,prior,pool=None):
    similarity=np.zeros((*ids.shape,5),dtype="f")
    agreement=np.zeros(ids.shape,dtype="f")
    reliability=np.zeros(ids.shape,dtype="f")
    fallback=np.zeros(ids.shape,dtype="f")
    for i,query in enumerate(rows):
        info=measurements(query)
        q=summarize(info)
        c=stats[ids[i]].copy()
        if pool is not None:
            normalized={clean(r["text"]) for r in query}
            for j,p in enumerate(ids[i]):
                refs=pool.get(p,())
                filtered=[r for r in refs if clean(r["text"]) not in normalized]
                if len(filtered)!=len(refs):
                    c[j]=summarize(measurements(filtered))
        count=np.nan_to_num(c[:,:,4])
        d=abs(c[:,:,0]-q[:,0])
        scale=np.sqrt(c[:,:,3]**2+q[:,3]**2+np.array([1.,.35,.25,.25,.3])**2)
        overlap=np.maximum(0,np.minimum(c[:,:,2],q[:,2])-np.maximum(c[:,:,1],q[:,1]))
        union=np.maximum(c[:,:,2],q[:,2])-np.minimum(c[:,:,1],q[:,1])
        jac=np.divide(overlap,union,out=np.zeros_like(overlap),where=union>0)
        similarity[i]=np.nan_to_num(.8*np.exp(-d/scale)+.2*jac)
        dates=info[:,0]
        if np.isfinite(dates).any():
            agreement[i]=np.mean(abs(c[:,0,0,None]-dates[np.isfinite(dates)])<=scale[:,0,None],axis=1)
            fallback[i]=np.exp(-abs(prior[ids[i]]-q[0,0])/2)
        reliability[i]=np.where(count[:,0]>=2,count[:,0]/(count[:,0]+2),0)
    return similarity,agreement,reliability,fallback


def adjust(base,features,mode,w):
    sim,agreement,rel,prior=features
    time_score=.75*sim[:,:,0]+.25*agreement
    full=.70*time_score+.30*sim[:,:,1:].mean(2)
    signal=time_score if mode=="B" else full
    eligible=rel>0
    if mode=="D":
        signal=rel*full+(1-rel)*prior
        eligible &= (agreement>=.5)&(full>=.62)
    bonus=(w*np.where(eligible,np.maximum(signal-.45,0),0)).astype("f")
    return base+bonus


def ranks_from_proxy(ids):
    return np.broadcast_to(1/(20+np.arange(1,ids.shape[1]+1)),ids.shape)


def run():
    started=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42,TOP_K=10,K1=1.5,B=.75,EPSILON=.25))
    data=load_data(Path("."))
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    v15=json.loads((V15/"report.json").read_text())
    for name,digest in json.loads((ROOT/"report.json").read_text())["identity"]["data"].items():
        if file_sha(Path(name))!=digest: raise ValueError("Dataset changed")
    pool=index_profiles(data,train)
    assert not set(pool)&set(data["labels"][val])
    with np.load(PREV/"profiles.npz",allow_pickle=False) as z:
        estimated=z["priors"][:,0,0]
    with np.load(V15/"metadata.npz",allow_pickle=False) as z:
        category=z["product"][:,3]
    prior=.75*estimated+.25*category
    identity=[file_sha(Path(__file__)),file_sha(V15/"report.json"),split]
    out=ART/"V16"/key(identity)[:16]
    out.mkdir(parents=True,exist_ok=True)
    frozen_rows,_,_=v11.sources(Path("."),ART,data,val,split,False)
    gold=data["labels"][val]
    _,hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)
    with np.load(V15/"validation-R_top10.npz") as z:
        unseen_score=z["held_out"]
    unseen_pred=top(frozen_rows[hold],unseen_score)
    exact=v11.measures(unseen_pred,gold[hold])
    if exact["Recall@10"]!=v15["metrics"]["R_top10"]["held_out"]["Recall@10"]:
        raise ValueError("V15 baseline differs")
    print("V15 unseen baseline reproduced:",exact,flush=True)
    rng=np.random.default_rng(42)
    products=rng.permutation([i for i,rs in pool.items() if len(rs)>=5])[:3000]
    selection,held=np.array_split(np.arange(len(products)),2)
    withheld=np.zeros(len(products),bool)
    for part in (selection,held):
        withheld[rng.permutation(part)[:len(part)//2]]=True
    selected_products=set(products)
    gallery={p:rows for p,rows in pool.items() if p not in selected_products}
    queries=[]
    for k,p in enumerate(products):
        rows=[pool[p][j] for j in rng.permutation(len(pool[p]))]
        queries.append(rows[3:5])
        if not withheld[k]:
            gallery[p]=rows[:3]
    assert not ({clean(r["text"]) for row in queries for r in row}&
                {clean(r["text"]) for row in gallery.values() for r in row})
    ids=lexical_baseline(data["documents"],[[r["text"] for r in row] for row in queries])
    stats=profile_array(gallery,len(data["item_ids"]))
    # Use the full-training category and V14 forecasts only at deployment.
    # They used proxy products' original review dates. In the proxy, back off
    # to priors re-estimated from the permissible reference reviews.
    categories={int(data["labels"][i]):data["categories"][i] for i in train}
    pools={}
    for p in gallery:
        if np.isfinite(stats[p,0,0]):
            pools.setdefault(categories[p],[]).append(stats[p,0,0])
    overall=float(np.nanmedian(stats[:,0,0]))
    smooth={k:(sum(v)+20*overall)/(len(v)+20) for k,v in pools.items()}
    proxy_prior=np.full(len(stats),overall,dtype="f")
    # Only memory-bearing candidates receive a promotion; their category is known from their reference label.
    for p in gallery:
        proxy_prior[p]=smooth.get(categories[p],overall)
    features=compatibility(queries,ids,stats,proxy_prior)
    base=ranks_from_proxy(ids)
    reference=ids[:,:10]
    controls=held[withheld[held]]
    seen=held[~withheld[held]]
    report={"identity":identity,"public_v15_reference":.73381,"unseen_standard":{"A":exact,
              "B":exact,"C":exact,"D":exact,"note":"No evaluation gold has a reference profile. Deployment freezes the rankings when no proposal passes the evidence gate. Standard unseen memory effects are measured below using actual candidate profiles."},
              "coverage":{"historical_products":len(pool),"reviews":sum(map(len,pool.values())),
                          "proxy_seen_queries":len(seen),"proxy_withheld_queries":len(controls),
                          "proxy_candidate_gold_coverage":float(np.any(ids==products[:,None],axis=1).mean()),
                          "profile_field_coverage":dict(zip(FIELDS,np.isfinite(stats[:,:,0]).sum(0).tolist()))},
              "proxy":{"A":v11.measures(reference[held],products[held])}}
    locked={}
    for mode in ("B","C","D"):
        candidates=[]
        for weight in (.003,.008,.02):
            pred=top(ids,adjust(base,features,mode,weight))
            result=v11.paired(pred[selection],products[selection],reference[selection])
            candidates.append((weight,result))
        weight,selection_metrics=max(candidates,key=lambda t:(t[1]["Recall@10"],t[1]["MRR@10"],-t[0]))
        locked[mode]=(weight,selection_metrics)
    # Select a single mode using only selection products.
    chosen=max(locked,key=lambda k:(locked[k][1]["Recall@10"],locked[k][1]["MRR@10"]))
    unseen_queries=[data["train"][val[i]]["reviews"] for i in hold]
    actual_stats=profile_array(pool,len(stats))
    actual_features=compatibility(unseen_queries,frozen_rows[hold],actual_stats,prior,pool)
    for mode,(weight,selection_metrics) in locked.items():
        pred=top(ids,adjust(base,features,mode,weight))
        u=top(frozen_rows[hold],adjust(unseen_score,actual_features,mode,weight))
        report["unseen_standard"][mode]=v11.paired(u,gold[hold],unseen_pred)
        report["proxy"][mode]={"weight":weight,"selection":selection_metrics,
             "held":v11.paired(pred[held],products[held],reference[held]),
             "seen":v11.paired(pred[seen],products[seen],reference[seen]),
             "withheld":v11.paired(pred[controls],products[controls],reference[controls]),
             "withheld_rank_changes":int(np.any(pred[controls]!=reference[controls],axis=1).sum()),
             "ci95":interval(reference[held],pred[held],products[held])}
    report["unseen_standard"].pop("note")
    # Fixed-setting channel removal, measured on the same held-out queries.
    original=top(ids,adjust(base,features,"D",locked["D"][0]))
    importance={}
    for j,name in enumerate(FIELDS):
        sim,agreement,rel,backoff=features
        replaced=sim.copy()
        replaced[:,:,j]=0
        ablated=(replaced,np.zeros_like(agreement) if j==0 else agreement,rel,backoff)
        prediction=top(ids,adjust(base,ablated,"D",locked["D"][0]))
        importance[name]=v11.paired(prediction[held],products[held],original[held])
    report["D_channel_removal"]=importance
    report["chosen"]=chosen
    row=report["proxy"][chosen]
    generalizes=(locked[chosen][1]["delta"]>0 and row["ci95"][0]>0 and row["seen"]["delta"]>=.01
                 and row["withheld"]["lost"]==0 and report["unseen_standard"][chosen]["delta"]>=0)
    report["decision"]="generate" if generalizes else "retain_V15"
    report["estimated_seconds"]=[60,180]
    report["seconds"]=time.monotonic()-started
    write_json(out/"report.json",report)
    if generalizes:
        with np.load(V15/"final-alignment.npz",allow_pickle=False) as z:
            test_ids=z["candidates"]
            assert z["query_ids"].tolist()==data["test_ids"] and z["catalog_item_ids"].tolist()==data["item_ids"]
        raw=np.load(V15/"final-R_top10.npy",mmap_mode="r",allow_pickle=False)
        all_scores=[]
        for i in range(0,len(test_ids),128):
            chunk=test_ids[i:i+128]
            q=[r["reviews"] for r in data["test"][i:i+128]]
            f=compatibility(q,chunk,actual_stats,prior,pool)
            all_scores.append(adjust(1/(20+ranks(raw[i:i+128])),f,chosen,locked[chosen][0]))
        fused=np.vstack(all_scores).astype("f")
        atomic_npz(out/"final-scores.npz",scores=fused,candidates=test_ids)
        dest=out/"2022320108_final.csv"
        if not dest.exists():
            write_submission(dest,data["test_ids"],top(test_ids,fused),data["item_ids"])
        report.update(submission=str(dest),seconds=time.monotonic()-started)
        write_json(out/"report.json",report)
    print(out/"report.json",report["decision"],flush=True)


if __name__=="__main__":
    run()
