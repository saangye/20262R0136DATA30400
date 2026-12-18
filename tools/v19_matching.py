"""CPU review-disjoint matching and guarded post-ranking correction."""
import json
from pathlib import Path
import time
import warnings

import numpy as np
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.common import configure, load_data, validation_split, write_json, write_submission
from pipelines.v10 import CACHE, file_sha, key, atomic_npz
from tools.v13_memory import clean, lexical_baseline
from tools.v14_temporal import interval
from tools.v16_metadata_memory import index_profiles, measurements

V17=Path("artifacts/V17/c414a7d0b0c70b43")
V15=Path("artifacts/V15/5993f9a663ff223f")
QSETS=((0,1,2),(1,2,3),(2,3,4),(3,4,0),(4,0,1))
RSETS=((0,1),(1,2),(2,3),(3,4),(4,0))


def features(q,r):
    # q and r end in [reviews, metadata fields]. No count feature.
    cols=[]
    absolute=[]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        for j in (0,2,1,4,3):
            a,b=q[...,j],r[...,j]
            delta=np.nanmedian(a,axis=-1)-np.nanmedian(b,axis=-1)
            sa,sb=np.nanstd(a,axis=-1),np.nanstd(b,axis=-1)
            distances=abs(a[..., :,None]-b[...,None,:])
            dist=np.nanmean(distances,axis=(-1,-2))
            overlap=(np.minimum(np.nanmax(a,axis=-1),np.nanmax(b,axis=-1))-
                     np.maximum(np.nanmin(a,axis=-1),np.nanmin(b,axis=-1)))
            scale=(1,.4,.6,.35,.45)[len(absolute)]
            cols.extend((abs(delta),abs(np.nanmean(a,axis=-1)-np.nanmean(b,axis=-1)),dist,
                         np.nanmin(distances,axis=(-1,-2)),overlap,abs(sa-sb),
                         np.log1p((delta/np.sqrt(sa**2+sb**2+scale**2))**2),
                         np.isfinite(delta)))
            absolute.append(abs(delta))
        date_distance=abs(q[..., :,None,0]-r[...,None,:,0])
        timed=np.exp(-date_distance)
        for j,d in zip((2,1,4),absolute[1:]):
            pair=abs(q[..., :,None,j]-r[...,None,:,j])
            weight=np.where(np.isfinite(pair),timed,np.nan)
            cols.extend((d*np.log1p(absolute[0]),np.nansum(weight*pair,axis=(-1,-2))/
                         np.maximum(np.nansum(weight,axis=(-1,-2)),1e-6)))
        # Smoothed verified-purchase and rounded rating predictive log scores.
        ver=(np.nansum(r[...,4],axis=-1)+1)/(np.isfinite(r[...,4]).sum(-1)+2)
        cols.append(np.nanmean(q[...,4]*np.log(ver[...,None])+(1-q[...,4])*np.log1p(-ver[...,None]),-1))
        ratings=(np.rint(q[..., :,None,1])==np.rint(r[...,None,:,1])).sum(-1)
        cols.append(np.nanmean(np.where(np.isfinite(q[...,1]),np.log((ratings+1)/(np.isfinite(r[...,1]).sum(-1)[...,None]+5)),np.nan),-1))
    return np.nan_to_num(np.stack(cols,axis=-1).astype("f"),nan=0,posinf=0,neginf=0)


def pairs(group,met,category,dense_lookup,rng):
    index={p:i for i,p in enumerate(group)}
    buckets={}
    for p in group: buckets.setdefault(category[p],[]).append(p)
    q,r,y,hard=[],[],[],[]
    for p in group:
        same=[j for j in buckets[category[p]] if j!=p]
        # Prioritize same-category nearby expected dates and existing Dense neighbors.
        near=sorted(same,key=lambda j:abs(met[j][:2,0].mean()-met[p][:2,0].mean()))[:5]
        neural=[int(j) for j in dense_lookup.get(p,[]) if j in index and j!=p][:5]
        random=[int(j) for j in rng.choice(group,size=5,replace=False) if j!=p]
        for j in dict.fromkeys([p,*near,*neural,*random]):
            q.append(met[p][2:5]); r.append(met[j][:2]); y.append(p==j); hard.append(j in near or j in neural)
    return features(np.stack(q),np.stack(r)),np.array(y),np.array(hard)


def make(kind):
    if kind=="hist":
        return HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=5,random_state=42)
    return make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=150,random_state=42))


def fit(kind,x,y,columns=None):
    return make(kind).fit(x if columns is None else x[:,columns],y)


def get(model,x,columns=None):
    return model.predict_proba(x if columns is None else x[:,columns])[:,1]


def quality(y,p,hard):
    p=np.clip(p,1e-6,1-1e-6)
    return {"auc":roc_auc_score(y,p),"pr_auc":average_precision_score(y,p),"log_loss":log_loss(y,p),
            "brier":brier_score_loss(y,p),"hard_auc":roc_auc_score(y[y|hard],p[y|hard])}


def heuristic(x):
    return np.exp(-x[:,0]/2).clip(1e-6,1-1e-6)


def posterior(raw,model):
    return model.predict_proba(raw.reshape(-1,1))[:,1].reshape(raw.shape)


def candidate_scores(ids,queries,refs,model,cols,balanced=False):
    result=np.full(ids.shape,np.nan,dtype="f")
    stability=[]
    for start in range(0,len(ids),64):
        local=ids[start:start+64]
        qi,ci=np.where(np.isfinite(refs[local,:2,0]).all(2))
        if not len(qi): continue
        q=queries[start+qi]; ref=refs[local[qi,ci]]
        if not balanced:
            values=get(model,features(q,ref[:,:2]),cols)
        else:
            predictions=np.stack([get(model,features(q[:,qs],ref[:,rs]),cols) for qs,rs in zip(QSETS,RSETS)])
            values=predictions.mean(0)
            stability.extend(predictions.std(0))
        result[start+qi,ci]=values
    return result,{"mean_subset_sd":float(np.mean(stability)) if stability else None,
                   "evaluated_pairs":len(stability)}


def corrected(ids,score,base,method,weight,calibrator=None):
    known=np.isfinite(score)
    p=np.where(known,score,.005)
    evidence=np.clip(np.log(np.maximum(p,1e-6)/.005),-2,3)
    if method=="B":
        delta=weight*evidence
    elif method=="C":
        delta=weight*np.where((p>.05)|(p<.0005),evidence,0)
    else:
        design=np.stack((base,np.log(np.maximum(p,1e-6)/.005),known),axis=-1)
        zero=design.copy()
        zero[:,:,1:]=0
        delta=weight*(calibrator.decision_function(design.reshape(-1,3))-
                      calibrator.decision_function(zero.reshape(-1,3))).reshape(p.shape)
        delta=np.clip(delta,-weight*2,weight*3)
    adjusted=base+np.where(known,delta,0)
    pred=np.take_along_axis(ids,np.argsort(-adjusted,axis=1,kind="stable")[:,:10],axis=1)
    return pred,adjusted


def base_scores(candidate_ids,reference,top200_scores):
    # Reconstruct the V17 top ten and retain V15 ordering behind it.
    result=np.full(candidate_ids.shape,-100.,dtype="f")
    for i,row in enumerate(candidate_ids):
        lookup={p:j for j,p in enumerate(row)}
        order=list(reference[i])+[row[j] for j in np.argsort(-top200_scores[i],kind="stable") if row[j] not in reference[i]]
        for rank,item in enumerate(order,1): result[i,lookup[item]]=-np.log(rank)
    return result


def run():
    start=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42,TOP_K=10,K1=1.5,B=.75,EPSILON=.25))
    data=load_data(Path("."))
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    original=json.loads(Path("artifacts/V11/ecddfb9944f759be/report.json").read_text())
    assert split==original["identity"]["split"] and all(file_sha(Path(n))==h for n,h in original["identity"]["data"].items())
    frozen=json.loads((V17/"report.json").read_text())
    ids=np.load(Path("artifacts")/CACHE/"validation-500.npy",allow_pickle=False)
    assert v11.key_digest(ids)==frozen["identity"][2]
    _,hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)
    with np.load(V17/"held-D.npz",allow_pickle=False) as z: reference=z["candidates"]
    with np.load(V15/"validation-R_top10.npz",allow_pickle=False) as z: vs=z["held_out"]
    gold=data["labels"][val][hold]
    baseline=v11.measures(reference,gold)
    assert baseline["Recall@10"]==frozen["metrics"]["D"]["held"]["Recall@10"]
    key_inputs=[file_sha(Path(__file__)),file_sha(V17/"report.json"),split]
    out=Path("artifacts/V19")/key(key_inputs)[:16]
    out.mkdir(parents=True,exist_ok=True)
    if (out/"report.json").exists():
        print(out/"report.json")
        return
    pool=index_profiles(data,train)
    assert not set(pool)&set(gold)
    rng=np.random.default_rng(42)
    eligible=[p for p,r in pool.items() if len(r)>=5 and np.isfinite(measurements(r)[:,0]).all()]
    order=rng.permutation(eligible)
    blocks=np.array_split(order[:9000],6)
    learner_groups=blocks[:3]
    cal_group,select,held=blocks[3:]
    assert len(set(order[:9000]))==9000
    met={}
    records={}
    for p in order[:9000]:
        rows=[pool[p][i] for i in rng.permutation(len(pool[p]))[:5]]
        records[p]=rows
        met[p]=measurements(rows)
    categories={int(data["labels"][i]):data["categories"][i] for i in train}
    dense=np.load(Path("artifacts")/CACHE/"train-500.npy",mmap_mode="r")
    lookup={int(data["labels"][i]):dense[j,:200] for j,i in enumerate(train)}
    pairsets=[pairs(block,met,categories,lookup,rng) for block in (*learner_groups,cal_group,held)]
    classifiers={}
    learned={}
    allx,ally=[np.concatenate(v) for v in zip(*[p[:2] for p in pairsets[:3]])]
    hx,hy,hh=pairsets[-1]
    for label,kind,cols in (("temporal","logit",np.arange(8)),("full_logistic","logit",None),("full_hist","hist",None)):
        oof=[]
        for j in range(3):
            x,y,h=pairsets[j]
            tx,ty=[np.concatenate(a) for a in zip(*[p[:2] for k,p in enumerate(pairsets[:3]) if k!=j])]
            oof.append(get(fit(kind,tx,ty,cols),x,cols))
        model=fit(kind,allx,ally,cols)
        learned[label]=(model,cols)
        classifiers[label]={"held_pair":quality(hy,get(model,hx,cols),hh),
                            "training_oof":quality(ally,np.concatenate(oof),np.concatenate([p[2] for p in pairsets[:3]]))}
    classifiers["V16_like_temporal_heuristic"]={"held_pair":quality(hy,heuristic(hx),hh)}
    importance={}
    for name,drop in (("time",range(8)),("helpful",range(8,16)),("rating",range(16,24)),("verified",range(24,32)),("length",range(32,40)),("joint",range(40,48))):
        cols=np.setdiff1d(np.arange(allx.shape[1]),list(drop))
        importance[name]=quality(hy,get(fit("logit",allx,ally,cols),hx,cols),hh)

    # Reuse one catalog BM25 index by building all proxy candidates in one call.
    combined=np.r_[cal_group,select,held]
    catalog_ids=lexical_baseline(data["documents"],[[r["text"] for r in records[p][2:]] for p in combined])
    def proxy_cached(products,offset):
        refs=np.full((len(data["item_ids"]),5,5),np.nan,dtype="f")
        seen=np.arange(len(products))>=len(products)//2
        refs[products[seen],:2]=np.stack([met[p][:2] for p in products[seen]])
        return catalog_ids[offset:offset+len(products)],np.stack([met[p][2:] for p in products]),refs,seen

    cal=proxy_cached(cal_group,0); sel=proxy_cached(select,len(cal_group)); test=proxy_cached(held,len(cal_group)+len(select))
    cb=np.broadcast_to(-np.log(np.arange(1,201)),cal[0].shape)
    sb=np.broadcast_to(-np.log(np.arange(1,201)),sel[0].shape)
    hb=np.broadcast_to(-np.log(np.arange(1,201)),test[0].shape)
    y=(cal[0]==cal_group[:,None])
    candidates=[]
    calibration_info={}
    for name,(model,cols) in learned.items():
        raw,_=candidate_scores(*cal[:3],model,cols)
        observed=np.isfinite(raw)
        if not y[observed].any(): continue
        calibrator=LogisticRegression(C=2).fit(raw[observed].reshape(-1,1),y[observed])
        cp=np.full_like(raw,np.nan); cp[observed]=posterior(raw[observed],calibrator)
        sp,_=candidate_scores(*sel[:3],model,cols)
        ok=np.isfinite(sp); sp[ok]=posterior(sp[ok],calibrator)
        design=np.stack((cb,np.log(np.maximum(np.nan_to_num(cp,nan=.005),1e-6)/.005),observed),axis=-1)
        corrector=LogisticRegression(C=.2,max_iter=200).fit(design.reshape(-1,3),y.ravel())
        calibration_info[name]={"representative_pairs":int(observed.sum()),"base_rate":float(y[observed].mean()),
                                "brier":float(brier_score_loss(y[observed],cp[observed]))}
        for method in ("B","C","D"):
            for w in (.025,.075,.15,.3):
                pred,_=corrected(sel[0],sp,sb,method,w,corrector)
                m=v11.paired(pred,select,sel[0][:,:10])
                candidates.append((m["Recall@10"],m["MRR@10"],-w,name,method,w,calibrator,corrector,m))
    best=max(candidates,key=lambda a:a[:3])
    refs=np.full((len(data["item_ids"]),5,5),np.nan,dtype="f")
    validation_rows=[data["train"][val[i]]["reviews"] for i in hold]
    forbidden={clean(r["text"]) for row in validation_rows for r in row}
    for p,rows in pool.items():
        keep=[r for r in rows if clean(r["text"]) not in forbidden]
        if len(keep)>=5: refs[p]=measurements(keep[:5])
    validation_ids=ids[hold]
    def real_rank(candidates,values,previous,short_scores,method,w,corrector):
        bs=base_scores(candidates,previous,short_scores)
        bs[:,200:]=-100
        outer=(previous[:,9,None]==candidates[:,200:]).any(1)
        for i in np.flatnonzero(outer):
            bs[i,candidates[i]==previous[i,9]]=-np.log(10)
        after,adjusted=corrected(candidates,values,bs,method,w,corrector)
        for i in np.flatnonzero(outer):
            p=previous[i,9]
            after[i]=np.r_[after[i][after[i]!=p][:9],p]
        return after,adjusted
    comparisons={}
    for method in ("B","C","D"):
        locked=max((a for a in candidates if a[4]==method),key=lambda a:a[:3])
        _,_,_,name,_,w,calibrator,corrector,selection_metrics=locked
        model,cols=learned[name]
        hs,_=candidate_scores(*test[:3],model,cols)
        keep=np.isfinite(hs); hs[keep]=posterior(hs[keep],calibrator)
        pred,_=corrected(test[0],hs,hb,method,w,corrector)
        def subset(mask):
            return v11.paired(pred[mask],held[mask],test[0][mask,:10])
        seen=subset(test[3]); unseen=subset(~test[3])
        score,stability=candidate_scores(validation_ids,np.stack([measurements(r) for r in validation_rows]),refs,model,cols,True)
        known=np.isfinite(score); score[known]=posterior(score[known],calibrator)
        real,_=real_rank(validation_ids,score,reference,vs,method,w,corrector)
        actual=v11.paired(real,gold,reference)
        ci=interval(reference,real,gold)
        gain=seen["delta"]; loss=actual["delta"]
        promotions=~np.any(real[:,:,None]==reference[:,None,:],axis=2)
        n=int(promotions.sum())
        right=int(((real==gold[:,None])&promotions).sum())
        comparisons[method]={"selection":selection_metrics,"classifier":name,"weight":w,
            "proxy_seen":seen,"proxy_unseen":unseen,"real_unseen":actual,"ci95":ci,
            "proxy_ci95":interval(test[0][:,:10],pred,held),
            "break_even_hypothetical":(-loss/(gain-loss) if loss<0<gain else (0. if loss>=0 else None)),
            "sensitivity":{str(p):p*gain+(1-p)*loss for p in (0,.25,.5,.75,1)},
            "promotion_count":n,"promotion_correct":right,"promotion_precision":right/n if n else None,
            "stability":stability}
        atomic_npz(out/f"held-{method}.npz",candidates=real,rows=hold,match_probabilities=score)
        dump((model,cols,calibrator,corrector),out/f"correction-{method}.joblib")
    chosen=best[4]
    selected=comparisons[chosen]
    report={"identity":key_inputs,"baseline":baseline,"classifiers":classifiers,"metadata_ablation":importance,
            "candidate_calibration":calibration_info,"comparisons":comparisons,"chosen":chosen,
            "review_count":{"proxy_query_seen_and_unseen":3,"proxy_reference":2,"five_review_query_subsets":QSETS,
                            "five_review_reference_subsets":RSETS,"shortcut":"No review count features"},
            "decision":"retain_V17","runtime_seconds":time.monotonic()-start,
            "note":"Proxy uses lexical top-200 with disjoint reviews. Sensitivity mixes unlike populations and is illustrative only. V18 was not present."}
    write_json(out/"report.json",report)
    if selected["selection"]["delta"]>0 and selected["ci95"][0]>0 and selected["proxy_seen"]["delta"]>0:
        from joblib import load
        import csv
        model,cols,calibrator,corrector=load(out/f"correction-{chosen}.joblib")
        with np.load(V17/"final-scores.npz",allow_pickle=False) as z:
            tid=z["candidates"]; query_ids=z["query_ids"]; catalog=z["catalog_item_ids"]
        assert query_ids.tolist()==data["test_ids"] and catalog.tolist()==data["item_ids"]
        mapped={name:i for i,name in enumerate(catalog)}
        with (V17/"2022320108_final.csv").open() as f:
            records_csv=list(csv.DictReader(f))
        assert [r["query_id"] for r in records_csv]==data["test_ids"]
        previous=np.array([[mapped[r[f"item_id_{j}"]] for j in range(1,11)] for r in records_csv])
        frozen_raw=np.load(V15/"final-R_top10.npy",mmap_mode="r",allow_pickle=False)
        from pipelines.ensemble_submit import ranks
        result=[]; scores=[]; probs=[]
        for i in range(0,len(tid),128):
            part=tid[i:i+128]; reviews=[r["reviews"] for r in data["test"][i:i+128]]
            blocked={clean(r["text"]) for row in reviews for r in row}
            local_refs=refs.copy()
            for p in np.unique(part):
                # Exclude the full profile if any query in this batch duplicates it.
                # The conservative batch rule also leaves other queries in the batch unpromoted for that candidate.
                if any(clean(r["text"]) in blocked for r in pool.get(p,())):
                    local_refs[p]=np.nan
            prob,_=candidate_scores(part,np.stack([measurements(r) for r in reviews]),local_refs,model,cols,True)
            mask=np.isfinite(prob); prob[mask]=posterior(prob[mask],calibrator)
            prediction,adjusted=real_rank(part,prob,previous[i:i+128],1/(20+ranks(frozen_raw[i:i+128])),
                                         chosen,selected["weight"],corrector)
            result.append(prediction); scores.append(adjusted); probs.append(prob)
        pred=np.vstack(result)
        dest=out/"2022320108_final.csv"
        write_submission(dest,data["test_ids"],pred,data["item_ids"])
        atomic_npz(out/"final-scores.npz",candidate_ids=tid,query_ids=query_ids,catalog_item_ids=catalog,
                   probabilities=np.vstack(probs),scores=np.vstack(scores),ranks=pred,
                   changed=np.any(pred!=previous,axis=1))
        report.update(decision="generated",submission=str(dest),runtime_seconds=time.monotonic()-start)
        write_json(out/"report.json",report)
    print(out/"report.json")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
