"""Selection-only CPU learning on verified matched-review CUDA output."""
import json
from pathlib import Path
import time

from joblib import dump, load
import numpy as np
from lightgbm import LGBMRanker
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.ensemble_submit import ranks
from pipelines.common import write_json
from pipelines.v10 import atomic_npz, file_sha, key
from tools.v14_temporal import interval
from tools.v19_matching import base_scores, candidate_scores, corrected, features, fit, get, measurements, posterior, quality
from tools.v21_neural import OUT, dataset, proxy, verify_shard, DATA
from tools.v13_memory import clean


def identifiers(prediction,ids):
    j=np.argsort(-prediction,axis=1,kind="stable")[:,:10]
    return np.take_along_axis(ids,j,axis=1)


def rank_score(ids,dense,a,b):
    # Fixed rank fusion with exact cross-score availability and no outer neural scores.
    n,k=ids.shape
    base=-np.log(20+np.broadcast_to(np.arange(1,k+1),(n,k))).copy()
    combined=.375/(20+ranks(a))+.375/(20+ranks(b))+.25/(20+np.arange(1,201))
    base[:,:200]=-np.log(20+ranks(combined))
    return base


def logit(p):
    p=np.clip(p,1e-5,1-1e-5)
    return np.log(p/(1-p))


def read_bundle(data):
    folder=OUT/"imported"
    integrity=json.loads((folder/"checksums.json").read_text())
    for name,h in integrity["files"].items():
        if file_sha(folder/name)!=h: raise ValueError(f"Corrupt imported file {name}")
    old=json.loads((folder/"proxy.json").read_text())
    meta=json.loads((folder/"inference.json").read_text())
    if old!=proxy(data) or key(old)!=meta["proxy"] or meta["smoke"]:
        raise ValueError("Proxy identity mismatch")
    if any(file_sha(Path(n))!=meta["data"][n] for n in DATA):
        raise ValueError("Local datasets differ from scoring datasets")
    arr={}
    for i in range(0,len(old["rows"]),32):
        path=folder/f"shard-{i:05d}.npz"
        verify_shard(path,min(32,len(old["rows"])-i),len(data["item_ids"]))
        with np.load(path,allow_pickle=False) as s:
            for k in s.files: arr.setdefault(k,[]).append(s[k])
    return old,{k:np.concatenate(v) for k,v in arr.items()},meta


def references(data,p):
    # Each fold has its own gallery. Other evaluation folds are excluded.
    from pipelines.common import validation_split
    train,_,_=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    from tools.v16_metadata_memory import index_profiles
    existing=index_profiles(data,train)
    banned={clean(data["train"][r["row"]]["reviews"][j]["text"]) for r in p["rows"] for j in r["query_reviews"]}
    known=[]
    for item,rows in existing.items():
        eligible=[r for r in rows if clean(r["text"]) not in banned]
        if len(eligible)>=2: known.append((item,measurements(eligible[:5])))
    return known


def gallery(data,p,rows,background,group,stress=False):
    refs=np.full((len(data["item_ids"]),5 if stress else 2,5),np.nan,dtype="f")
    for item,arr in background:
        if item%4==group and len(arr)>=(5 if stress else 2):
            refs[item]=arr[:refs.shape[1]]
    for i in rows:
        entry=p["rows"][i]
        ref=measurements([data["train"][entry["row"]]["reviews"][j] for j in entry["reference_reviews"]])
        refs[entry["gold"],:2]=ref
    return refs


def samples(ids,gold,base,queries,refs,depth):
    scope=np.argsort(-base,axis=1,kind="stable")[:,:depth]
    i,j=np.where(np.isfinite(refs[ids[np.arange(len(ids))[:,None],scope],:2,0]).all(2))
    candidate=ids[i,scope[i,j]]
    x=features(queries[i],refs[candidate,:2])
    return x,candidate==gold[i]


def score(ids,queries,refs,model,cols,stress=False):
    out=np.full(ids.shape,np.nan,dtype="f")
    for b in range(0,len(ids),64):
        c=ids[b:b+64]
        i,j=np.where(np.isfinite(refs[c,:2,0]).all(2))
        if not len(i): continue
        rr=refs[c[i,j]]
        if stress:
            pairs=((0,1),(1,2),(2,3),(3,4),(4,0))
            temp=[get(model,features(queries[b+i],rr[:,[a,z]]),cols)
                  for a,z in pairs]
            # Keep the same two-reference score when only the paired reference exists.
            out[b+i,j]=np.where(np.isfinite(rr[:,:,0]).all(1),np.mean(temp,axis=0),temp[0])
        else: out[b+i,j]=get(model,features(queries[b+i],rr[:,:2]),cols)
    return out


def corrections(b,p,center,alpha,adaptive=False):
    z=logit(p)-center
    if adaptive:
        z=np.where(abs(z)>.75,z,0)
        strength=(1+abs(np.sort(b,axis=1)[:,-1]-np.sort(b,axis=1)[:,-10]))[:,None]
        z=z/strength
    return b+alpha*np.where(np.isfinite(z),np.clip(z,-3,3),0)


def matrix(b,p,dense,a,bscore):
    z=np.where(np.isfinite(p),logit(np.nan_to_num(p,nan=.05)),0)
    extra=np.full((*b.shape,2),np.nan,"f")
    extra[:,:200]=np.stack((a,bscore),axis=2)
    return np.concatenate((np.stack((b,dense,z,np.isfinite(p),np.isfinite(extra[:,:,0])),axis=2),extra),axis=2).astype("f")


def ranker_fit(kind,x,ids,gold):
    y=(ids==gold[:,None]).astype("i1")
    if kind=="lambda":
        model=LGBMRanker(objective="lambdarank",lambdarank_truncation_level=11,n_estimators=70,
                         num_leaves=15,max_depth=4,learning_rate=.035,n_jobs=1,
                         random_state=42,verbosity=-1,deterministic=True,force_col_wise=True)
        return model.fit(x.reshape(-1,x.shape[-1]),y.ravel(),group=np.full(len(y),y.shape[1]))
    return fit(kind,np.nan_to_num(x.reshape(-1,x.shape[-1])),y.ravel())


def ranker_predict(kind,model,x):
    flat=x.reshape(-1,x.shape[-1])
    if kind=="lambda":
        return model.predict(flat,num_threads=1).reshape(x.shape[:2])
    return get(model,np.nan_to_num(flat)).reshape(x.shape[:2])


def outcome(pred,base,gold,ids):
    present=(ids==gold[:,None]).any(1)
    p=pred==gold[:,None]; b=base==gold[:,None]
    introduced=~np.any(pred[:,:,None]==base[:,None,:],axis=2)
    removed=~np.any(base[:,:,None]==pred[:,None,:],axis=2)
    return {**v11.paired(pred,gold,base),"ci95":interval(base,pred,gold),
            "recall_given_candidate":float(p.any(1).sum()/max(1,present.sum())),
            "promotion_precision":float((introduced&p).sum()/max(1,introduced.sum())),
            "demotion_precision":float((removed&~b).sum()/max(1,removed.sum())),
            "promoted":int(introduced.sum()),"demoted":int(removed.sum())}


def run():
    start=time.monotonic()
    data=dataset()
    p,a,meta=read_bundle(data)
    ids=a["ids"]
    gold=np.array([r["gold"] for r in p["rows"]])
    queries=np.stack([measurements([data["train"][r["row"]]["reviews"][j] for j in r["query_reviews"]]) for r in p["rows"]])
    b=rank_score(ids,a["dense"],a["V6.3"],a["V8.0"])
    baseline=identifiers(b,ids)
    select=np.flatnonzero([r["partition"]=="selection" for r in p["rows"]])
    hold=np.flatnonzero([r["partition"]=="holdout" for r in p["rows"]])
    assert not set(gold[select]) & set(gold[hold])
    bg=references(data,p)
    folds=[select[ev] for _,ev in GroupKFold(3).split(select,groups=gold[select])]
    groups=[*folds,hold]
    local_refs=[gallery(data,p,rows,bg,j) for j,rows in enumerate(groups)]
    old_path=Path("artifacts/V19/0112e550b18e6c8b/correction-D.joblib")
    old,cols,old_cal,old_corrector=load(old_path)
    def predict_match(kind,depth):
        training=[samples(ids[g],gold[g],b[g],queries[g],refs,depth) for g,refs in zip(folds,local_refs)]
        pred=np.full(ids.shape,np.nan,dtype="f")
        for j,g in enumerate(groups):
            if kind=="old": model,columns=old,cols
            else:
                use=[t for k,t in enumerate(training) if k!=j]
                x,y=[np.concatenate(x) for x in zip(*use)]
                model,columns=fit(kind,x,y),None
            pred[g]=score(ids[g],queries[g],local_refs[j],model,columns)
        return pred,training,model,columns
    trials={}
    predictions={}
    variants=[("old",100)]+[(kind,k) for kind in ("logit","hist") for k in (20,50,100)]
    for kind,depth in variants:
        tag=f"{kind}-{depth}"
        prob,training,_,_=predict_match(kind,depth)
        predictions[tag]=prob
        # Center on selection-only negative probabilities. Missing evidence remains exactly neutral.
        yy=ids[select]==gold[select,None]
        known=np.isfinite(prob[select])
        center=float(np.median(logit(prob[select][known&~yy])))
        candidates=[]
        for alpha in (0,.025,.075,.15):
            for adapt in (False,True):
                s=corrections(b[select],prob[select],center,alpha,adapt)
                u=prob[select].copy();u[yy]=np.nan
                unseen=corrections(b[select],u,center,alpha,adapt)
                # Paired equal-weight criterion without a test prevalence claim.
                value=(v11.measures(identifiers(s,ids[select]),gold[select])["Recall@10"]+
                       v11.measures(identifiers(unseen,ids[select]),gold[select])["Recall@10"])/2
                candidates.append((value,-alpha,adapt))
        value,neg_alpha,adapt=max(candidates)
        trials[tag]={"selection":value,"alpha":-neg_alpha,"adaptive":adapt,"center":center}
    selected=max(trials,key=lambda k:trials[k]["selection"])
    params=trials[selected]
    prob=predictions[selected]
    unseen=prob.copy()
    unseen[ids==gold[:,None]]=np.nan
    out=OUT/"cpu"/key([meta["proxy"],file_sha(Path(__file__)),key(meta)])[:16]
    out.mkdir(parents=True,exist_ok=True)
    xseen=matrix(b,prob,a["dense"],a["V6.3"],a["V8.0"])
    xunseen=matrix(b,unseen,a["dense"],a["V6.3"],a["V8.0"])
    # Nested matching predictions protect each ranking-CV evaluation fold.
    nested=[]
    mk,ds=selected.split("-")
    samples_by_fold=[samples(ids[g],gold[g],b[g],queries[g],local_refs[j],int(ds))
                     for j,g in enumerate(folds)]
    for j,ev in enumerate(folds):
        other=[i for i in range(len(folds)) if i!=j]
        tr=np.concatenate([folds[i] for i in other])
        if mk=="old":
            train_p=prob[tr]
        else:
            blocks=[]
            for i,k in (other,other[::-1]):
                tx,ty=samples_by_fold[k]
                inner=fit(mk,tx,ty)
                g=folds[i]
                blocks.append(score(ids[g],queries[g],local_refs[i],inner,None))
            train_p=np.concatenate(blocks)
        missing=train_p.copy()
        missing[ids[tr]==gold[tr,None]]=np.nan
        design=lambda g,p:matrix(b[g],p,a["dense"][g],a["V6.3"][g],a["V8.0"][g])
        nested.append((tr,ev,design(tr,train_p),design(tr,missing)))
    ranks_cv={}
    for kind in ("logit","hist","lambda"):
        values=[]
        for tr,ev,tx,ux in nested:
            model=ranker_fit(kind,np.r_[tx,ux],np.r_[ids[tr],ids[tr]],np.r_[gold[tr],gold[tr]])
            for x in (xseen,xunseen):
                values.append(v11.measures(identifiers(ranker_predict(kind,model,x[ev]),ids[ev]),gold[ev])["Recall@10"])
        ranks_cv[kind]=float(np.mean(values))
    chosen_rank=max(ranks_cv,key=ranks_cv.get)
    model=ranker_fit(chosen_rank,np.r_[xseen[select],xunseen[select]],np.r_[ids[select],ids[select]],np.r_[gold[select],gold[select]])
    dump(model,out/"ranker.joblib")
    evaluations={}
    for name,values in (("seen",prob),("unseen",unseen)):
        hold_ids=ids[hold]
        scores=corrections(b[hold],values[hold],params["center"],params["alpha"],params["adaptive"])
        pred=identifiers(scores,hold_ids)
        features_matrix=xseen if name=="seen" else xunseen
        learned=identifiers(ranker_predict(chosen_rank,model,features_matrix[hold]),hold_ids)
        old_prob=predictions["old-100"][hold].copy()
        if name=="unseen": old_prob[hold_ids==gold[hold,None]]=np.nan
        use_old=np.isfinite(old_prob)
        old_prob[use_old]=posterior(old_prob[use_old],old_cal)
        old_pred,_=corrected(hold_ids,old_prob,b[hold],"D",.3,old_corrector)
        from tools.v20_promotion import proposal
        order=np.argsort(-b[hold],axis=1,kind="stable")
        gated,_,_=proposal(np.take_along_axis(old_prob,order,axis=1),
            np.take_along_axis(hold_ids,order,axis=1),baseline[hold],"D",.025)
        evaluations[name]={"V19":outcome(old_pred,baseline[hold],gold[hold],hold_ids),
                           "V20":outcome(gated,baseline[hold],gold[hold],hold_ids),
                           "baseline":v11.measures(baseline[hold],gold[hold]),
                           "signed":outcome(pred,baseline[hold],gold[hold],hold_ids),
                           "learned":outcome(learned,baseline[hold],gold[hold],hold_ids),
                           "candidate_recall":{str(k):float((hold_ids[:,:k]==gold[hold,None]).any(1).mean()) for k in (50,100,200,500)}}
        atomic_npz(out/f"{name}.npz",baseline=baseline[hold],signed=pred,learned=learned)
    k,depth=selected.split("-")
    _,_,matcher,cols=predict_match(k,int(depth))
    dump((matcher,cols),out/"matcher.joblib")
    stress=gallery(data,p,hold,bg,3,True)
    stress_p=score(ids[hold],queries[hold],stress,matcher,cols,True)
    stress_pred=identifiers(corrections(b[hold],stress_p,params["center"],params["alpha"],params["adaptive"]),ids[hold])
    stress_metric=outcome(stress_pred,baseline[hold],gold[hold],ids[hold])
    # Classification audit is limited to genuine scored candidates in the holdout gallery.
    use=np.isfinite(prob[hold]); y=(ids[hold]==gold[hold,None])[use]
    classification=quality(y,prob[hold][use],np.ones(len(y),bool))
    from pipelines.common import validation_split
    from pipelines.v10 import CACHE
    from tools.v19_matching import V15,V17
    _,original_val,_=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    _,old_hold=np.array_split(np.random.default_rng(42).permutation(len(original_val)),2)
    independent=~np.isin(data["labels"][original_val[old_hold]],gold)
    original_rows=original_val[old_hold[independent]]
    actual_ids=np.load(Path("artifacts")/CACHE/"validation-500.npy",mmap_mode="r")[old_hold[independent]]
    with np.load(V17/"held-D.npz") as saved: original_rank=saved["candidates"][independent]
    with np.load(V15/"validation-R_top10.npz") as saved: original_short=saved["held_out"][independent]
    actual_q=[data["train"][i]["reviews"] for i in original_rows]
    actual_refs=np.full((len(data["item_ids"]),5,5),np.nan,dtype="f")
    no_duplicates={clean(r["text"]) for row in actual_q for r in row}
    from tools.v16_metadata_memory import index_profiles
    original_train,_,_=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    for item,rows in index_profiles(data,original_train).items():
        allowed=[r for r in rows if clean(r["text"]) not in no_duplicates]
        if len(allowed)>=5: actual_refs[item]=measurements(allowed[:5])
    actual_prob,_=candidate_scores(actual_ids,np.stack([measurements(q) for q in actual_q]),
                                    actual_refs,matcher,cols,True)
    actual_base=base_scores(actual_ids,original_rank,original_short)
    outer=(original_rank[:,9,None]==actual_ids[:,200:]).any(1)
    actual_base[:,200:]=-100
    for i in np.flatnonzero(outer):
        actual_base[i,actual_ids[i]==original_rank[i,9]]=-np.log(10)
    after=identifiers(corrections(actual_base,actual_prob,params["center"],params["alpha"],params["adaptive"]),actual_ids)
    for i in np.flatnonzero(outer):
        p_id=original_rank[i,9]
        after[i]=np.r_[after[i][after[i]!=p_id][:9],p_id]
    actual_gold=data["labels"][original_rows]
    genuine={"queries":len(actual_gold),"baseline":v11.measures(original_rank,actual_gold),
             "signed":outcome(after,original_rank,actual_gold,actual_ids)}
    seen=evaluations["seen"]["signed"]["delta"]; no=evaluations["unseen"]["signed"]["delta"]
    report={"runtime_seconds":time.monotonic()-start,"match_selection":trials,"selected_match":selected,
            "ranker_selection":ranks_cv,"selected_ranker":chosen_rank,"classification":classification,
            "matched_holdout":evaluations,"reference_stress":stress_metric,
            "genuine_unseen":genuine,
            "sensitivity":{str(x):x*seen+(1-x)*no for x in (.2,.3,.4,.46,.5,.6,.7)},
            "decision":"diagnostic_only","submission":None,
            "limitations":"Frozen fixed neural fusion is used for proxy. V15/V17 supervised ranking stages saw original validation products. Signed transfer is also audited on original unseen products disjoint from the proxy. No exact proxy V17-D or final learned-ranking submission is enabled."}
    write_json(out/"report.json",report)
    print(out/"report.json")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
