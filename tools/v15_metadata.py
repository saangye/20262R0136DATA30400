"""Local probabilistic metadata experiments and cached-score submissions."""
import json
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from pipelines import v11
from pipelines.common import configure, load_data, validation_split, write_json, write_submission
from pipelines.ensemble_submit import ranks
from pipelines.v10 import atomic_npz, file_sha, key
from tools.v14_temporal import ART, ROOT, EMBED, dates, profile, temporal_features, interval, by_period

PREV=ART/"V14/426211e69dd67a67"


def review_targets(rows):
    result=[]
    for row in rows:
        fields=[]
        for name in ("rating","helpful_vote","verified_purchase"):
            value=[float(r[name]) for r in row["reviews"] if isinstance(r.get(name),(int,float))]
            if name=="helpful_vote":
                value=np.log1p(np.maximum(value,0))
            fields.append(float(np.mean(value)) if len(value) else np.nan)
        result.append(fields)
    return np.asarray(result,dtype=np.float32)


def learn(data,train,val,embedding,priors):
    ids=data["labels"][train]
    gold=data["labels"][val]
    rows=[data["train"][i] for i in train]
    t=profile(dates(rows))[:,0]
    meta=review_targets(rows)
    cats=np.asarray(data["categories"])[train]
    x=TfidfVectorizer(min_df=3,max_features=30000,sublinear_tf=True,dtype=np.float32).fit_transform(data["documents"])
    low=TruncatedSVD(n_components=24,n_iter=3,random_state=42).fit_transform(x)
    emb=TruncatedSVD(n_components=24,n_iter=3,random_state=42).fit_transform(embedding)
    rep=np.column_stack((low,emb)).astype("f")
    output=np.full((len(rep),8),np.nan,dtype="f")
    baseline=np.zeros((len(ids),3),"f")
    splits=list(GroupKFold(4).split(ids,groups=ids))
    splits.append((np.arange(len(ids)),None))
    for fold,(tr,ev) in enumerate(splits,1):
        start=time.monotonic()
        dst=np.setdiff1d(np.arange(len(rep)),ids) if ev is None else ids[ev]
        observed=tr[np.isfinite(t[tr])]
        models=[HistGradientBoostingRegressor(loss=loss,quantile=q,max_iter=65,max_leaf_nodes=15,
                    l2_regularization=5,random_state=42)
                for loss,q in (("squared_error",None),("quantile",.15),("quantile",.85))]
        for j,model in enumerate(models):
            model.fit(rep[ids[observed]],t[observed])
            output[dst,j]=model.predict(rep[dst])
        cat=MultinomialNB(alpha=.1).fit(x[ids[observed]],cats[observed])
        means=np.asarray([np.mean(t[observed][cats[observed]==c]) for c in cat.classes_])
        for i in range(0,len(dst),512):
            block=dst[i:i+512]
            output[block,3]=cat.predict_proba(x[block])@means
        for j in range(3):
            take=tr[np.isfinite(meta[tr,j])]
            model=Ridge(alpha=15,solver="lsqr").fit(x[ids[take]],meta[take,j])
            vector=Ridge(alpha=15,solver="lsqr").fit(emb[ids[take]],meta[take,j])
            est=.7*model.predict(x[dst])+.3*vector.predict(emb[dst])
            output[dst,4+j]=np.clip(est,meta[take,j].min(),meta[take,j].max())
            if ev is not None:
                baseline[ev,j]=np.median(meta[take,j])
        print(f"Metadata estimator fold {fold}/5: {time.monotonic()-start:.1f}s",flush=True)
    output[:,7]=.55*priors[:,0,0]+.20*output[:,0]+.15*priors[:,1,0]+.10*output[:,3]
    test_t=profile(dates([data["train"][i] for i in val]))[:,0]
    test_meta=review_targets([data["train"][i] for i in val])
    def mae(a,b): return float(np.nanmean(abs(a-b)))
    errors={}
    for name,p in (("point",priors[:,0,0]),("nonlinear",output[:,0]),("category_soft",output[:,3]),
                   ("quantile_center",output[:,1:3].mean(1)),("ensemble",output[:,7])):
        errors[name]={"oof_mae_days":365.25*mae(t,p[ids]),"validation_mae_days":365.25*mae(test_t,p[gold])}
    retained=[]
    for j,name in enumerate(("rating","log_helpful","verified")):
        oof=mae(meta[:,j],output[ids,4+j])
        prior=mae(meta[:,j],baseline[:,j])
        if oof<.99*prior:
            retained.append(j)
        errors[name]={"oof_mae":oof,"oof_global_mae":prior,
                      "validation_mae":mae(test_meta[:,j],output[gold,4+j]),
                      "validation_global_mae":mae(test_meta[:,j],np.nanmedian(meta[:,j]))}
    lo,hi=np.sort(output[gold,1:3],axis=1).T
    errors["interval_15_85"]={"validation_coverage":float(np.mean((test_t>=lo)&(test_t<=hi))),
                              "mean_width_days":float((hi-lo).mean()*365.25)}
    return output,errors,retained


def extra_features(product,pri,ids,times,metadata,keep):
    p=product[ids]
    low=np.minimum(p[:,:,1],p[:,:,2])
    high=np.maximum(p[:,:,1],p[:,:,2])
    sigma=np.maximum((high-low)/2.073,.25)
    gap=times[:,None,:]-p[:,:,7,None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        likelihood=np.nanmean(-.5*(gap/sigma[:,:,None])**2-np.log(sigma[:,:,None]),axis=2)
        robust=np.nanmedian(abs(gap),axis=2)
        observed=np.isfinite(gap)
        interval=((times[:,None,:]>=low[:,:,None])&(times[:,None,:]<=high[:,:,None])).sum(2)/np.maximum(observed.sum(2),1)
    vals=[likelihood,robust,interval,sigma,p[:,:,0]-pri[ids,0,0],p[:,:,3]-pri[ids,0,0]]
    for j in keep:
        d=metadata[:,j,None]-p[:,:,4+j]
        vals.extend((d,abs(d),np.isfinite(d)))
    return np.stack(vals,axis=2).astype("f")


def relative(extra,neural_base):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        ll=extra[:,:,0]
        rank=ranks(np.nan_to_num(ll,nan=-1e6))
        return np.stack((ll-np.nanmax(ll,axis=1,keepdims=True),rank/ll.shape[1],
                         abs(rank-neural_base)/ll.shape[1],extra[:,:,2]/(1+neural_base)),axis=2).astype("f")


def fit(x,y,kind):
    if kind=="base":
        return v11.fit(x,y,"lambdarank")
    if kind=="cat":
        from catboost import CatBoostRanker,Pool
        model=CatBoostRanker(iterations=150,depth=5,learning_rate=.05,loss_function="YetiRank",
                             thread_count=1,random_seed=42,verbose=False,allow_writing_files=False)
        model.fit(Pool(x.reshape(-1,x.shape[-1]),label=y.ravel(),group_id=np.repeat(np.arange(len(y)),y.shape[1])))
        return model
    from lightgbm import LGBMRanker
    model=LGBMRanker(objective="lambdarank",lambdarank_truncation_level=11,n_estimators=140,
                    num_leaves=23,max_depth=5,min_child_samples=120,reg_lambda=18,learning_rate=.04,
                    n_jobs=1,random_state=42,verbosity=-1,deterministic=True,force_col_wise=True)
    return model.fit(x.reshape(-1,x.shape[-1]),y.ravel(),group=np.full(len(y),y.shape[1]))


def predict(model,x,kind):
    if kind=="cat":
        return model.predict(x.reshape(-1,x.shape[-1]),thread_count=1).reshape(x.shape[:2])
    return v11.predict(model,x)


def rank_score(score):
    return 1/(20+ranks(score))


def top(ids,score):
    return np.take_along_axis(ids,np.argsort(-score,axis=1,kind="stable")[:,:10],axis=1)


def main():
    started=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42,TOP_K=10))
    old=json.loads((ROOT/"report.json").read_text())
    previous=json.loads((PREV/"report.json").read_text())
    data=load_data(Path("."))
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    if split!=old["identity"]["split"] or any(file_sha(Path(n))!=h for n,h in old["identity"]["data"].items()):
        raise ValueError("Dataset differs")
    ids,scores,cfg=v11.sources(Path("."),ART,data,val,split,False)
    if v11.key_digest(ids)!=old["identity"]["candidates"] or any(v11.key_digest(a)!=old["identity"]["validation_scores"][m] for m,a in scores.items()):
        raise ValueError("Validation candidate or score cache differs")
    gold=data["labels"][val]
    y=(ids==gold[:,None]).astype("i1")
    with np.load(PREV/"profiles.npz",allow_pickle=False) as z:
        pri=z["priors"]
    names=json.loads((ROOT/"validation/features.json").read_text())
    x,base,_=v11.design(ROOT/"validation",names,ids,scores,cfg,200,"D")
    val_rows=[data["train"][i] for i in val]
    times=dates(val_rows)
    meta=review_targets(val_rows)
    order=np.random.default_rng(42).permutation(len(ids))
    select,hold=np.array_split(order,2)
    xb=np.concatenate((x,temporal_features(pri,ids,times,(0,))),axis=2)
    model=fit(xb[select],y[select],"base")
    reference=top(ids[hold],rank_score(predict(model,xb[hold],"base")))
    del xb,model
    with np.load(PREV/"held-B.npz") as z:
        if not np.array_equal(z["rows"],hold) or not np.array_equal(z["candidates"],reference):
            raise ValueError("V14-B reproduction failed")
    print("V14-B exact held-out prediction parity",flush=True)
    identity=[file_sha(Path(__file__)),file_sha(PREV/"report.json"),file_sha(EMBED),split]
    out=ART/"V15"/key(identity)[:16]
    out.mkdir(parents=True,exist_ok=True)
    stored=out/"metadata.npz"
    if not stored.exists():
        with threadpool_limits(limits=2):
            product,quality,keep=learn(data,train,val,np.load(EMBED,mmap_mode="r"),pri)
        write_json(out/"estimator_metrics.json",{"quality":quality,"retained":keep})
        atomic_npz(stored,product=product)
    else:
        with np.load(stored) as z: product=z["product"]
        record=json.loads((out/"estimator_metrics.json").read_text())
        quality,keep=record["quality"],record["retained"]

    def features(label,shared,candidate,timestamp,review_meta,ensemble_rank):
        basic=(0,1) if label=="D" else (0,)
        parts=[shared,temporal_features(pri,candidate,timestamp,basic)]
        if label in ("P","R"):
            extras=extra_features(product,pri,candidate,timestamp,review_meta,keep)
            parts.append(extras)
            if label=="R":
                parts.append(relative(extras,ensemble_rank))
        return np.concatenate(parts,axis=2)

    specs={"B":("B","base"),"D":("D","base"),"P":("P","base"),
           "R":("R","base"),"R_top10":("R","top")}
    try:
        import catboost
    except ImportError as err:
        catboost_status=str(err)
    else:
        specs["P_cat"]=("P","cat")
        catboost_status=catboost.__version__
    oof={}
    hold_score={}
    for name,(variant,kind) in specs.items():
        tick=time.monotonic()
        cache=out/f"validation-{name}.npz"
        if cache.exists():
            with np.load(cache) as z: oof[name],hold_score[name]=z["selection"],z["held_out"]
        else:
            m=features(variant,x,ids,times,meta,base)
            oof[name]=np.empty((len(select),200),dtype="f")
            for fold,(tr,ev) in enumerate(GroupKFold(3).split(select,groups=gold[select]),1):
                model=fit(m[select[tr]],y[select[tr]],kind)
                oof[name][ev]=rank_score(predict(model,m[select[ev]],kind))
                print(f"{name} fold {fold}/3 {time.monotonic()-tick:.1f}s",flush=True)
            model=fit(m[select],y[select],kind)
            hold_score[name]=rank_score(predict(model,m[hold],kind))
            atomic_npz(cache,selection=oof[name],held_out=hold_score[name])
            del m,model
    if not np.array_equal(top(ids[hold],hold_score["D"]),np.load(PREV/"held-D.npz")["candidates"]):
        raise ValueError("V14-D reproduction failed")
    selection_metrics=lambda score:v11.measures(top(ids[select],score),gold[select])
    def metric_order(row): return row["Recall@10"],row["MRR@10"]
    best_new=max((k for k in specs if k not in ("B","D")),key=lambda k:metric_order(selection_metrics(oof[k])))
    partner=max(("B","D"),key=lambda k:metric_order(selection_metrics(oof[k])))
    mix={best_new:.65,partner:.35}
    oof["fusion"]=sum(w*oof[k] for k,w in mix.items())
    hold_score["fusion"]=sum(w*hold_score[k] for k,w in mix.items())
    metrics={name:{"selection":selection_metrics(score)} for name,score in oof.items()}
    best=max(metrics,key=lambda k:metric_order(metrics[k]["selection"]))
    allow=[k for k in (best_new,"fusion") if metric_order(metrics[k]["selection"])>metric_order(metrics["B"]["selection"])]
    predeclared=list(dict.fromkeys(["D",*allow]))
    for name,row in metrics.items():
        pred=top(ids[hold],hold_score[name])
        difficulty=ranks(base[hold]*-1)  # base already contains ensemble ranks
        gold_rank=(difficulty*y[hold]).sum(1)
        masks={"ensemble_1_5":(gold_rank>0)&(gold_rank<=5),"ensemble_6_10":(gold_rank>=6)&(gold_rank<=10),
               "ensemble_11_20":(gold_rank>=11)&(gold_rank<=20),"ensemble_21_plus":gold_rank>20,"missing":gold_rank==0}
        row.update(held_out=v11.paired(pred,gold[hold],reference),ci95=interval(reference,pred,gold[hold]),
                   by_period=by_period(times[hold],reference,pred,gold[hold]),
                   by_difficulty={k:dict(queries=int(mask.sum()),**v11.paired(pred[mask],gold[hold][mask],reference[mask]))
                                  for k,mask in masks.items() if mask.any()})
    chosen=["D"]+[k for k in allow if metrics[k]["held_out"]["delta"]>0]
    results={"identity":identity,"estimators":quality,"retained_metadata":keep,"catboost":catboost_status,
             "metrics":metrics,"best_selection":best,"fusion":mix,"predeclared_submission_candidates":predeclared,
             "history_note":"Reused historical holdout. Public Kaggle scores were not used for selection.",
             "validation_seconds":time.monotonic()-started,"submissions":{}}
    write_json(out/"report.json",results)

    test,test_scores,test_cfg=v11.sources(Path("."),ART,data,val,split,True)
    frozen=ROOT/"test-e74427355307c3d8"
    tn=json.loads((frozen/"features.json").read_text())
    cols=[i for i,n in enumerate(tn) if n[0]<="D"]
    td=dates(data["test"])
    tm=review_targets(data["test"])
    expanded=set(chosen)-{"fusion"}
    if "fusion" in chosen: expanded.update(mix)
    final={}
    for name in sorted(expanded):
        path=out/f"final-{name}.npy"
        if not path.exists():
            variant,kind=specs[name]
            m=features(variant,x,ids,times,meta,base)
            model=fit(m,y,kind)
            del m
            if kind=="cat": model.save_model(str(out/f"{name}.cbm"))
            else: model.booster_.save_model(str(out/f"{name}.txt"))
            batches=[]
            for i in tqdm(range(0,len(test),16),desc=f"FINAL {name}"):
                c=test[i:i+16]
                nn,b,_=v11.neural(c,{n:v[i:i+16] for n,v in test_scores.items()},test_cfg)
                with np.load(frozen/f"{i:06}.npz") as part:
                    features_test=features(variant,np.concatenate((nn,part["x"][:,:,cols]),axis=2),c,td[i:i+16],tm[i:i+16],b)
                batches.append(predict(model,features_test,kind).astype("f"))
            raw=np.vstack(batches)
            tmp=out/f".{path.name}"
            np.save(tmp,raw)
            tmp.replace(path)
        final[name]=rank_score(np.load(path,mmap_mode="r"))
    atomic_npz(out/"final-alignment.npz",candidates=test,query_ids=np.asarray(data["test_ids"]),
               catalog_item_ids=np.asarray(data["item_ids"]))
    hashes=set()
    for name in chosen:
        score=sum(w*final[k] for k,w in mix.items()) if name=="fusion" else final[name]
        pred=top(test,score)
        digest=v11.key_digest(pred)
        if digest in hashes:
            continue
        hashes.add(digest)
        dest=out/name/"2022320108_final.csv"
        if not dest.exists(): write_submission(dest,data["test_ids"],pred,data["item_ids"])
        results["submissions"][name]=str(dest)
    results["runtime_seconds"]=time.monotonic()-started
    write_json(out/"report.json",results)
    print(out/"report.json",flush=True)


if __name__=="__main__":
    main()
