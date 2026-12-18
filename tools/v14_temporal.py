"""CPU temporal estimators and selection-only temporal reranking."""
import json
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from pipelines import v11
from pipelines.common import configure, load_data, validation_split, write_json, write_submission
from pipelines.ensemble_submit import ranks
from pipelines.v10 import CACHE, atomic_npz, file_sha, key

ROOT=Path("artifacts/V11/ecddfb9944f759be")
ART=Path("artifacts")
EMBED=ART/CACHE/"catalog.npy"
FEATURES=("signed","absolute","normalized","closest","mean_absolute","within_period",
          "dispersion_gap","expected_dispersion","uncertainty","confidence","available")


def dates(rows):
    return np.asarray([[v11.eda.review_year(r.get("timestamp")) for r in row["reviews"]] for row in rows])


def profile(target):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.stack((np.nanmedian(target,axis=1),np.nanstd(target,axis=1)),axis=1)


def estimators(documents,embedding,labeled,target,categories,unseen,valid,truth):
    vec=TfidfVectorizer(min_df=2,max_features=45000,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32)
    # Vocabulary and IDF use catalog metadata only.
    x=vec.fit_transform(documents)
    priors=np.full((len(documents),2,4),np.nan,dtype="f")
    category_oof=np.empty(len(labeled))
    global_oof=np.empty(len(labeled))
    batch_seconds=None

    def predict(train,test,label):
        nonlocal batch_seconds
        ridge=Ridge(alpha=10,solver="lsqr",tol=.001).fit(x[labeled[train]],target[train])
        t=ridge.predict(x[test])
        t[:,1]=np.maximum(t[:,1],0)
        priors[test,0,:2]=t
        priors[test,0,3]=np.asarray(x[test].getnnz(1)).ravel()>0
        gallery=np.ascontiguousarray(embedding[labeled[train]].T)
        for start in tqdm(range(0,len(test),256),desc=label,leave=False):
            tick=time.monotonic()
            rows=test[start:start+256]
            similarity=embedding[rows]@gallery
            neighbors=np.argpartition(similarity,-32,axis=1)[:,-32:]
            values=np.take_along_axis(similarity,neighbors,axis=1)
            weight=np.exp((values-values.max(1,keepdims=True))*10)
            weight/=weight.sum(1,keepdims=True)
            observed=target[train[neighbors]]
            mean=(observed*weight[:,:,None]).sum(1)
            spread=np.sqrt((weight*(observed[:,:,0]-mean[:,0,None])**2).sum(1))
            priors[rows,1,:2]=mean
            priors[rows,1,2]=spread
            priors[rows,1,3]=values.mean(1)
            if batch_seconds is None:
                batch_seconds=time.monotonic()-tick
                print(f"First kNN batch {batch_seconds:.2f}s / {len(rows)}; projected scan approximately {batch_seconds*(len(labeled)+len(unseen))/len(rows):.1f}s excluding indexing.",flush=True)

    def baseline(train,test_categories):
        fallback=float(np.median(target[train,0]))
        groups={}
        for i in train:
            groups.setdefault(categories[i],[]).append(target[i,0])
        values={name:np.median(group) for name,group in groups.items()}
        return fallback,np.array([values.get(name,fallback) for name in test_categories])

    for fold,(train,test) in enumerate(GroupKFold(5).split(labeled,groups=labeled),1):
        predict(train,labeled[test],f"Temporal OOF {fold}/5")
        global_oof[test],category_oof[test]=baseline(train,categories[test])
    oof=priors[labeled,:,:2].copy()
    all_train=np.arange(len(labeled))
    predict(all_train,unseen,"Temporal catalog")
    # Calibrate uncertainty with OOF residuals. kNN also carries local neighbor spread.
    residual=target[:,0,None]-oof[:,:,0]
    calibration=np.maximum(np.median(abs(residual),axis=0),.1)
    priors[:,0,2]=calibration[0]
    priors[:,1,2]=np.hypot(priors[:,1,2],calibration[1])
    fallback,category_valid=baseline(all_train,valid[1])
    def scores(actual,pred,global_pred,cat_pred):
        available=np.isfinite(actual[:,0])
        values={name:float(np.mean(abs(arr[available]-actual[available,0]))*365.25)
                for name,arr in (("text",pred[:,0,0]),("embedding",pred[:,1,0]),
                                 ("global",np.broadcast_to(global_pred,len(actual))),("category_oracle",cat_pred))}
        return {"dated_products":int(available.sum()),"date_mae_days":values,
                "dispersion_mae_days":(np.mean(abs(pred[available,:,1]-actual[available,1,None]),axis=0)*365.25).tolist()}
    return priors,{"oof":scores(target,oof,global_oof,category_oof),
                   "independent":scores(truth,priors[valid[0]],fallback,category_valid),
                   "uncertainty_oof_median_absolute_residual_years":calibration.tolist(),
                   "first_knn_batch_seconds":batch_seconds,
                   "category_baseline":"Uses known validation labels only for benchmarking. Category is not an estimator input."}


def temporal_features(priors,ids,times,selected):
    summary=profile(times)
    groups=[]
    for e in selected:
        p=priors[ids,e]
        signed=summary[:,0,None]-p[:,:,0]
        distances=abs(times[:,None,:]-p[:,:,0,None])
        observed=np.isfinite(distances)
        count=observed.sum(2)
        mean=np.divide(np.nansum(distances,axis=2),count,out=np.full(signed.shape,np.nan),where=count>0)
        closest=np.min(np.where(observed,distances,np.inf),axis=2)
        closest[~count.astype(bool)]=np.nan
        within=np.divide((distances<=p[:,:,2,None]).sum(2),count,out=np.full(signed.shape,np.nan),where=count>0)
        groups.extend((signed,abs(signed),abs(signed)/p[:,:,2],closest,mean,within,
                       abs(summary[:,1,None]-p[:,:,1]),p[:,:,1],p[:,:,2],p[:,:,3],
                       np.isfinite(signed)&np.isfinite(p[:,:,2])))
    return np.stack(groups,axis=-1).astype("f")


def interval(base,new,gold):
    d=(new==gold[:,None]).any(1).astype(int)-(base==gold[:,None]).any(1)
    rng=np.random.default_rng(42)
    sample=np.concatenate([d[rng.integers(len(d),size=(250,len(d)))].mean(1) for _ in range(16)])
    return np.quantile(sample,[.025,.975]).tolist()


def by_period(times,base,pred,gold):
    year=profile(times)[:,0]
    masks={"before_2014":year<2014,"2014_2017":(year>=2014)&(year<2018),
           "2018_or_later":year>=2018,"missing":~np.isfinite(year)}
    return {k:dict(queries=int(v.sum()),**v11.paired(pred[v],gold[v],base[v]))
            for k,v in masks.items() if v.any()}


def fit_rank(x,ids,gold,fit_rows,predict_rows,base,weight,kind):
    y=(ids==gold[:,None]).astype("i1")
    model=v11.fit(x[fit_rows],y[fit_rows],kind)
    return model,v11.blend(ids[predict_rows],v11.predict(model,x[predict_rows]),base[predict_rows],weight)


def run():
    start=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42,TOP_K=10))
    old=json.loads((ROOT/"report.json").read_text())
    trial=old["selected"][0]
    depth,kind,family,weight=(trial[k] for k in ("depth","kind","family","weight"))
    data=load_data(Path("."))
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    if split!=old["identity"]["split"] or any(file_sha(Path(n))!=d for n,d in old["identity"]["data"].items()):
        raise ValueError("V11 inputs differ")
    ids,scores,cfg=v11.sources(Path("."),ART,data,val,split,False)
    if v11.key_digest(ids)!=old["identity"]["candidates"] or any(v11.key_digest(a)!=old["identity"]["validation_scores"][m] for m,a in scores.items()):
        raise ValueError("V11 scores or candidates differ")
    gold=data["labels"][val]
    ids=ids[:,:depth]
    names=json.loads((ROOT/"validation/features.json").read_text())
    x,base,names=v11.design(ROOT/"validation",names,ids,scores,cfg,depth,family)
    train_ids=data["labels"][train]
    targets=profile(dates([data["train"][i] for i in train]))
    categories=np.asarray(data["categories"])
    tt=dates([data["train"][i] for i in val])
    eligible=np.isfinite(targets[:,0])
    if len(set(train_ids))!=len(train_ids) or set(train_ids)&set(gold):
        raise ValueError("Unexpected original product grouping")
    identity={"source":file_sha(Path(__file__)),"v11":file_sha(ROOT/"report.json"),"catalog_vectors":file_sha(EMBED),"split":split}
    out=ART/"V14"/key(identity)[:16]
    out.mkdir(parents=True,exist_ok=True)
    order=np.random.default_rng(42).permutation(len(ids))
    select,hold=np.array_split(order,2)
    baseline_model,baseline=fit_rank(x,ids,gold,select,hold,base,weight,kind)
    with np.load(ROOT/f"held-{depth}-{family}-{kind}-{weight}.npz") as saved:
        if not np.array_equal(saved["rows"],hold) or not np.array_equal(saved["candidates"],baseline):
            raise ValueError("V11 baseline reproduction failed")
    coverage=x[:,:,names.index("D_temporal_compatibility_available")]>0
    old_signal=x[:,:,names.index("D_temporal_compatibility")]
    audit={"covered_pairs":int(coverage.sum()),"pairs":coverage.size,"queries_with_coverage":int(coverage.any(1).sum()),
           "covered_gold_pairs":int((coverage&(ids==gold[:,None])).sum()),
           "covered_score_std":float(old_signal[coverage].std()) if coverage.any() else None,
           "nonzero_pairs":int(np.count_nonzero(old_signal)),
           "split_count":int(baseline_model.booster_.feature_importance("split")[names.index("D_temporal_compatibility")])}
    print("V11 exact baseline reproduced; old temporal audit",audit,flush=True)
    cache=out/"profiles.npz"
    if cache.exists():
        with np.load(cache,allow_pickle=False) as z:
            priors=z["priors"]
        quality=json.loads((out/"estimators.json").read_text())
    else:
        embeddings=np.load(EMBED,mmap_mode="r",allow_pickle=False)
        if embeddings.shape!=(len(data["item_ids"]),768):
            raise ValueError("Catalog vector shape differs")
        labeled=train_ids[eligible]
        unseen=np.setdiff1d(np.arange(len(embeddings)),labeled)
        with threadpool_limits(limits=2,user_api="blas"):
            priors,quality=estimators(data["documents"],embeddings,labeled,targets[eligible],
                                      categories[train][eligible],unseen,(gold,categories[val]),profile(tt))
        write_json(out/"estimators.json",quality)
        atomic_npz(cache,priors=priors)
    models={"A":(),"B":(0,),"C":(1,),"D":(0,1)}
    comparisons={}
    for label,chosen in models.items():
        begin=time.monotonic()
        m=np.concatenate((x,temporal_features(priors,ids,tt,chosen)),axis=2) if chosen else x
        oof=np.empty((len(select),10),dtype=ids.dtype)
        for tr,ev in GroupKFold(3).split(select,groups=gold[select]):
            _,oof[ev]=fit_rank(m,ids,gold,select[tr],select[ev],base,weight,kind)
        comparisons[label]={"selection":v11.measures(oof,gold[select]),"seconds":time.monotonic()-begin}
        print(label,"selection",comparisons[label],flush=True)
    selected=max(models,key=lambda k:(comparisons[k]["selection"]["Recall@10"],comparisons[k]["selection"]["MRR@10"]))
    print("Selection locked:",selected,flush=True)
    for label,chosen in models.items():
        m=np.concatenate((x,temporal_features(priors,ids,tt,chosen)),axis=2) if chosen else x
        model,pred=fit_rank(m,ids,gold,select,hold,base,weight,kind)
        cols=names+[f"{e}_{f}" for e in chosen for f in FEATURES]
        comparisons[label].update(held_out=v11.paired(pred,gold[hold],baseline),ci95=interval(baseline,pred,gold[hold]),
                                  by_period=by_period(tt[hold],baseline,pred,gold[hold]),
                                  importance=dict(zip(cols,model.booster_.feature_importance("gain").tolist())))
        atomic_npz(out/f"held-{label}.npz",candidates=pred,rows=hold)
    results={"identity":identity,"old_temporal_audit":audit,"estimators":quality,"comparisons":comparisons,"selected":selected,
             "availability":{str(e):float(np.isfinite(priors[ids,e,0]).mean()) for e in (0,1)}}
    results["decision"]="retain_v11"
    results["runtime_seconds"]=time.monotonic()-start
    write_json(out/"report.json",results)
    if selected!="A" and comparisons[selected]["ci95"][0]>0:
        chosen=models[selected]
        m=np.concatenate((x,temporal_features(priors,ids,tt,chosen)),axis=2)
        model=v11.fit(m,(ids==gold[:,None]).astype("i1"),kind)
        del m,x
        model.booster_.save_model(str(out/"selected.txt"))
        test,test_scores,test_cfg=v11.sources(Path("."),ART,data,val,split,True)
        frozen=ROOT/"test-e74427355307c3d8"
        cached_names=json.loads((frozen/"features.json").read_text())
        cols=[i for i,n in enumerate(cached_names) if n[0]<=family]
        all_times=dates(data["test"])
        rows=[]
        for i in tqdm(range(0,len(test),16),desc="V14 FINAL"):
            c=test[i:i+16,:depth]
            nn,b,_=v11.neural(c,{n:v[i:i+16] for n,v in test_scores.items()},test_cfg)
            with np.load(frozen/f"{i:06}.npz") as part:
                z=np.concatenate((nn,part["x"][:,:depth,cols],temporal_features(priors,c,all_times[i:i+16],chosen)),axis=2)
            rows.append(v11.blend(c,v11.predict(model,z),b,weight))
        dest=out/"selected"/"2022320108_final.csv"
        if not dest.exists():
            write_submission(dest,data["test_ids"],np.vstack(rows),data["item_ids"])
        results.update(decision="generated",submission=str(dest),runtime_seconds=time.monotonic()-start)
        write_json(out/"report.json",results)
    print(out/"report.json",results["decision"],flush=True)


if __name__=="__main__":
    run()
