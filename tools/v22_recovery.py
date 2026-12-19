"""CPU-only missing-aware reranking and historical submission recovery."""
import csv
import json
from pathlib import Path
import time

from joblib import load
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.model_selection import GroupKFold

from pipelines import v11
from pipelines.common import validation_split, write_json, write_submission
from pipelines.ensemble_submit import ranks, rank_predictions
from pipelines.final_score_cache import load_bundle
from pipelines.v10 import CACHE, atomic_npz, file_sha, key
from tools.v13_memory import clean
from tools.v19_matching import V15,V17,base_scores,corrected,posterior
from tools.v20_promotion import proposal
from tools.v21_cpu import (corrections,gallery,identifiers,matrix,rank_score,ranker_fit,
                           ranker_predict,read_bundle,references,score)
from tools.v21_neural import dataset
from tools.v16_metadata_memory import adjust,compatibility,index_profiles,measurements,profile_array

ART=Path("artifacts")
V21=ART/"V21/cpu/521bbd06f423f956"
V19=ART/"V19/0112e550b18e6c8b"
V20=ART/"V20/8335aeebc5a1dd4c"
V16=ART/"V16/6b153b114907b449"


def masked_matrix(b,p,dense,a,z):
    d=dense.copy()
    d[:,200:]=np.nan
    x=matrix(b,p,d,a,z)
    relative=np.full((*b.shape,2),np.nan,dtype="f")
    for j,s in enumerate((a,z)):
        relative[:,:200,j]=(s-s.mean(1,keepdims=True))/np.maximum(s.std(1,keepdims=True),1e-6)
    depth=np.broadcast_to(np.arange(1,b.shape[1]+1),b.shape)
    return np.concatenate((x,relative,depth[:,:,None]/500,(depth[:,:,None]>200)),axis=2).astype("f")


def baseline_csv(path,queries,lookup):
    with path.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    if [r["query_id"] for r in rows]!=queries: raise ValueError(f"Query order differs: {path}")
    return np.asarray([[lookup[r[f"item_id_{j}"]] for j in range(1,11)] for r in rows],dtype="i4")


def fusion(ids,anchor,pred,w,mode):
    light=ranks(pred)
    if mode=="weighted":
        z=(pred-pred.mean(1,keepdims=True))/np.maximum(pred.std(1,keepdims=True),1e-6)
        return identifiers(anchor+w*np.clip(z,-3,3),ids)
    rank=ranks(anchor)
    sh=(1-w)/(20+rank)+w/(20+light)
    if mode=="top20": sh[rank>20]=-1
    if mode=="gate":
        eligible=(rank<=20)&(light<=10)
        sh=1/(20+rank)+w*np.where(eligible,1/(20+light),0)
    return identifiers(sh,ids)


def protect(ids,pred,base):
    outer=(base[:,9,None]==ids[:,200:]).any(1)
    for i in np.flatnonzero(outer):
        p=base[i,9]
        pred[i]=np.r_[pred[i][pred[i]!=p][:9],p]
    return pred


def main():
    started=time.monotonic()
    data=dataset()
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    imported,a,meta=read_bundle(data)
    report21=json.loads((V21/"report.json").read_text())
    matcher,cols=load(V21/"matcher.joblib")
    param=report21["match_selection"][report21["selected_match"]]
    identity=[file_sha(Path(__file__)),file_sha(V21/"report.json"),key(meta)]
    out=ART/"V22"/key(identity)[:16]
    out.mkdir(parents=True,exist_ok=True)
    report={"identity":identity,"A":"blocked: no aligned 5-review test query embeddings or cosine cache at 201–500",
            "submissions":{},"validation":{}}
    if (out/"report.json").exists():
        report=json.loads((out/"report.json").read_text())
    lookup={v:i for i,v in enumerate(data["item_ids"])}
    queries=data["test_ids"]
    v21c=baseline_csv(ART/"V21/V21-C/2022320108_final.csv",queries,lookup)
    v17=baseline_csv(V17/"2022320108_final.csv",queries,lookup)
    known={v11.key_digest(v21c):"V21-C",v11.key_digest(v17):"V17-D"}
    # Deduplicate against earlier submissions with the same query mapping.
    for root in ("V14","V15","V21","V22"):
        for path in (ART/root).rglob("2022320108_final.csv"):
            known.setdefault(v11.key_digest(baseline_csv(path,queries,lookup)),str(path))
    def save(name,rows,validation,reason,tick):
        digest=v11.key_digest(rows.astype("i4"))
        dest=out/name/"2022320108_final.csv"
        if digest in known and known[digest]!=str(dest):
            report.setdefault("duplicates",{})[name]=known[digest]
        else:
            if not dest.exists(): write_submission(dest,queries,rows,data["item_ids"])
            else:
                if not np.array_equal(baseline_csv(dest,queries,lookup),rows):
                    raise ValueError("Existing V22 result differs")
            known[digest]=str(dest)
            report["submissions"][name]={"path":str(dest.resolve()),"validation":validation,"previous_reason":reason,
                                         "seconds":time.monotonic()-tick}
        write_json(out/"report.json",report)
        print(name,flush=True)

    with np.load(V17/"final-scores.npz",allow_pickle=False) as z:
        ids,light=z["candidates"],z["lightweight"]
        assert z["query_ids"].tolist()==queries and z["catalog_item_ids"].tolist()==data["item_ids"]
    directory=ART/"V6.3/69c6632b070bd37c/final-depth-200/test-3f175c4a9517df20"
    _,q,i,c,bert,cos=load_bundle(directory)
    assert q==queries and i==data["item_ids"] and np.array_equal(c,ids[:,:200])
    _,q,i,c,electra,_=load_bundle(ART/"V8.0/ee9ea5647157b721/final-depth-200/test-3f175c4a9517df20")
    assert q==queries and i==data["item_ids"] and np.array_equal(c,ids[:,:200])
    raw=np.load(V15/"final-R_top10.npy",mmap_mode="r")
    b17=base_scores(ids,v17,raw)
    outer=(v17[:,9,None]==ids[:,200:]).any(1)
    b17[:,200:]=-100
    for j in np.flatnonzero(outer): b17[j,ids[j]==v17[j,9]]=-np.log(10)
    reports={v:json.loads((p/"report.json").read_text()) for v,p in (("V16",V16),("V19",V19),("V20",V20))}
    pool=index_profiles(data,train)
    test=[r["reviews"] for r in data["test"]]
    forbidden={clean(r["text"]) for rows in test for r in rows}
    pool={p:[r for r in rows if clean(r["text"]) not in forbidden] for p,rows in pool.items()}
    refs=np.full((len(lookup),5,5),np.nan,dtype="f")
    for p,rows in pool.items():
        if len(rows)>=5: refs[p]=measurements(rows[:5])
    qmeta=np.stack([measurements(r) for r in test])
    stage=time.monotonic()
    cache=out/"test-matching.npy"
    if not cache.exists():
        matching=score(ids,qmeta,refs,matcher,cols,True)
        tmp=out/".test-matching.npy";np.save(tmp,matching);tmp.replace(cache)
    matching=np.load(cache,mmap_mode="r")
    print(f"Test matcher ready in {time.monotonic()-stage:.1f}s",flush=True)

    # Recover historical variants using their locked settings and original baselines.
    for mode in ("D","C","B"):
        tick=time.monotonic()
        old,oldcols,cal,corrector=load(V19/f"correction-{mode}.joblib")
        # The V21-C matcher uses the same V19-D fitted classifier.
        same=mode=="D" and np.array_equal(matcher[-1].coef_,old[-1].coef_)
        p=np.array(matching) if same else score(ids,qmeta,refs,old,oldcols,True)
        mask=np.isfinite(p);p[mask]=posterior(p[mask],cal)
        locked=reports["V19"]["comparisons"][mode]
        result,_=corrected(ids,p,b17,mode,locked["weight"],corrector)
        save("V19-"+mode,protect(ids,result,v17),locked,"Unseen degradation",tick)
        if mode=="D":
            permutation=np.column_stack((np.argsort(-raw,axis=1,kind="stable"),
                                        200+np.argsort(-light[:,200:],axis=1,kind="stable")))
            ordering=np.take_along_axis(ids,permutation,axis=1)
            probs=np.take_along_axis(p,permutation,axis=1)
            for gate in ("B","C","D"):
                locked20=reports["V20"]["results"][gate]
                result,_,_=proposal(probs,ordering,v17,gate,locked20["threshold"])
                save("V20-"+gate,result,locked20,"No strong matched neural validation",tick)
    del light,b17

    tick=time.monotonic()
    with np.load(ART/"V14/426211e69dd67a67/profiles.npz") as z: expected=z["priors"][:,0,0]
    with np.load(V15/"metadata.npz") as z: expected=.75*expected+.25*z["product"][:,3]
    stats=profile_array(pool,len(lookup))
    v15=baseline_csv(V15/"R_top10/2022320108_final.csv",queries,lookup)
    results={m:[] for m in "BCD"}
    for start in range(0,len(ids),128):
        sl=slice(start,start+128); c=ids[sl,:200]
        f=compatibility(test[sl],c,stats,expected)
        baseline=1/(20+ranks(raw[sl]))
        for m in results:
            results[m].append(identifiers(adjust(baseline,f,m,reports["V16"]["proxy"][m]["weight"]),c))
    for m,parts in results.items():
        save("V16-"+m,np.vstack(parts),{"proxy":reports["V16"]["proxy"][m],
             "unseen":reports["V16"]["unseen_standard"][m]},"Unseen degradation",tick)
    del stats,results,pool,v15

    # Missing-aware model. All estimates fitted only on proxy selection products.
    tick=time.monotonic()
    selection=np.flatnonzero([r["partition"]=="selection" for r in imported["rows"]])
    hold=np.flatnonzero([r["partition"]=="holdout" for r in imported["rows"]])
    gold=np.array([r["gold"] for r in imported["rows"]])
    query=np.stack([measurements([data["train"][r["row"]]["reviews"][j] for j in r["query_reviews"]]) for r in imported["rows"]])
    bg=references(data,imported)
    folds=[selection[ev] for _,ev in GroupKFold(3).split(selection,groups=gold[selection])]
    proxy_prob=np.empty(a["ids"].shape,dtype="f")
    for k,g in enumerate([*folds,hold]):
        ref=gallery(data,imported,g,bg,k,True)
        proxy_prob[g]=score(a["ids"][g],query[g],ref,matcher,cols,True)
    no=proxy_prob.copy()
    no[a["ids"]==gold[:,None]]=np.nan
    proxy_base=rank_score(a["ids"],a["dense"],a["V6.3"],a["V8.0"])
    x=[masked_matrix(proxy_base,p,a["dense"],a["V6.3"],a["V8.0"]) for p in (proxy_prob,no)]
    configs=(("weighted",.075),("rrf",.15),("top20",.22),("gate",.05))
    cv={str(k):[] for k in configs}
    for ev in folds:
        tr=np.setdiff1d(selection,ev)
        model=ranker_fit("lambda",np.r_[x[0][tr],x[1][tr]],np.r_[a["ids"][tr],a["ids"][tr]],np.tile(gold[tr],2))
        for matrix,pp in zip(x,(proxy_prob,no)):
            anchor=corrections(proxy_base[ev],pp[ev],param["center"],param["alpha"],param["adaptive"])
            learned=ranker_predict("lambda",model,matrix[ev])
            for mode,w in configs:
                cv[str((mode,w))].append(v11.measures(fusion(a["ids"][ev],anchor,learned,w,mode),gold[ev])["Recall@10"])
    chosen=sorted(configs,key=lambda k:np.mean(cv[str(k)]),reverse=True)[:2]
    model=ranker_fit("lambda",np.r_[x[0][selection],x[1][selection]],np.r_[a["ids"][selection],a["ids"][selection]],np.tile(gold[selection],2))
    model.booster_.save_model(str(out/"missing-aware.txt"))
    validation={}
    for index,name in enumerate(("seen","unseen")):
        pp=(proxy_prob,no)[index]
        anchor=corrections(proxy_base[hold],pp[hold],param["center"],param["alpha"],param["adaptive"])
        pred=ranker_predict("lambda",model,x[index][hold])
        validation[name]={"B":v11.measures(identifiers(pred,a["ids"][hold]),gold[hold]),
                          "proxy_C_baseline":v11.measures(identifiers(anchor,a["ids"][hold]),gold[hold]),
                          **{mode:v11.measures(fusion(a["ids"][hold],anchor,pred,w,mode),gold[hold]) for mode,w in chosen}}
    report["validation"].update(proxy=validation,selection_cv={k:float(np.mean(v)) for k,v in cv.items()},selected=chosen)
    del x
    pieces={"V22-B":[],**{"V22-C-"+m:[] for m,w in chosen}}
    for start in range(0,len(ids),128):
        sl=slice(start,start+128); c=ids[sl]
        d=np.full(c.shape,np.nan,dtype="f");d[:,:200]=cos[sl]
        fixed=rank_score(c,d,bert[sl],electra[sl])
        pred=ranker_predict("lambda",model,masked_matrix(fixed,matching[sl],d,bert[sl],electra[sl]))
        pieces["V22-B"].append(identifiers(pred,c))
        anchor=base_scores(c,v21c[sl],raw[sl])
        for m,w in chosen:
            pieces["V22-C-"+m].append(fusion(c,anchor,pred,w,m))
    for name,parts in pieces.items():
        save(name,np.vstack(parts),validation,None,tick)

    # One distinct archived neural ensemble alternative selected before V22.
    tick=time.monotonic()
    config=json.loads((ART/"diagnostics/submission-search/configurations.json").read_text())
    alternative=config["family_results"]["ensemble"]["exploratory_best"]
    pred=rank_predictions(ids[:,:200],{"V6.3":bert,"V8.0":electra},alternative["config"],dense=cos)
    save("neural-ensemble-exploratory",pred,{k:alternative[k] for k in ("selection","held_out","exploratory_full") if k in alternative},
         "Exploratory full-validation winner",tick)
    report["elapsed_seconds"]=time.monotonic()-started
    write_json(out/"report.json",report)
    registry=ART/"experiment_registry.json"
    history=json.loads(registry.read_text())
    history["V22"]={"experiment_id":"V22","status":"complete","report":str(out/"report.json"),
                    "submissions":{k:v["path"] for k,v in report["submissions"].items()},"kaggle_public_recall_at_10":None}
    write_json(registry,history)
    print(out/"report.json")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
