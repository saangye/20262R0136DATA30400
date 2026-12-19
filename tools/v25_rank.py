"""Product-grouped CPU rankers and resumable V25 post-processing."""
import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from joblib import dump, load
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.common import write_json
from pipelines.ensemble_submit import ranks
from pipelines.v10 import file_sha
from tools.v22_recovery import baseline_csv
from tools.v23_adaptive import index_population,persist_csv
from tools.v25_inputs import build,SCHEMA,CORE,META

OUT=Path("artifacts/V25")
NAMES={
"A1":"balanced-lambdamart","A2":"unseen-lambdamart","A3":"seen-lambdamart",
"B1":"binary-lightgbm","B2":"catboost","B3":"hard-negative",
"D1":"residual","D2":"disagreement","D3":"top9","D4":"pairwise-replacement","D5":"mixture-of-experts",
"C1":"lambdamart-bagging","C2":"binary-bagging","C3":"heterogeneous",
"E1":"neural-lexical","E2":"metadata","E3":"ranking-features"}
META_INDEX=SCHEMA.index("reference_available")
DEPTH=500

class Partition:
    def __init__(self,tag):
        self.x=np.load(OUT/f"{tag}-features.npy",mmap_mode="r")
        with np.load(OUT/f"{tag}-alignment.npz") as z:
            self.ids=z["ids"]
            self.base=z["baseline"]
            self.dispute=z["dispute"]
            if tag!="test":
                self.gold=z["gold"]
                self.y=self.ids==self.gold[:,None]
            else:
                self.queries=z["query_ids"].tolist()
                self.items=z["item_ids"].tolist()
            self.selection=z["selection"] if "selection" in z else None

def standard(kind,seed):
    params=dict(n_estimators=65,learning_rate=.075,max_depth=5,num_leaves=20,
                min_child_samples=45,reg_lambda=5.,colsample_bytree=.85,
                random_state=seed,n_jobs=1,verbosity=-1)
    if kind=="lambda":
        return LGBMRanker(**params,objective="lambdarank",lambdarank_truncation_level=10,eval_at=(10,))
    if kind=="cat":
        sys.path.insert(0,str(OUT/"deps"))
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=65,depth=5,learning_rate=.075,thread_count=1,
                                  allow_writing_files=False,verbose=False,random_seed=seed,
                                  used_ram_limit="3gb")
    return LGBMClassifier(**params,objective="binary")

def fitted(kind, parts, ix, width, mixture, seed, hard=False):
    # Sample the pointwise negatives deterministically. Queries keep unit total mass.
    # LambdaMART retains all 500 candidates and drops groups without a positive.
    rng=np.random.default_rng(seed)
    xs=[];ys=[];ws=[];groups=[]
    for p,weight in zip(parts,mixture):
        use=ix[p.y[ix].any(1)] if kind=="lambda" else ix
        for rows in np.array_split(use,max(1,len(use)//100)):
            m=p.x[rows,:,:width]
            y=p.y[rows]
            if kind!="lambda":
                candidate=np.broadcast_to(np.arange(DEPTH),y.shape)
                near=m[:,:,4]<=25
                sample=y|near|(rng.random(y.shape)<.12)
                w=np.where(y,12.,np.where(near & hard,3.,1.))*sample
                w=w*weight/np.maximum(w.sum(1,keepdims=True),1)
                xs.append(m[sample]);ys.append(y[sample]);ws.append(w[sample])
            else:
                xs.append(m.reshape(-1,width));ys.append(y.ravel())
                ws.append(np.full(y.size,weight,dtype="f"))
                groups.extend([DEPTH]*len(rows))
    model=standard(kind,seed)
    x,y,w=map(np.concatenate,(xs,ys,ws))
    # Reserve product groups inside the training fold for early stopping.
    # A fixed cap keeps CatBoost and bag members within a bounded CPU budget.
    if kind=="lambda":
        # Group order is condition-major. Use identical seeded product indices
        # for the two conditions, regardless of sampled group order.
        present=ix[parts[0].y[ix].any(1)]
        stop_products=np.unique(present)[::9]
        is_stop=np.tile(np.isin(present,stop_products),2)
        if len(is_stop)==len(groups) and is_stop.any() and (~is_stop).any():
            from lightgbm import early_stopping
            keep=np.repeat(~is_stop,DEPTH)
            stop=~keep
            model.fit(x[keep],y[keep],sample_weight=w[keep],group=np.full((~is_stop).sum(),DEPTH),
                      eval_set=[(x[stop],y[stop])],eval_group=[np.full(is_stop.sum(),DEPTH)],
                      eval_sample_weight=[w[stop]],callbacks=[early_stopping(8,verbose=False)])
            return model
        model.fit(x,y,sample_weight=w,group=groups)
    else:
        model.fit(x,y,sample_weight=w)
    return model

def scores(model,kind,x,width):
    result=np.empty(x.shape[:2],dtype="f")
    for i in range(0,len(x),96):
        arr=np.ascontiguousarray(x[i:i+96,:,:width]).reshape(-1,width)
        if kind=="cat":
            z=model.predict(arr,prediction_type="RawFormulaVal",thread_count=1)
        else:
            z=model.booster_.predict(arr,raw_score=True,num_threads=1)
        result[i:i+96]=z.reshape(-1,DEPTH)
    return result

def rank(ids,z):
    return np.take_along_axis(ids,np.argsort(-z,axis=1,kind="stable")[:,:10],axis=1)

def result(p,pred,mask=slice(None)):
    base=p.base[mask];gold=p.gold[mask];ids=p.ids[mask]
    m=v11.paired(pred,gold,base)
    new=~(pred[:,:,None]==base[:,None,:]).any(2)
    m.update(changed_sets=int(new.any(1).sum()),replacement_precision=m["recovered"]/max(1,int(new.sum())),
             recall200=float((ids[:,:200]==gold[:,None]).any(1).mean()),
             recall500=float((ids==gold[:,None]).any(1).mean()))
    return m

def conservative(p,z,variant):
    if variant=="D2":
        base=p.dispute
    else:
        base=p.base
    pred=base.copy()
    learned=ranks(z)
    neural=p.x[:,:,4]
    support=p.x[:,:,SCHEMA.index("support_count")]
    positions=index_population(p.ids,(base,))[0]
    for i,loc in enumerate(positions):
        eligible=(neural[i]<=20)|(support[i]>0)
        eligible[loc]=False
        if variant=="D2":
            eligible &= support[i]>0
        if not eligible.any():
            continue
        j=np.argmin(np.where(eligible,learned[i],DEPTH+1))
        slots=np.arange(7,10) if variant=="D2" else np.array([9])
        if variant=="D2":
            slots=slots[support[i,loc[slots]]<2]
        if not len(slots):
            continue
        slot=slots[np.argmax(learned[i,loc[slots]])]
        incumbent=loc[slot]
        lead=(1/(10+learned[i,j]))-(1/(10+learned[i,incumbent]))
        # Bounded residual on a one-position baseline gap.
        if variant=="D1":
            replace=min(.018,max(0,.30*lead))>.009 and neural[i,j]<=18
        else:
            replace=learned[i,j]<=10 and lead>(.017 if variant=="D2" else .025)
        if replace:
            pred[i,slot]=p.ids[i,j]
    return pred

PAIR_COLS=[SCHEMA.index(n) for n in ("neural_rank","bert_z","electra_z","dense_rank",
    "title_overlap","log_odds","reference_available","temporal","support_count")]

def pairs(p,ix,training):
    baseline=index_population(p.ids[ix],(p.base[ix],))[0][:,9]
    for row,inc in zip(ix,baseline):
        x=p.x[row]
        eligible=(x[:,4]<=16)|(x[:,SCHEMA.index("support_count")]>0)
        eligible &= ~np.isin(p.ids[row],p.base[row])
        ch=np.flatnonzero(eligible)
        if not len(ch):
            continue
        a=x[ch][:,PAIR_COLS];b=x[inc,PAIR_COLS]
        y=p.y[row,ch]&~p.y[row,inc] if training else None
        yield row,ch,np.column_stack((a-b,a,np.broadcast_to(b,a.shape))),y

def fit_pair(parts,ix,seed):
    arrays=[];labels=[];weights=[]
    for p in parts:
        for _,_,a,y in pairs(p,ix,True):
            arrays.append(a);labels.append(y)
            weights.append(np.where(y,20.,1.)/len(y))
    model=standard("binary",seed)
    return model.fit(np.concatenate(arrays),np.concatenate(labels),sample_weight=np.concatenate(weights))

def pair_predict(p,ix,model):
    output=p.base[ix].copy()
    records=list(pairs(p,ix,False))
    if not records:
        return output
    lookup={j:i for i,j in enumerate(ix)}
    prob=model.booster_.predict(np.concatenate([r[2] for r in records]),num_threads=1)
    start=0
    for j,ch,a,_ in records:
        pp=prob[start:start+len(a)];start+=len(a)
        k=pp.argmax()
        if pp[k]>=.55:
            output[lookup[j],9]=p.ids[j,ch[k]]
    return output

def fit_experts(parts,ix,seed):
    fit_ix,cal_ix=ix[np.arange(len(ix))%7!=0],ix[np.arange(len(ix))%7==0]
    outputs=[]
    for s in (False,True):
        xs=[];ys=[];ws=[]; cx=[];cy=[]
        for p in parts:
            m=p.x[fit_ix]
            selector=(m[:,:,META_INDEX]>0)==s
            select=selector & ((m[:,:,4]<=30)|(p.y[fit_ix])|
                               (np.arange(DEPTH)[None,:]%7==0))
            xs.append(m[select]);ys.append(p.y[fit_ix][select])
            ws.append(np.broadcast_to(1/np.maximum(1,select.sum(1,keepdims=True)),select.shape)[select])
            m=p.x[cal_ix]
            select=(m[:,:,META_INDEX]>0)==s
            cx.append(m[select]);cy.append(p.y[cal_ix][select])
        model=standard("binary",seed)
        model.fit(np.concatenate(xs),np.concatenate(ys),sample_weight=np.concatenate(ws))
        values=model.booster_.predict(np.concatenate(cx),raw_score=True,num_threads=1)
        calibration=LogisticRegression(C=1).fit(values[:,None],np.concatenate(cy))
        outputs.append((model,calibration))
    return outputs

def predict_experts(p,models,ix):
    result=np.empty((len(ix),DEPTH),dtype="f")
    for i in range(0,len(ix),96):
        m=p.x[ix[i:i+96]]
        for s,(model,cal) in enumerate(models):
            sel=(m[:,:,META_INDEX]>0)==bool(s)
            if sel.any():
                values=model.booster_.predict(m[sel],raw_score=True,num_threads=1)
                result[i:i+96][sel]=cal.predict_proba(values[:,None])[:,1]
    return result


def main():
    start=monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/"feature-schema.json").is_file():
        build(OUT)
    partitions={k:Partition(k) for k in ("seen","unseen","five","test")}
    seen,unseen,five,test=partitions.values()
    np.testing.assert_array_equal(seen.ids,unseen.ids)
    np.testing.assert_array_equal(seen.gold,unseen.gold)
    select=np.flatnonzero(seen.selection)
    hold=np.flatnonzero(~seen.selection)
    assert not set(seen.gold)&set(five.gold)
    folds=[(select[t],select[v]) for t,v in GroupKFold(5).split(select,groups=seen.gold[select])]
    assignment=np.full(len(seen.ids),-1)
    for i,(t,v) in enumerate(folds):
        assert not set(seen.gold[t])&set(seen.gold[v])
        assignment[v]=i
    np.save(OUT/"folds.npy",assignment)
    configs={
        "A1":("lambda",len(SCHEMA),(.5,.5),False),
        "A2":("lambda",len(SCHEMA),(.25,.75),False),
        "A3":("lambda",len(SCHEMA),(.75,.25),False),
        "B1":("binary",len(SCHEMA),(.5,.5),False),
        "B2":("cat",len(SCHEMA),(.5,.5),False),
        "B3":("binary",len(SCHEMA),(.5,.5),True),
        "E1":("lambda",len(CORE),(.5,.5),False),
        "E2":("lambda",len(CORE)+len(META),(.5,.5),False)}
    write_json(OUT/"training-config.json",{"fixed":configs,"folds":5,"seed":42,"lambda_truncation":10,
        "ranker_training":"Drop uncovered LambdaMART groups; pointwise samples retain all positives and near-boundary negatives.",
        "expert_calibration":"Independent product subset within each fit; availability-specific Platt scaling.",
        "ensemble_selection":"Three rank-fusion weights using only selection OOF.",
        "outer_cosine":"Masked beyond 200 on proxy and test; unavailable throughout actual five-review validation."})
    rows={}
    reportpath=OUT/"report.json"
    if reportpath.exists():
        rows=json.loads(reportpath.read_text())["variants"]
    aliases={"E3":"A1"}
    titles={k:v for k,v in NAMES.items()}
    ordered_paths={}
    for path in sorted(Path("artifacts").rglob("2022320108_final*.csv")):
        if OUT in path.parents:
            continue
        try: ordered_paths.setdefault(v11.key_digest(baseline_csv(path,test.queries,{s:i for i,s in enumerate(test.items)})),str(path.resolve()))
        except (ValueError,KeyError): pass
    for row in rows.values():
        if "ordered_hash" in row and "csv" in row:
            ordered_paths[row["ordered_hash"]]=row["csv"]

    def save_report():
        write_json(reportpath,{"variants":rows,"session_seconds":monotonic()-start,
            "baseline":{"seen_proxy":result(seen,seen.base[hold],hold),
                        "unseen_proxy":result(unseen,unseen.base[hold],hold),"five":result(five,five.base)},
            "limitations":["Proxy C1 is reconstructed from fixed independent-training V19 features and the historical V24 rule; exact test C1 is archived.",
              "Original five-review holdout has informed prior studies; five-review gold products used anywhere in V21 proxy were excluded.",
              "True test Seen rate and genuine five-review Seen scoring are unavailable.",
              "V19-D upstream matcher trained on disjoint original training products. Earlier V15/V17 learners overlap proxy products and are excluded.",
              "V22-B had no real five-review validation cosine, top-500 test cosine unavailable, and measured a marked five-review degradation.",
              "V21-D uses matched three-review proxy and historically filled missing values for some model choices; actual five-review scores differ in availability.",
              "Availability shortcuts and over-reliance on metadata remain hypotheses unless confirmed by ablations." ]})
        write_json(OUT/"submission-manifest.json",rows)

    def save(tag,pred,elapsed,detail=None):
        metrics={"seen_proxy":result(seen,pred["seen"][hold],hold),
                 "unseen_proxy":result(unseen,pred["unseen"][hold],hold),"five":result(five,pred["five"])}
        cv=[]
        for i,(_,v) in enumerate(folds):
            cv.append([result(partitions[k],pred[k][v],v)["Recall@10"] for k in ("seen","unseen")])
        metrics["selection_oof_folds"]=cv
        metrics["selection_oof_fold_std"]=np.std(cv,axis=0).tolist()
        rp=[metrics[k]["Recall@10"] for k in ("seen_proxy","unseen_proxy")]
        metrics["hypothetical_proxy_mixture"]={str(w):w*rp[0]+(1-w)*rp[1] for w in (0,.25,.5,.75,1)}
        result_csv=pred["test"].astype("i4")
        digest=v11.key_digest(result_csv)
        output=OUT/f"2022320108_final_V25-{tag}-{titles[tag]}.csv"
        entry={"metrics":metrics,"seconds":elapsed,"test_changed_sets":int((np.sort(result_csv,axis=1)!=
                     np.sort(test.base,axis=1)).any(1).sum()),"ordered_hash":digest}
        if detail is not None: entry["detail"]=detail
        if digest in ordered_paths and ordered_paths[digest]!=str(output.resolve()):
            entry.update(status="duplicate",equivalent_csv=ordered_paths[digest])
        else:
            if output.exists():
                np.testing.assert_array_equal(baseline_csv(output,test.queries,{s:i for i,s in enumerate(test.items)}),result_csv)
            else:
                persist_csv(output,test.queries,test.items,result_csv)
            entry.update(status="verified",csv=str(output.resolve()),sha256=file_sha(output))
            ordered_paths[digest]=entry["csv"]
        rows[tag]=entry
        save_report()
        print(tag,entry["status"],*[round(metrics[k]["Recall@10"],5) for k in ("seen_proxy","unseen_proxy","five")],flush=True)

    def single(tag):
        kind,width,mix,hard=configs[tag]
        cached=OUT/f"{tag}-scores.npz"
        if cached.exists():
            with np.load(cached) as z:
                return {k:z[k] for k in z.files}
        model=fitted(kind,(seen,unseen),select,width,mix,42,hard)
        dump(model,OUT/f"{tag}-model.joblib")
        z={k:scores(model,kind,p.x,width) for k,p in partitions.items()}
        for i,(t,v) in enumerate(folds):
            member=fitted(kind,(seen,unseen),t,width,mix,42+i,hard)
            dump(member,OUT/f"{tag}-fold-{i}.joblib")
            for name in ("seen","unseen"):
                z[name][v]=scores(member,kind,partitions[name].x[v],width)
        np.savez(cached,**z)
        return z

    def bag(tag,source):
        cached=OUT/f"{tag}-scores.npz"
        if cached.exists():
            with np.load(cached) as z:
                return {k:z[k] for k in z.files}
        kind,width,mix,hard=configs[source]
        z={}
        for i,(t,v) in enumerate(folds):
            model=load(OUT/f"{source}-fold-{i}.joblib")
            for name,p in partitions.items():
                pred=1/(20+ranks(scores(model,kind,p.x,width)))
                if name not in z: z[name]=np.zeros_like(pred,dtype="f")
                if name in ("seen","unseen"):
                    z[name][hold]+=pred[hold]/5
                    z[name][v]=pred[v]
                else: z[name]+=pred/5
        # Strict OOF for the bag itself: each outer fold has its own
        # five bootstrap models, and every resample excludes outer products.
        for i,(t,v) in enumerate(folds):
            for name in ("seen","unseen"):
                z[name][v]=0
            rng=np.random.default_rng(420+i)
            for j in range(5):
                model=fitted(kind,(seen,unseen),rng.choice(t,len(t),replace=True),width,mix,420+10*i+j,hard)
                for name in ("seen","unseen"):
                    z[name][v]+=1/(20+ranks(scores(model,kind,partitions[name].x[v],width)))/5
        np.savez(cached,**z)
        return z

    for tag in NAMES:
        if tag in rows and rows[tag]["status"] in ("verified","duplicate"):
            continue
        tick=monotonic()
        try:
            detail=None
            if tag in configs or tag in aliases:
                src=aliases.get(tag,tag)
                z=single(src)
                pred={k:rank(p.ids,z[k]) for k,p in partitions.items()}
                if src!=tag: detail="Identical feature set and fitted models as "+src
            elif tag in ("D1","D2","D3"):
                z=single("A1")
                pred={k:conservative(p,z[k],tag) for k,p in partitions.items()}
            elif tag in ("D4","D5"):
                fn=fit_pair if tag=="D4" else fit_experts
                predictor=pair_predict if tag=="D4" else lambda p,i,m:rank(p.ids[i],predict_experts(p,m,i))
                model=fn((seen,unseen),select,42)
                dump(model,OUT/f"{tag}-model.joblib")
                pred={k:predictor(p,np.arange(len(p.ids)),model) for k,p in partitions.items()}
                for i,(t,v) in enumerate(folds):
                    m=fn((seen,unseen),t,42+i)
                    dump(m,OUT/f"{tag}-fold-{i}.joblib")
                    for k in ("seen","unseen"):
                        pred[k][v]=predictor(partitions[k],v,m)
                np.savez(OUT/f"{tag}-rankings.npz",**pred)
            elif tag in ("C1","C2"):
                z=bag(tag,"A1" if tag=="C1" else "B1")
                pred={k:rank(p.ids,z[k]) for k,p in partitions.items()}
            else:
                a,b=bag("C1","A1"),bag("C2","B1")
                trials={}
                for w in (.25,.5,.75):
                    trials[w]=np.mean([result(partitions[k],rank(partitions[k].ids[select],
                        w*a[k][select]+(1-w)*b[k][select]),select)["Recall@10"] for k in ("seen","unseen")])
                w=max(trials,key=lambda j:(trials[j],-abs(j-.5)))
                pred={k:rank(p.ids,w*a[k]+(1-w)*b[k]) for k,p in partitions.items()}
                detail={"lambda_weight":w,"selection_trials":trials}
            save(tag,pred,monotonic()-tick,detail)
        except Exception as error:
            import traceback
            traceback.print_exc()
            rows[tag]={"status":"failed","reason":f"{type(error).__name__}: {error}","seconds":monotonic()-tick}
            save_report()
    registry=Path("artifacts/experiment_registry.json")
    history=json.loads(registry.read_text())
    history.setdefault("V24",{}).update(kaggle_public_recall_at_10=.77923,best_public_configuration="C1-relative-metadata")
    history["V25"]={"experiment_id":"V25","status":"complete" if all(x["status"]!="failed" for x in rows.values()) else "partial",
                    "report":str(reportpath),"submissions":sum(x["status"]=="verified" for x in rows.values()),
                    "kaggle_public_recall_at_10":None}
    write_json(registry,history)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
