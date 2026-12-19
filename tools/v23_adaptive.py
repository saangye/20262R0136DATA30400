"""Cached adaptive metadata variants. Every distinct valid ranking is emitted."""
import csv
import json
from pathlib import Path
import time
from pathlib import Path

import numpy as np
from joblib import load
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.common import validation_split,write_json
from pipelines.ensemble_submit import ranks
from pipelines.v10 import CACHE,key,file_sha
from tools.v13_memory import clean
from tools.v16_metadata_memory import index_profiles,measurements
from tools.v19_matching import V15,V17,base_scores,corrected,posterior
from tools.v20_promotion import proposal
from tools.v21_cpu import corrections,read_bundle,references,gallery,rank_score,score,identifiers
from tools.v22_recovery import ART,V19,V21,dataset,baseline_csv,protect

V22=ART/"V22/6ebc8dc95454cec2"
KEYS=("A1-rrf","A3-disagreement","C1","C2","C3","B1-rrf","B2-consensus","B3-confidence","B4-top9",
      "D1","D2","D3","D4","E1","E2","E3")


def index_population(ids,groups):
    lookup=[{int(p):j for j,p in enumerate(row)} for row in ids]
    return [np.asarray([[lookup[i][int(p)] for p in row] for i,row in enumerate(g)]) for g in groups]


def variants(ids,raw,p,cross_a,cross_b,td,anchor,old19,old20,old20d,signed,signed_delta,gate_threshold=.025):
    n,k=ids.shape
    row=np.arange(n)
    baseline=base_scores(ids,anchor,raw)
    order=ranks(baseline)
    positions=index_population(ids,(old19,old20,old20d,anchor,signed))
    prior=1/(20+order)
    known=np.isfinite(p)
    p=np.nan_to_num(p)
    neural=np.zeros(ids.shape,dtype="f")
    neural[:,:200]=.5/(20+ranks(cross_a))+.5/(20+ranks(cross_b))
    agreement=np.zeros(ids.shape,bool)
    agreement[:,:200]=(ranks(cross_a)<=60)&(ranks(cross_b)<=60)
    boundary=positions[3][:,9]
    original_ranks=np.zeros(ids.shape,dtype=np.int16)
    original_ranks[:,:200]=ranks(raw)
    confid=np.zeros(ids.shape,"f")
    confid[:,:200]=raw
    inner_boundary=boundary<200
    near=np.zeros(ids.shape,bool)
    near[:,:200]=(confid[:,:200]>=confid[row,boundary,None]-.006)|(~inner_boundary[:,None])
    evidence=.001*prior+.001*neural+.0002*p
    votes=[]; support=[]
    for pos in positions[:3]:
        v=np.zeros(ids.shape,np.float32); s=np.zeros(ids.shape,np.float32)
        v[row[:,None],pos]=1/(20+np.arange(1,11))
        s[row[:,None],pos]=1
        votes.append(v);support.append(s)
    a1=identifiers(votes[0]+votes[1]+.001*prior,ids)
    a3=identifiers(2*(support[0]+support[1])+evidence,ids)
    b1=identifiers(sum(votes)+.001*prior,ids)
    b2=identifiers(sum(support)+evidence,ids)
    candidate20=positions[1][:,9]; candidate20d=positions[2][:,9]
    c20=p[row,candidate20]; c20d=p[row,candidate20d]
    b3=identifiers(votes[0]*(1+.30*np.max(p,axis=1,keepdims=True))
                   +votes[1]*(1+c20[:,None])+votes[2]*(1+c20d[:,None])+.001*prior,ids)

    def replace(reference,mask,signal,threshold,max_slot=9):
        e=mask.copy()
        ii=index_population(ids,(reference,))[0]
        e[row[:,None],ii]=False
        value=np.where(e,signal,-np.inf)
        j=value.argmax(1)
        take=value[row,j]>=threshold
        answer=reference.copy()
        answer[take,max_slot]=ids[row,j][take]
        return answer
    e1=known&(original_ranks>0)&(original_ranks<=50)&near
    b4=replace(anchor,(sum(support)>=2)&known,sum(votes),.035)
    # C1 compares each challenger with the new signed incumbent's neural rank.
    si=positions[4][:,9]
    near_signed=(confid>=confid[row,si,None]-.008)|((si>=200)[:,None])
    c1=replace(signed,e1&near_signed&(signed_delta>0),p,gate_threshold)
    # Keep the first eight ranks of V20-C fixed while allowing signed changes
    # around slots 9 and 10. Suppress positive correction on its existing promotion.
    c2base=base_scores(ids,old20,raw)
    rr=ranks(c2base)
    clipped=np.clip(signed_delta,-.08,.08)
    clipped[row,candidate20]=np.minimum(0,clipped[row,candidate20])
    cs=c2base+np.where((rr>=9)&(rr<=20),clipped,0)
    cs[rr<=8]+=100
    c2=identifiers(cs,ids)
    c3=replace(anchor,e1&agreement&(signed_delta>0),p*(.5+np.minimum(td,1)/2),.04)
    weak=(~inner_boundary)|(original_ranks[row,boundary]>12)
    d1=replace(old20,e1&weak[:,None],p,.05)
    d2=replace(anchor,e1&agreement,p,.05)
    best2=np.partition(np.where(e1,p,0),-2,axis=1)[:,-2:]
    delta=best2.max(1)-best2.min(1)
    cutoff=np.where((delta>.025)&weak,.035,.10)
    d3=replace(anchor,e1,p,cutoff)
    d4=replace(anchor,e1&(original_ranks<=20)&(signed_delta>0),p,.06)
    eonly=replace(anchor,e1,td,.72)
    e2=replace(anchor,e1&(td>=.70),p,.05)
    e3=replace(old20,e1&(td>=.78)&(~agreement|near),p,.05)
    return dict(zip(KEYS,(a1,a3,c1,c2,c3,b1,b2,b3,b4,d1,d2,d3,d4,eonly,e2,e3)))


def read_raw_review_dates(rows):
    return np.asarray([measurements(r)[:,0] for r in rows])


def temporal(q,c):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        center=np.nanmedian(c,axis=-1)
        width=np.sqrt(np.nanvar(c,axis=-1)+np.nanvar(q,axis=1)[:,None]+1.)
        signed=np.nanmedian(q,axis=-1)[:,None]-center
        score=np.exp(-abs(signed)/width)
    return np.nan_to_num(score,nan=0).astype("f")


def evaluate(outputs,base,gold):
    report={}
    for n,p in outputs.items():
        fresh=~np.any(p[:,:,None]==base[:,None,:],axis=2)
        recovered=(p==gold[:,None]).any(1)&~(base==gold[:,None]).any(1)
        report[n]={**v11.paired(p,gold,base),"replacement_precision":float(((p==gold[:,None])&fresh).sum()/max(1,fresh.sum())),
                   "changed_sets":int(fresh.any(1).sum()),"oracle_union":float(((base==gold[:,None]).any(1)|recovered).mean())}
    return report


def persist_csv(path,queries,items,p):
    from pipelines.common import check_rankings
    check_rankings(p,19858,10,len(items))
    expected=["query_id"]+[f"item_id_{i}" for i in range(1,11)]
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(".tmp")
    with temporary.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(expected)
        w.writerows([q,*(items[i] for i in row)] for q,row in zip(queries,p))
    with temporary.open(newline="") as f:
        rd=csv.reader(f)
        assert next(rd)==expected
        for q,row in zip(queries,p):
            assert next(rd)==[q,*(items[i] for i in row)]
        assert next(rd,None) is None
    temporary.replace(path)


def main():
    started=time.monotonic()
    data=dataset()
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    _,cross,_=v11.sources(Path("."),ART,data,val,split,True)
    qids,items=data["test_ids"],data["item_ids"]
    lookup={s:i for i,s in enumerate(items)}
    def archived(f):return baseline_csv(f,qids,lookup)
    exact={m:archived(V22/m/"2022320108_final.csv") for m in ("V19-C","V20-C","V20-D")}
    anchor=archived(V17/"2022320108_final.csv")
    signed=archived(ART/"V21/V21-C/2022320108_final.csv")
    with np.load(V17/"final-scores.npz") as z:
        ids=z["candidates"]
        assert z["query_ids"].tolist()==qids and z["catalog_item_ids"].tolist()==items
    with np.load(V15/"final-alignment.npz") as z:
        assert np.array_equal(ids[:,:200],z["candidates"])
    raw=np.load(V15/"final-R_top10.npy",mmap_mode="r")
    match=np.load(V22/"test-matching.npy",mmap_mode="r")
    _,_,cal,_=load(V19/"correction-D.joblib")
    params=json.loads((V21/"report.json").read_text())
    cfg=params["match_selection"][params["selected_match"]]
    pool=index_profiles(data,train)
    blocked={clean(r["text"]) for q in data["test"] for r in q["reviews"]}
    dt=np.full((len(items),5),np.nan,dtype="f")
    for p,rows in pool.items():
        valid=[r for r in rows if clean(r["text"]) not in blocked]
        if len(valid)>=5: dt[p]=measurements(valid[:5])[:,0]
    observed=read_raw_review_dates([q["reviews"] for q in data["test"]])
    fingerprint=key([file_sha(__import__("pathlib").Path(__file__)),file_sha(V22/"report.json"),split])[:16]
    out=ART/"V23"/fingerprint
    out.mkdir(parents=True,exist_ok=True)
    combined={n:[] for n in KEYS}
    t=time.monotonic()
    for i in range(0,len(ids),128):
        sl=slice(i,i+128); c=ids[sl]
        probs=np.array(match[sl]);known=np.isfinite(probs);probs[known]=posterior(probs[known],cal)
        original=base_scores(c,anchor[sl],raw[sl])
        delta=corrections(original,match[sl],cfg["center"],cfg["alpha"],cfg["adaptive"])-original
        ans=variants(c,raw[sl],probs,cross["V6.3"][sl],cross["V8.0"][sl],temporal(observed[sl],dt[c]),
                     anchor[sl],exact["V19-C"][sl],exact["V20-C"][sl],exact["V20-D"][sl],signed[sl],delta)
        for n,pred in ans.items():combined[n].append(pred)
    compute=time.monotonic()-t
    hashes={}
    for root in ("V21","V22","V23"):
        for path in (ART/root).rglob("*.csv"):
            if not path.name.startswith("2022320108_final"):continue
            hashes.setdefault(v11.key_digest(archived(path).astype("i4")),str(path.resolve()))
    hashes[v11.key_digest(anchor.astype("i4"))]=str((V17/"2022320108_final.csv").resolve())
    report={"configurations":{},"shared_test_compute_seconds":compute,
            "skip":{"A2-score":"V20-C archives only a rank-10 promotion policy, without a compatible full-candidate score scale."}}
    for n,parts in combined.items():
        tick=time.monotonic()
        pred=np.vstack(parts).astype("i4")
        digest=v11.key_digest(pred)
        path=out/f"2022320108_final_V23-{n}.csv"
        if digest in hashes and hashes[digest]!=str(path.resolve()):
            report["skip"][n]=f"Identical ordered predictions to {hashes[digest]}"
            continue
        if not path.exists():persist_csv(path,qids,items,pred)
        hashes[digest]=str(path.resolve())
        report["configurations"][n]={"csv":str(path.resolve()),"sha256":file_sha(path),
            "changed_vs_V20C":int(np.any(~np.any(pred[:,:,None]==exact["V20-C"][:,None,:],axis=2),axis=1).sum()),
            "validation":"passed CSV schema and ordering","write_seconds":time.monotonic()-tick}
    write_json(out/"report.json",report)
    print(f"CSV generation complete: {len(report['configurations'])}",flush=True)

    # Actual unseen validation with archived ranking scores and the same gates.
    hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)[1]
    vid=np.load(ART/CACHE/"validation-500.npy",mmap_mode="r")[hold]
    gold=data["labels"][val][hold]
    with np.load(V17/"held-D.npz") as z: va=z["candidates"]
    with np.load(V15/"validation-R_top10.npz") as z: vr=z["held_out"]
    with np.load(V17/"light-validation.npz") as z: light=z["held_out"]
    with np.load(V19/"held-C.npz") as z: v19=z["candidates"]
    with np.load(V19/"held-D.npz") as z: vp=z["match_probabilities"]
    _,vcross,_=v11.sources(Path("."),ART,data,val,split,False)
    order=np.column_stack((np.argsort(-vr,axis=1,kind="stable"),200+np.argsort(-light[:,200:],axis=1,kind="stable")))
    sorted_ids=np.take_along_axis(vid,order,axis=1); sorted_prob=np.take_along_axis(vp,order,axis=1)
    v20c=proposal(sorted_prob,sorted_ids,va,"C",.025)[0]
    v20d=proposal(sorted_prob,sorted_ids,va,"D",.025)[0]
    proxy,pa,imeta=read_bundle(data)
    held=np.flatnonzero([r["partition"]=="holdout" for r in proxy["rows"]])
    background=references(data,proxy)
    model,cols=load(V21/"matcher.joblib")
    actual_rows=[data["train"][val[i]]["reviews"] for i in hold]
    validation_dates=read_raw_review_dates(actual_rows)
    val_blocked={clean(r["text"]) for row in actual_rows for r in row}
    refs=np.full((len(items),5,5),np.nan,dtype="f")
    for j,rs in pool.items():
        eligible=[r for r in rs if clean(r["text"]) not in val_blocked]
        if len(eligible)>=5: refs[j]=measurements(eligible[:5])
    rawmeta=score(vid,np.stack([measurements(r) for r in actual_rows]),refs,model,cols,True)
    vb=base_scores(vid,va,vr);outside=(va[:,9,None]==vid[:,200:]).any(1)
    vb[:,200:]=-100
    for i in np.flatnonzero(outside):vb[i,vid[i]==va[i,9]]=-np.log(10)
    changed=corrections(vb,rawmeta,cfg["center"],cfg["alpha"],cfg["adaptive"])
    vs=protect(vid,identifiers(changed,vid),va)
    real=variants(vid,vr,vp,vcross["V6.3"][hold],vcross["V8.0"][hold],
                  temporal(validation_dates,refs[vid,: ,0]),va,v19,v20c,v20d,vs,changed-vb)
    report["actual_unseen_baseline"]=v11.measures(v20c,gold)
    report["actual_unseen"]=evaluate(real,v20c,gold)
    report["actual_unseen_complementarity"]={name:v11.paired(r,gold,v20c) for name,r in (("V19-C",v19),("V21-C",vs),("V20-D",v20d))}
    # Matched cache uses a fixed neural rank baseline, entirely separate from V17-D validation.
    ix=held;c=pa["ids"][ix]; qgold=np.array([proxy["rows"][i]["gold"] for i in ix])
    refs=gallery(data,proxy,ix,background,3,True)
    rows=[measurements([data["train"][proxy["rows"][i]["row"]]["reviews"][j] for j in proxy["rows"][i]["query_reviews"]]) for i in ix]
    rows=np.stack(rows)
    br=rank_score(c,pa["dense"][ix],pa["V6.3"][ix],pa["V8.0"][ix])
    orig=identifiers(br,c)
    meta=score(c,rows,refs,model,cols,True)
    report["proxy"]={}
    _,_,oldcal,oldcorrector=load(V19/"correction-C.joblib")
    for name,mask_gold in (("seen",False),("unseen",True)):
        m=meta.copy(); td=temporal(rows[:,:,0],refs[c,: ,0])
        if mask_gold: m[c==qgold[:,None]]=np.nan;td[c==qgold[:,None]]=0
        p=m.copy();ok=np.isfinite(p);p[ok]=posterior(p[ok],oldcal)
        new=corrections(br,m,cfg["center"],cfg["alpha"],cfg["adaptive"])
        old,_=corrected(c,p,br,"C",.3,oldcorrector)
        perm=np.argsort(-br,axis=1,kind="stable")
        si=np.take_along_axis(c,perm,axis=1);sp=np.take_along_axis(p,perm,axis=1)
        c20=proposal(sp,si,orig,"C",.025)[0];d20=proposal(sp,si,orig,"D",.025)[0]
        vv=variants(c,br[:,:200],p,pa["V6.3"][ix],pa["V8.0"][ix],td,orig,old,c20,d20,identifiers(new,c),new-br)
        report["proxy"][name]={"baseline":v11.measures(c20,qgold),"variants":evaluate(vv,c20,qgold)}
    report["runtime_seconds"]=time.monotonic()-started
    write_json(out/"report.json",report)
    reg=ART/"experiment_registry.json"; history=json.loads(reg.read_text())
    history["V23"]={"experiment_id":"V23","status":"complete","report":str(out/"report.json"),
                    "submissions":len(report["configurations"]),"kaggle_public_recall_at_10":None}
    write_json(reg,history)
    print(out/"report.json")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
