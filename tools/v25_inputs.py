"""Build aligned V25 feature matrices from existing scores and local review metadata."""
import re
from pathlib import Path
import json

import numpy as np
from joblib import load

from pipelines.final_score_cache import load_bundle
from pipelines.common import validation_split, write_json
from pipelines.ensemble_submit import ranks
from pipelines.v10 import CACHE, file_sha
from pipelines import v11
from tools.v13_memory import clean
from tools.v16_metadata_memory import index_profiles, measurements
from tools.v19_matching import V15,V17,base_scores,corrected,posterior
from tools.v20_promotion import proposal
from tools.v21_cpu import corrections, read_bundle, references, gallery, rank_score, score, identifiers
from tools.v22_recovery import ART, V19, V21, dataset, baseline_csv, protect
from tools.v23_adaptive import V22, index_population, temporal, read_raw_review_dates
from tools.v24_consensus import materialize, resolve, ORIGINAL

V24 = ART/"V24/ffe37c6e9540530c"
TOKEN = re.compile(r"\b[\w-]+\b")
CORE = ["dense_rank","cosine","cosine_available","bert_available","neural_rank",
        "title_overlap","title_coverage","numeric_overlap"]
for channel in ("bert","electra"):
    CORE.extend(channel+"_"+field for field in ("score","rank","z","best_gap","boundary_gap"))
CORE.extend(("cross_rank_disagreement","neural_boundary_gap"))
META = ["reference_available","probability","log_odds","metadata_rank","metadata_best_gap",
        "metadata_boundary_gap","metadata_best_second_gap","temporal","rating_delta","helpful_delta","verified_delta"]
DECISIONS = ["v19c_rank","v20c_rank","v20d_rank","support_count","v19_v20_disagree"]
SCHEMA = CORE+META+DECISIONS


def tokens(s):
    return set(TOKEN.findall(s.lower()))


def design(ids, a, b, dense, probability, temporal_score, qmeta, profiles, review_tokens,
           product_tokens, decisions):
    n,k=ids.shape
    x=np.full((n,k,len(SCHEMA)),np.nan,dtype="f")
    def put(name,value):
        j=SCHEMA.index(name)
        x[:,:value.shape[1],j]=value
    depth=np.broadcast_to(np.arange(1,k+1,dtype="f"),ids.shape)
    put("dense_rank",depth)
    put("cosine",dense[:,:200])
    put("cosine_available",np.isfinite(x[:,:,1]))
    put("bert_available",depth<=200)
    nr=rank_score(ids,dense,a,b)
    put("neural_rank",ranks(nr))
    put("neural_boundary_gap",nr-np.partition(nr,-10,axis=1)[:,-10,None])
    for name,s in (("bert",a),("electra",b)):
        r=ranks(s)
        put(name+"_score",s)
        put(name+"_rank",r)
        put(name+"_z",(s-s.mean(1,keepdims=True))/np.maximum(s.std(1,keepdims=True),1e-6))
        put(name+"_best_gap",s-s.max(1,keepdims=True))
        put(name+"_boundary_gap",s-np.partition(s,-10,axis=1)[:,-10,None])
    put("cross_rank_disagreement",abs(ranks(a)-ranks(b)))
    lexical=np.empty((n,k,3),dtype="f")
    for i,c in enumerate(ids):
        q=review_tokens[i]
        for j,p in enumerate(c):
            title=product_tokens[p]
            overlap=q & title
            lexical[i,j]=len(overlap),len(overlap)/max(1,len(title)),sum(any(ch.isdigit() for ch in t) for t in overlap)
    x[:,:,5:8]=lexical
    known=np.isfinite(probability)
    put("reference_available",known)
    put("probability",probability)
    p=np.clip(probability,1e-5,1-1e-5)
    put("log_odds",np.log(p/(1-p)))
    valid=np.where(known,p,-np.inf)
    rr=ranks(valid)
    put("metadata_rank",np.where(known,rr,np.nan))
    best=np.partition(valid,-2,axis=1)[:,-2:]
    best.sort(axis=1)
    best=np.where(np.isfinite(best),best,np.nan)
    put("metadata_best_gap",np.where(known,p-best[:,1,None],np.nan))
    incumbent=np.take_along_axis(p,np.argsort(-nr,axis=1,kind="stable")[:,9:10],axis=1)
    put("metadata_boundary_gap",p-incumbent)
    put("metadata_best_second_gap",np.where(known,best[:,1,None]-best[:,0,None],np.nan))
    put("temporal",np.where(known,temporal_score,np.nan))
    for field,j in (("rating_delta",1),("helpful_delta",2),("verified_delta",4)):
        put(field,np.where(known,abs(np.nanmedian(qmeta[:,:,j],axis=1)[:,None]-profiles[ids,j]),np.nan))
    support=np.zeros(ids.shape,dtype="f")
    flags=[]
    for name,pos in zip(DECISIONS,index_population(ids,decisions)):
        rr=np.full(ids.shape,np.nan,dtype="f")
        rr[np.arange(n)[:,None],pos]=np.arange(1,11)
        put(name,rr)
        flags.append(np.isfinite(rr))
        support+=flags[-1]
    put("support_count",support)
    put("v19_v20_disagree",flags[0]^flags[1])
    return x


def build(out):
    data=dataset()
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    qids,items=data["test_ids"],data["item_ids"]
    lookup={s:i for i,s in enumerate(items)}
    def archived(path): return baseline_csv(path,qids,lookup)
    module=__import__("warnings")
    module.filterwarnings("ignore",message="All-NaN slice encountered")
    # The metadata classifier and calibrator came from original training products.
    matcher,cols,cal,_=load(V19/"correction-D.joblib")
    _,_,oldcal,corrector=load(V19/"correction-C.joblib")
    pool=index_profiles(data,train)
    assert not set(pool)&set(data["labels"][val])
    products=[tokens(fields[0]) for fields in data["product_fields"]]
    proxy,pa,identity=read_bundle(data)
    background=references(data,proxy)
    settings=json.loads((V24/"configuration.json").read_text())

    def stats(refs):
        return np.nanmedian(refs,axis=1)

    def pred_bundle(c,a,b,dense,reviews,refs,masked=None):
        q=np.stack([measurements(r) for r in reviews])
        p=score(c,q,refs,matcher,cols,True)
        if masked is not None:
            p[c==masked[:,None]]=np.nan
        good=np.isfinite(p)
        prob=p.copy(); prob[good]=posterior(p[good],cal)
        pc=p.copy(); pc[good]=posterior(p[good],oldcal)
        td=temporal(q[:,:,0],refs[c,:,0])
        base=rank_score(c,dense,a,b)
        anc=identifiers(base,c)
        old,_=corrected(c,pc,base,"C",.3,corrector)
        perm=np.argsort(-base,axis=1,kind="stable")
        ci=np.take_along_axis(c,perm,axis=1)
        pr=np.take_along_axis(pc,perm,axis=1)
        cc=proposal(pr,ci,anc,"C",.025)[0]
        dd=proposal(pr,ci,anc,"D",.025)[0]
        prep=materialize(c,base[:,:200],prob,a,b,td,anc,old,cc,dd,anc,np.zeros_like(base),good)
        baseline=resolve(c,base[:,:200],prob,a,b,td,good,prep,
                        np.array(settings["vote_weights_V19C_V20C_V20D"]),
                        settings["temporal_conditional_means"],settings["relative_margin"],
                        ("C1-relative-metadata",))["C1-relative-metadata"][0]
        return design(c,a,b,dense,prob,td,q,stats(refs),
                      [tokens(" ".join(r["text"] for r in row)) for row in reviews],products,(old,cc,dd)),baseline,prep[0]

    def save(tag,ids,gold,rank,dispute,x,extra=None):
        np.save(out/f"{tag}-features.npy",x)
        np.savez(out/f"{tag}-alignment.npz",ids=ids,gold=gold,baseline=rank,dispute=dispute,
                 **({} if extra is None else extra))

    proxy_gold=np.array([r["gold"] for r in proxy["rows"]])
    assert len(np.unique(proxy_gold))==len(proxy_gold)
    selection=np.array([r["partition"]=="selection" for r in proxy["rows"]])
    # Disjoint review subsets and immutable background references are shared across the pair.
    for tag,masked in (("seen",False),("unseen",True)):
        parts=[]
        for start in range(0,len(proxy_gold),128):
            ix=np.arange(start,min(start+128,len(proxy_gold)))
            refs=gallery(data,proxy,ix,background,3,True)
            reviews=[[data["train"][proxy["rows"][i]["row"]]["reviews"][j]
                     for j in proxy["rows"][i]["query_reviews"]] for i in ix]
            parts.append(pred_bundle(pa["ids"][ix],pa["V6.3"][ix],pa["V8.0"][ix],pa["dense"][ix],
                                     reviews,refs,proxy_gold[ix] if masked else None))
        x,br,di=(np.concatenate(z) for z in zip(*parts))
        save(tag,pa["ids"],proxy_gold,br,di,x,{"selection":selection})
        print(tag,"features completed",flush=True)

    def profile(rows):
        blocked={clean(r["text"]) for row in rows for r in row}
        refs=np.full((len(items),5,5),np.nan,dtype="f")
        for j,rs in pool.items():
            allowed=[r for r in rs if clean(r["text"]) not in blocked]
            if len(allowed)>=5:
                refs[j]=measurements(allowed[:5])
        return refs

    # Five-review stress set excludes every product used in the matched proxy.
    hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)[1]
    use=~np.isin(data["labels"][val][hold],proxy_gold)
    idx=hold[use]
    c=np.load(ART/CACHE/"validation-500.npy",mmap_mode="r")[idx]
    valid_ids,nn,_=v11.sources(Path("."),ART,data,val,split,False)
    np.testing.assert_array_equal(valid_ids[idx],c[:,:200])
    rows=[data["train"][val[i]]["reviews"] for i in idx]
    rprofile=profile(rows)
    block=[]
    for i in range(0,len(c),128):
        sl=slice(i,i+128)
        block.append(pred_bundle(c[sl],nn["V6.3"][idx[sl]],nn["V8.0"][idx[sl]],
                                 np.full(c[sl].shape,np.nan,"f"),rows[sl],rprofile))
    x,br,di=(np.concatenate(z) for z in zip(*block))
    # Reconstruct the historical V24-C1 comparator on the same original holdout.
    with np.load(V17/"held-D.npz") as z: va=z["candidates"][use]
    with np.load(V15/"validation-R_top10.npz") as z: vr=z["held_out"][use]
    with np.load(V17/"light-validation.npz") as z: light=z["held_out"][use]
    with np.load(V19/"held-C.npz") as z: v19=z["candidates"][use]
    with np.load(V19/"held-D.npz") as z: vp=z["match_probabilities"][use]
    order=np.column_stack((np.argsort(-vr,axis=1,kind="stable"),200+np.argsort(-light[:,200:],axis=1,kind="stable")))
    ci=np.take_along_axis(c,order,axis=1); pp=np.take_along_axis(vp,order,axis=1)
    dd=proposal(pp,ci,va,"D",.025)[0]; cc=proposal(pp,ci,va,"C",.025)[0]
    a,b=(nn[k][idx] for k in ("V6.3","V8.0"))
    dates=temporal(read_raw_review_dates(rows),rprofile[c,:,0])
    known=np.isfinite(vp)|np.isfinite(rprofile[c,:2,0]).all(2)
    ready=materialize(c,vr,vp,a,b,dates,va,v19,cc,dd,va,np.zeros_like(vp),known)
    br=resolve(c,vr,vp,a,b,dates,known,ready,np.array(settings["vote_weights_V19C_V20C_V20D"]),
               settings["temporal_conditional_means"],settings["relative_margin"],
               ("C1-relative-metadata",))["C1-relative-metadata"][0]
    save("five",c,data["labels"][val][idx],br,ready[0],x)
    print("five features completed",flush=True)

    test_ids,nn,_=v11.sources(Path("."),ART,data,val,split,True)
    bundle=ART/"V6.3/69c6632b070bd37c/final-depth-200"/("test-"+file_sha(Path("test_queries.json"))[:16])
    dense=load_bundle(bundle)[5]
    with np.load(V17/"final-scores.npz") as z:
        c=z["candidates"]
        assert z["query_ids"].tolist()==qids and z["catalog_item_ids"].tolist()==items
    np.testing.assert_array_equal(test_ids,c[:,:200])
    br=archived(V24/"2022320108_final_V24-C1-relative-metadata.csv")
    di=archived(ORIGINAL)
    rows=[r["reviews"] for r in data["test"]]
    rprofile=profile(rows)
    tx=np.lib.format.open_memmap(out/"test-features.npy",mode="w+",dtype="f",shape=(*c.shape,len(SCHEMA)))
    for i in range(0,len(c),128):
        sl=slice(i,i+128)
        tx[sl]=pred_bundle(c[sl],nn["V6.3"][sl],nn["V8.0"][sl],dense[sl],rows[sl],rprofile)[0]
    tx.flush()
    np.savez(out/"test-alignment.npz",ids=c,baseline=br,dispute=di,query_ids=qids,item_ids=items)
    observed={}
    for tag in ("seen","unseen","five","test"):
        matrix=np.load(out/f"{tag}-features.npy",mmap_mode="r")
        n,k,width=matrix.shape
        counts=np.zeros(width,dtype=np.int64)
        for start in range(0,n,128):
            counts+=np.isfinite(matrix[start:start+128]).sum((0,1))
        observed[tag]={"query_count":n,"candidate_count":k,
                       "availability":dict(zip(SCHEMA,(counts/(n*k)).tolist()))}
    write_json(out/"feature-availability.json",observed)
    write_json(out/"feature-schema.json",{"columns":SCHEMA,"split":split,"proxy_identity":identity,
               "availability":{"raw_cross":"top 200","cosine":"top 200 proxy/test; absent five-review validation",
               "metadata":"reference-dependent; no gold mask indicator","lexical":"catalog title overlap",
               "decisions":"same reconstruction from independent V19 model across partitions",
               "excluded":"V11–V17 supervised scores, V21-C, and V24-C1 as learned features due to proxy overlap/incompatible caches; V24-C1 used as conservative anchor"}})
    print("test features completed",flush=True)
