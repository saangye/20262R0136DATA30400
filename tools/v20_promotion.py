"""Audit V19 and test guarded rank-10 promotion on CPU."""
import json
from pathlib import Path
import time

from joblib import load
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.bm25 import build_bm25
from pipelines.common import configure, load_data, top_k, validation_split, write_json
from pipelines.ensemble_submit import ranks
from pipelines.v10 import CACHE, file_sha, key
from tools.v14_temporal import interval
from tools.v19_matching import V15, V17, candidate_scores, index_profiles, measurements, posterior

ART=Path("artifacts")
V19=ART/"V19/0112e550b18e6c8b"
BANDS=((11,20),(21,50),(51,100),(101,200),(201,500))


def sparse_proxy(documents,queries):
    vec,_,bm=build_bm25(documents)
    indexes=[]
    for analyzer,ngram in (("word",(1,2)),("char_wb",(3,4))):
        encoder=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,max_features=45000,min_df=2,dtype=np.float32)
        indexes.append((encoder,encoder.fit_transform(documents).T.tocsr()))
    result=[]
    for i in range(0,len(queries),16):
        rows=queries[i:i+16]
        lexical=(vec.transform(rows)@bm).toarray()
        score=.5/(20+ranks(lexical))
        for encoder,index in indexes:
            similarity=(encoder.transform(rows)@index).toarray()
            score+=.25/(20+ranks(similarity))
        result.extend(top_k(s,500) for s in score)
    return np.array(result)


def proposal(prob,ordering,base,mode,threshold):
    eligible=np.isfinite(prob)&~np.any(ordering[:,:,None]==base[:,None,:],axis=2)
    if mode in ("C","D"):
        eligible[:,50:]=False
    available=np.where(eligible,prob,-np.inf)
    index=available.argmax(1)
    row=np.arange(len(base))
    best=available[row,index]
    accept=np.isfinite(best)&(best>=threshold)
    if mode=="D":
        available[row,index]=-np.inf
        runner_up=available.max(1)
        accept &= (best-np.maximum(np.where(np.isfinite(runner_up),runner_up,0),0)>=.025)
        # Require strong support from the existing ranking as a second independent signal.
        accept &= index<30
    prediction=base.copy()
    prediction[accept,9]=ordering[row,index][accept]
    return prediction,accept,index+1


def measure(pred,base,gold,accept,rank):
    hits=accept&(pred[:,9]==gold)
    n=int(accept.sum())
    return {**v11.paired(pred,gold,base),"ci95":interval(base,pred,gold),
            "attempts":n,"correct":int(hits.sum()),"precision":float(hits.sum()/n) if n else None,
            "coverage":n/len(gold),"queries":len(gold),
            "bands":{f"{a}-{b}":{"attempts":int((accept&(rank>=a)&(rank<=b)).sum()),
                                "correct":int((hits&(rank>=a)&(rank<=b)).sum())} for a,b in BANDS}}


def main():
    started=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42,TOP_K=10,K1=1.5,B=.75,EPSILON=.25))
    data=load_data(Path("."))
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    frozen=json.loads((V17/"report.json").read_text())
    truth=data["labels"][val]
    ids=np.load(ART/CACHE/"validation-500.npy",allow_pickle=False)
    assert v11.key_digest(ids)==frozen["identity"][2]
    _,hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)
    gold=truth[hold]
    ids=ids[hold]
    with np.load(V17/"held-D.npz",allow_pickle=False) as z: base=z["candidates"]
    old=v11.measures(base,gold)
    assert all(abs(old[k]-frozen["metrics"]["D"]["held"][k])<1e-12 for k in old)
    with np.load(V19/"held-D.npz",allow_pickle=False) as z:
        assert np.array_equal(z["rows"],hold)
        previous=z["candidates"]; cached_prob=z["match_probabilities"]
    with np.load(V15/"validation-R_top10.npz",allow_pickle=False) as z: raw=z["held_out"]
    with np.load(V17/"light-validation.npz",allow_pickle=False) as z: light=z["held_out"]
    _,cross,_=v11.sources(Path("."),ART,data,val,split,False)
    within=np.argsort(-raw,axis=1,kind="stable")
    outer=200+np.argsort(-light[:,200:],axis=1,kind="stable")
    permutation=np.column_stack((within,outer))
    ordering=np.take_along_axis(ids,permutation,axis=1)
    probability=np.take_along_axis(cached_prob,permutation,axis=1)
    # Existing V17 top ten are protected even if their last item is outside the top-200.
    old_hit=(base==gold[:,None]).any(1)
    lost=old_hit&~(previous==gold[:,None]).any(1)
    changed=~np.any(previous[:,:,None]==base[:,None,:],axis=2)
    rr,cc=np.where(changed&lost[:,None])
    indices=np.argmax(previous[rr,cc,None]==ids[rr],axis=1)
    ranked_indices=np.argsort(permutation,axis=1)[rr,indices]+1
    incumbent=np.argmax(base[:,9,None]==ids,axis=1)
    paired_inner=(indices<200)&(incumbent[rr]<200)
    def avg(a):
        a=np.asarray(a);a=a[np.isfinite(a)]
        return float(a.mean()) if len(a) else None
    cross_stats={}
    for name,values in cross.items():
        score=values[hold]
        adjusted=ranks(score)
        idx=indices[paired_inner]; rows=rr[paired_inner]
        cross_stats[name]={"mean_promoted_rank":avg(adjusted[rows,idx]),
                           "mean_margin_vs_incumbent":avg(score[rows,idx]-score[rows,incumbent[rows]])}
    comparable_prob=cached_prob[rr,indices]
    audit={"lost":int(lost.sum()),"protected_by_top_nine":int((lost&(base[:,:9]==gold[:,None]).any(1)).sum()),
           "promoted_pairs_on_lost_queries":len(rr),"mean_false_promotion_probability":avg(comparable_prob),
           "mean_false_promotion_dense_rank":avg(indices+1),
           "avg_v15_score_margin_vs_incumbent":avg(raw[rr[paired_inner],indices[paired_inner]]-raw[rr[paired_inner],incumbent[rr[paired_inner]]]),
           "cross_agreement":cross_stats,
           "original_rank_bands":{f"{lo}-{hi}":int(((ranked_indices>=lo)&(ranked_indices<=hi)).sum()) for lo,hi in BANDS},
           "full_unseen_candidate_prior":"No gold reference profile by original product-disjoint split. Promotion cannot recover these gold products."}
    assert not set(data["labels"][train])&set(gold)
    identity=[file_sha(Path(__file__)),file_sha(V19/"report.json"),file_sha(V17/"report.json"),split]
    out=ART/"V20"/key(identity)[:16]
    out.mkdir(parents=True,exist_ok=True)
    if (out/"report.json").exists():
        print(out/"report.json"); return
    # Reproduce V19 product cohorts exactly and only use selection and held-out products.
    rng=np.random.default_rng(42)
    pool=index_profiles(data,train)
    eligible=[p for p,r in pool.items() if len(r)>=5 and np.isfinite(measurements(r)[:,0]).all()]
    products=rng.permutation(eligible)[:9000]
    blocks=np.array_split(products,6)
    rows={}
    for p in products:
        rows[p]=[pool[p][j] for j in rng.permutation(len(pool[p]))[:5]]
    model,cols,calibrator,_=load(V19/"correction-D.joblib")
    queries=blocks[4:]
    queries_text=[" ".join(r["text"] for r in rows[p][2:]) for p in np.concatenate(queries)]
    tick=time.monotonic()
    catalog=sparse_proxy(data["documents"],queries_text)
    sparse_seconds=time.monotonic()-tick
    proxy=[]
    for products,ix in zip(queries,np.array_split(np.arange(len(catalog)),2)):
        refs=np.full((len(data["item_ids"]),5,5),np.nan,dtype="f")
        seen=np.arange(len(products))>=len(products)//2
        refs[products[seen],:2]=np.stack([measurements(rows[p][:2]) for p in products[seen]])
        q=np.stack([measurements(rows[p][2:]) for p in products])
        score,_=candidate_scores(catalog[ix],q,refs,model,cols)
        known=np.isfinite(score);score[known]=posterior(score[known],calibrator)
        proxy.append((catalog[ix],score,products,seen))
    cs,ps,ys,ss=proxy[0]; ch,ph,yh,sh=proxy[1]
    result={}
    for mode in ("B","C","D"):
        tests=[]
        for threshold in (.025,.05,.075,.10,.15,.25,1.01):
            p,a,r=proposal(ps,cs,cs[:,:10],mode,threshold)
            metrics=v11.paired(p,ys,cs[:,:10])
            tests.append((threshold,metrics,int(a.sum())))
        threshold,selection,_=max(tests,key=lambda t:(t[1]["Recall@10"],t[1]["MRR@10"],-t[2]))
        pred,accept,rank=proposal(ph,ch,ch[:,:10],mode,threshold)
        real,real_accept,real_rank=proposal(probability,ordering,base,mode,threshold)
        assert np.array_equal(real[:,:9],base[:,:9])
        result[mode]={"threshold":threshold,"selection":selection,"trade_off":tests,
                      "seen":measure(pred[sh],ch[sh,:10],yh[sh],accept[sh],rank[sh]),
                      "withheld":measure(pred[~sh],ch[~sh,:10],yh[~sh],accept[~sh],rank[~sh]),
                      "actual":measure(real,base,gold,real_accept,real_rank)}
        gain=result[mode]["seen"]["delta"]
        loss=result[mode]["actual"]["delta"]
        result[mode]["illustrative_sensitivity"]={str(x):x*gain+(1-x)*loss for x in (0,.25,.5,.75,1)}
        result[mode]["illustrative_break_even"]=(-loss/(gain-loss) if loss<0<gain else (0 if loss>=0 else None))
    report={"identity":identity,"decision":"retain_V17","audit":audit,"baseline":old,
            "proxy_baselines":{"seen":v11.measures(ch[sh,:10],yh[sh]),"withheld":v11.measures(ch[~sh,:10],yh[~sh])},
            "results":result,"strong_baseline_seen_available":False,
            "proxy_note":"Review-disjoint BM25, word and character TF-IDF rank fusion. C and D use sparse rank for proxy gating and cached V15 rank for real unseen gating.",
            "sensitivity_note":"Illustrative only. Proxy and neural baselines differ.",
            "minimal_neural_plan":{"queries":512,"candidate_depth":200,"cross_pairs_per_model":102400,
                 "checkpoints":["frozen V5.1 BERT retriever","V6.3 BERT reranker","V8.0 ELECTRA reranker"],
                 "estimated_cross_scoring_minutes_at_280_pairs_per_second":12.2,
                 "notes":"Both cross models, plus fresh review embeddings and preprocessing. Saved catalog embeddings reusable. 512 is a feasibility check; measuring small Recall gains would require more queries."},
            "runtime_seconds":time.monotonic()-started,"sparse_proxy_seconds":sparse_seconds}
    write_json(out/"report.json",report)
    reg=ART/"experiment_registry.json"
    registry=json.loads(reg.read_text())
    registry["V20"]={"experiment_id":"V20","status":"complete","decision":"retain_V17","report":str(out/"report.json"),
                     "runtime_seconds":report["runtime_seconds"],"kaggle_public_recall_at_10":None}
    write_json(reg,registry)
    print(out/"report.json")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
