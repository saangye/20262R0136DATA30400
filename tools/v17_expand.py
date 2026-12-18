"""Selective CPU reranking of frozen V5.1 top-500 candidates."""
import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from pipelines import v11
from pipelines.bm25 import build_bm25
from pipelines.common import check_rankings, configure, load_data, query_text, validation_split, write_json, write_submission
from pipelines.ensemble_submit import ranks
from pipelines.v10 import CACHE, atomic_npz, file_sha, key, rss_bytes
from tools.v14_temporal import ART, ROOT, dates, interval, temporal_features
from tools.v15_metadata import PREV, extra_features, fit, predict, review_targets, top

V15=ART/"V15/5993f9a663ff223f"
GRID=(.01,.025,.05,.10,.20,.35,1.01)


def lexical(out,data,rows,ids):
    out.mkdir(exist_ok=True)
    paths=[out/f"{i:06}.npz" for i in range(0,len(rows),64)]
    indexes=[]
    start=time.monotonic()
    if not all(p.exists() for p in paths):
        fields=data["product_fields"]
        for docs in (data["documents"],[r[0] for r in fields],[" ".join(r[1:]) for r in fields]):
            vec,_,index=build_bm25(docs)
            indexes.append((vec,index))
    pieces=[]
    for path in tqdm(paths,desc="Top-500 lexical batches"):
        i=int(path.stem)
        candidates=ids[i:i+64]
        if not path.exists():
            begun=time.monotonic()
            texts=[query_text(r) for r in rows[i:i+64]]
            values=[]
            for vec,index in indexes:
                score=(vec.transform(texts)@index).toarray()
                values.append(np.take_along_axis(score,candidates,axis=1).astype("f"))
            title=3*values[1]+values[2]
            cols=np.stack([*values,title],axis=2)
            atomic_npz(path,values=cols)
            if i==0:
                print(f"Lexical index + first block {time.monotonic()-start:.1f}s; projected scoring {(time.monotonic()-begun)*len(paths):.1f}s",flush=True)
        with np.load(path,allow_pickle=False) as z:
            piece=z["values"]
        if piece.shape!=(*candidates.shape,4):
            raise ValueError("Invalid lexical cache")
        pieces.append(piece)
    return np.concatenate(pieces)


def feature_block(out,data,rows,ids,pri,metadata,cached):
    bm=lexical(out,data,rows,ids)
    rank=np.broadcast_to(np.arange(1,501),ids.shape)
    cols=[rank,1/rank]
    for i in range(4):
        s=bm[:,:,i]
        cols.extend((s,ranks(s),s.max(1,keepdims=True)-s,(s-s.mean(1,keepdims=True))/np.maximum(s.std(1,keepdims=True),1e-5)))
    cols.append(abs(ranks(bm[:,:,0])-rank))
    tt=dates(rows)
    mt=review_targets(rows)
    temporal=[]
    for i in range(0,len(ids),128):
        chunk=ids[i:i+128]
        temporal.append(np.concatenate((temporal_features(pri,chunk,tt[i:i+128],(0,)),
                        extra_features(metadata,pri,chunk,tt[i:i+128],mt[i:i+128],[1])),axis=2))
    # Reuse candidate-independent V11 lexical/attribute columns for the original
    # prefix. These features depend only on a review and product, not pool size.
    names=json.loads((cached/"features.json").read_text())
    eda=v11.eda
    signal=[j for j,s in enumerate(eda.SIGNALS) if s!="temporal_compatibility"]
    lex_names=[f"C_{eda.SIGNALS[j]}{suffix}" for j in signal for suffix in ("","_available")]
    attr=v11.matrix(cached,len(ids),200,[names.index(n) for n in lex_names])
    extended=np.empty((len(ids),500,len(lex_names)),dtype="f")
    extended[:,:200]=attr
    del attr
    # The existing aggregate extractor defines exactly the same lexical feature schema.
    profiles,df=eda.catalog_profiles(data)
    for i,row in enumerate(tqdm(rows,desc="Attributes for ranks 201–500")):
        a,b=eda.signal_row([r["text"] for r in row["reviews"]],[profiles[j] for j in ids[i,200:]],np.nan,df)
        extended[i,200:]=np.stack((a[:,signal],b[:,signal]),axis=2).reshape(300,-1)
    return np.concatenate((np.stack(cols,axis=2).astype("f"),np.concatenate(temporal),extended),axis=2)


def proposal(ids,v15,light,x):
    # One promotion at most, against the unchanged rank-10 boundary.
    order=np.argsort(-v15,axis=1,kind="stable")
    best=order[:,:10]
    boundary=best[:,9]
    outer=200+np.argmax(light[:,200:],axis=1)
    row=np.arange(len(ids))
    light_rank=ranks(light)
    gap=light[row,outer]-light[row,boundary]
    margin=v15[row,best[:,0]]-v15[row,boundary]
    # Within-query margins, rank disagreement, BM25 and temporal evidence.
    scale=np.maximum(light.std(1),1e-6)
    pair=np.column_stack((gap/scale,light_rank[row,outer],light_rank[row,boundary],margin,
                          x[row,outer,2]-x[row,boundary,2],x[row,outer,14]-x[row,boundary,14],
                          x[row,outer,20]-x[row,boundary,20],outer+1,
                          np.ones(len(ids)),np.zeros(len(ids))))
    # Two candidate examples per query, with explicit cross-encoder availability.
    inverse=pair.copy()
    inverse[:,[0,4,5,6]]*=-1
    inverse[:,[1,2]]=pair[:,[2,1]]
    inverse[:,7]=boundary+1
    inverse[:,8:]=pair[:,8:][:,::-1]
    return np.take_along_axis(ids,best,axis=1),ids[row,outer],pair,inverse


def calibrate(p,q,base,outer,gold,method):
    if method=="C":
        target=(outer==gold).astype(int)
        features=p[:,:8]
    else:
        features=np.r_[p,q]
        target=np.r_[outer==gold,base[:,9]==gold].astype(int)
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=200,random_state=42))
    model.fit(np.nan_to_num(features,nan=0,posinf=0,neginf=0),target)
    return model


def probability(model,p,q,method):
    if method=="C":
        return model.predict_proba(np.nan_to_num(p[:,:8],nan=0,posinf=0,neginf=0))[:,1]
    probs=[model.predict_proba(np.nan_to_num(x,nan=0,posinf=0,neginf=0))[:,1] for x in (p,q)]
    return np.maximum(0,probs[0]-probs[1])


def promote(base,outer,prob,threshold):
    accept=prob>=threshold
    pred=base.copy()
    pred[accept,9]=outer[accept]
    return pred,accept


def statistics(pred,gold,base,ids):
    inside=(ids[:,:200]==gold[:,None]).any(1)
    outside=(ids[:,200:]==gold[:,None]).any(1)
    # Count all expanded candidates, including multiple promotions by the standalone ranker.
    additions=~np.any(pred[:,:,None]==ids[:,None,:200],axis=2)
    n=int(additions.sum())
    hits=int((additions&(pred==gold[:,None])).sum())
    return {**v11.paired(pred,gold,base),"ci95":interval(base,pred,gold),
            "recall_at_500":float((inside|outside).mean()),"recovered_retrieval":int(outside.sum()),
            "promotions":n,"correct_promotions":hits,"promotion_precision":hits/n if n else None,
            "inside_200":dict(queries=int(inside.sum()),**v11.paired(pred[inside],gold[inside],base[inside])),
            "outside_200":dict(queries=int(outside.sum()),**v11.paired(pred[outside],gold[outside],base[outside]))}


def main():
    start=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42,TOP_K=10,K1=1.5,B=.75,EPSILON=.25))
    data=load_data(Path("."),include_product_fields=True)
    _,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    frozen,scores,cfg=v11.sources(Path("."),ART,data,val,split,False)
    cache=ART/CACHE
    ids=np.load(cache/"validation-500.npy",allow_pickle=False)
    gold=data["labels"][val]
    check_rankings(ids,len(val),500,len(data["item_ids"]))
    assert np.array_equal(frozen,ids[:,:200])
    original=json.loads((ROOT/"report.json").read_text())
    assert original["identity"]["split"]==split
    assert all(file_sha(Path(n))==h for n,h in original["identity"]["data"].items())
    assert v11.key_digest(frozen)==original["identity"]["candidates"]
    assert all(v11.key_digest(a)==original["identity"]["validation_scores"][m] for m,a in scores.items())
    previous=json.loads((V15/"report.json").read_text())
    order=np.random.default_rng(42).permutation(len(ids))
    select,hold=np.array_split(order,2)
    with np.load(V15/"validation-R_top10.npz",allow_pickle=False) as saved:
        vsel,vheld=saved["selection"],saved["held_out"]
    base_held=top(frozen[hold],vheld)
    base_sel=top(frozen[select],vsel)
    actual=v11.measures(base_held,gold[hold])
    assert abs(actual["Recall@10"]-previous["metrics"]["R_top10"]["held_out"]["Recall@10"])<1e-12
    assert abs(actual["MRR@10"]-previous["metrics"]["R_top10"]["held_out"]["MRR@10"])<1e-12
    recall={str(k):float((ids[:,:k]==gold[:,None]).any(1).mean()) for k in (200,500)}
    assert recall=={"200":.92675,"500":.978}
    print("V15 score cache and Dense retrieval baseline reproduced",actual,recall,flush=True)
    with np.load(PREV/"profiles.npz",allow_pickle=False) as z: pri=z["priors"]
    with np.load(V15/"metadata.npz",allow_pickle=False) as z: product=z["product"]
    identity=[file_sha(Path(__file__)),file_sha(V15/"report.json"),v11.key_digest(ids),split]
    out=ART/"V17"/key(identity)[:16]
    out.mkdir(parents=True,exist_ok=True)
    rows=[data["train"][i] for i in val]
    fpath=out/"validation-features.npy"
    if not fpath.exists():
        x=feature_block(out/"lexical-validation",data,rows,ids,pri,product,ROOT/"validation")
        temp=out/".validation-features.npy"
        np.save(temp,x)
        temp.replace(fpath)
    else:
        x=np.load(fpath,mmap_mode="r",allow_pickle=False)
    y=(ids==gold[:,None]).astype("i1")
    folds=list(GroupKFold(3).split(select,groups=gold[select]))
    oof=np.empty((len(select),500),dtype="f")
    for n,(tr,ev) in enumerate(folds,1):
        shard=out/f"light-fold-{n}.npz"
        tick=time.monotonic()
        if not shard.exists():
            model=fit(x[select[tr]],y[select[tr]],"top")
            atomic_npz(shard,scores=predict(model,x[select[ev]],"top").astype("f"))
        with np.load(shard) as z: oof[ev]=z["scores"]
        print(f"Lightweight CV fold {n}/3 {time.monotonic()-tick:.1f}s",flush=True)
    model=fit(x[select],y[select],"top")
    model.booster_.save_model(str(out/"light-selection.txt"))
    hp=predict(model,x[hold],"top")
    atomic_npz(out/"light-validation.npz",selection=oof,held_out=hp)
    b,o,p,q=proposal(ids[select],vsel,oof,x[select])
    bh,oh,ph,qh=proposal(ids[hold],vheld,hp,x[hold])
    report={"identity":identity,"dense_full_recall":recall,"full_retrieval_recovered":int(((ids[:,200:]==gold[:,None]).any(1)).sum()),
            "score_coverage":"Rank only. No query embeddings or full top-500 cosines verified.",
            "metrics":{"A":{"held":statistics(base_held,gold[hold],base_held,ids[hold])},
                       "B":{"selection":v11.measures(top(ids[select],oof),gold[select]),
                            "held":statistics(top(ids[hold],hp),gold[hold],base_held,ids[hold])}}}
    calibrators={}
    for mode in ("C","D"):
        calibration=np.empty(len(select))
        for tr,ev in folds:
            c=calibrate(p[tr],q[tr],b[tr],o[tr],gold[select[tr]],mode)
            calibration[ev]=probability(c,p[ev],q[ev],mode)
        thresholds=[]
        for t in GRID:
            pred,_=promote(b,o,calibration,t)
            thresholds.append((t,v11.paired(pred,gold[select],b)))
        threshold,selection=max(thresholds,key=lambda a:(a[1]["Recall@10"],a[1]["MRR@10"],a[0]))
        c=calibrate(p,q,b,o,gold[select],mode)
        calibrators[mode]=c
        chance=probability(c,ph,qh,mode)
        pred,mask=promote(bh,oh,chance,threshold)
        atomic_npz(out/f"held-{mode}.npz",candidates=pred,promoted=mask)
        report["metrics"][mode]={"threshold":threshold,"selection":selection,"held":statistics(pred,gold[hold],base_held,ids[hold])}
    chosen=max(("C","D"),key=lambda k:(report["metrics"][k]["selection"]["Recall@10"],report["metrics"][k]["selection"]["MRR@10"]))
    selected=report["metrics"][chosen]
    valid=selected["selection"]["delta"]>0 and selected["held"]["ci95"][0]>0
    report.update(selected=chosen,decision="generate" if valid else "retain_V15",seconds=time.monotonic()-start,peak_rss_bytes=rss_bytes(),
                  calibration_note="Selection-only OOF scores. At most one promotion, replacing rank 10; existing first nine ranks are fixed.")
    write_json(out/"report.json",report)
    if valid:
        test_name="test-"+file_sha(Path("test_queries.json"))[:16]+"-500.npy"
        test=np.load(cache/test_name,allow_pickle=False)
        check_rankings(test,len(data["test_ids"]),500,len(data["item_ids"]))
        with np.load(V15/"final-alignment.npz") as z:
            assert np.array_equal(test[:,:200],z["candidates"]) and z["query_ids"].tolist()==data["test_ids"]
            assert z["catalog_item_ids"].tolist()==data["item_ids"]
        cached=ROOT/"test-e74427355307c3d8"
        test_x=feature_block(out/"lexical-test",data,data["test"],test,pri,product,cached)
        # Keep the selection-fitted lightweight model so calibration sees the same score distribution.
        raw=np.load(V15/"final-R_top10.npy",mmap_mode="r")
        final, decisions, light_scores, chances=[],[],[],[]
        for i in range(0,len(test),128):
            t=test[i:i+128]
            a=test_x[i:i+128]
            light=predict(model,a,"top").astype("f")
            b,o,p,q=proposal(t,1/(20+ranks(raw[i:i+128])),light,a)
            probability_test=probability(calibrators[chosen],p,q,chosen)
            pred,mask=promote(b,o,probability_test,selected["threshold"])
            final.append(pred); decisions.append(mask); light_scores.append(light); chances.append(probability_test)
        atomic_npz(out/"final-scores.npz",candidates=test,lightweight=np.vstack(light_scores),
                   promoted=np.concatenate(decisions),confidence=np.concatenate(chances),
                   query_ids=np.asarray(data["test_ids"]),catalog_item_ids=np.asarray(data["item_ids"]))
        dest=out/"2022320108_final.csv"
        if not dest.exists(): write_submission(dest,data["test_ids"],np.vstack(final),data["item_ids"])
        report.update(submission=str(dest),seconds=time.monotonic()-start)
        write_json(out/"report.json",report)
    print(out/"report.json",report["decision"],flush=True)


if __name__=="__main__":
    main()
