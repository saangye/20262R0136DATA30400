"""CPU ranking on immutable frozen-retriever candidate lists."""
import json
from pathlib import Path
import time

import numpy as np
from tqdm.auto import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB

from .common import check_course_counts, load_data, query_text, validation_split, write_json, write_submission
from .bm25 import build_bm25
from .diagnostics import RUNS, load_model_artifacts
from .ensemble_submit import ranks, rank_predictions, measures
from .final_score_cache import BLOCK, load_bundle
from .v10 import CACHE, SPLIT, atomic_npz, file_sha, key, rss_bytes
from tools import product_eda as eda

MODELS = ("V6.3","V8.0")
DEPTHS = (200,150,100)
THREADS = 1
# Only training and logging changed after this feature-cache revision.
FEATURE_SOURCE = "19ebeab2eaa2e9f5cc1ce8522f35c7f59907faef29bdf6f6cd855984ad7f9375"


def inventory(out, test=False):
    config = out/"diagnostics/submission-search/selected-ensemble.json"
    if not config.exists():
        config = config.with_name("configurations.json")
    required = [config,out/"hard_negative_mining/45536f0bddd5411a/manifest.json",out/CACHE/"validation-500.npy"]
    for model,epoch in zip(MODELS,(2,1)):
        root = out/model/RUNS[model]
        required += [root/"report.json"]
        required += [root/"cross"/f"full-epoch-{epoch}"/f"{i:06}.npy" for i in range(0,4000,32)]
        if test:
            bundle=root/"final-depth-200/test-3f175c4a9517df20"
            required.extend(bundle/name for name in ("final.json","manifest.json","candidates.npy","query_ids.json","catalog_item_ids.json"))
            required.extend(bundle/kind/f"{i:06}.npy" for kind in ("relevance","dense") for i in range(0,19858,BLOCK))
    return config,required


def sources(data_dir,out,data,val,split,test):
    cfg_path,required = inventory(out,test)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing validation/FINAL files. First missing: {missing[:4]}")
    cfg = json.loads(cfg_path.read_text())
    if "family_results" in cfg:
        cfg = cfg["family_results"]["ensemble"]["selected"]["config"]
    if (cfg.get("dense_weight") and cfg.get("dense_mode","joint")!="rank_post"):
        raise ValueError("The selected ensemble requires dense cosines absent from validation. Supply its rank-post configuration.")
    parents = {m:(out/m/RUNS[m],json.loads((out/m/RUNS[m]/"report.json").read_text())) for m in MODELS}
    hashes = {"catalog":file_sha(data_dir/"catalog.json"),"labels":file_sha(data_dir/"train_gold.json")}
    arrays = {}
    shared = None
    for m,(root,report) in parents.items():
        if test:
            bundle = root/"final-depth-200"/("test-"+file_sha(data_dir/"test_queries.json")[:16])
            completion = json.loads((bundle/"final.json").read_text())
            meta,qids,items,ids,score,dense = load_bundle(bundle)
            if (completion["status"]!="complete" or meta["experiment_id"]!=m or meta["epoch"]!=report["best_epoch"]
                    or meta["fingerprint"]!=report["fingerprint"] or meta["depth"]!=200
                    or not file_sha(data_dir/"test_queries.json").startswith(meta["test_sha256"])
                    or completion.get("checkpoint_sha256")!=meta.get("checkpoint_sha256")
                    or qids!=data["test_ids"] or items!=data["item_ids"] or report["split_id"]!=split):
                raise ValueError(f"{m} test identity mismatch")
            if shared is not None and not np.allclose(shared,dense,rtol=0,atol=.0002):
                raise ValueError("Test dense scores disagree")
            shared=dense
        else:
            artifact=load_model_artifacts(m,parents,out,data["labels"][val],len(data["item_ids"]),split,hashes)
            ids,score=artifact["ranks"][:,:200],artifact["scores"]
        if arrays and not np.array_equal(candidates,ids):
            raise ValueError("Neural shortlist mismatch")
        candidates=ids
        arrays[m]=score
    return candidates,arrays,cfg


def neural(ids,scores,cfg):
    depth=ids.shape[1]
    local={m:arr[:,:depth] for m,arr in scores.items()}
    order=rank_predictions(np.broadcast_to(np.arange(depth),ids.shape),local,{**cfg,"depth":depth},limit=depth)
    baseline=np.argsort(order,axis=1)+1
    cols=[np.broadcast_to(np.arange(1,depth+1),ids.shape),baseline]
    names=["dense_rank","ensemble_rank"]
    for m,s in local.items():
        r=ranks(s)
        cols.extend([s,r,(s-s.mean(1,keepdims=True))/np.maximum(s.std(1,keepdims=True),1e-6),s.max(1,keepdims=True)-s])
        names.extend([m+"_"+x for x in ("score","rank","z","margin")])
    cols.append(np.abs(cols[3]-cols[7]))
    return np.stack(cols,axis=-1).astype("f"),baseline,names+["rank_disagreement"]


def review_stats(row):
    reviews=row["reviews"]
    years=np.array([eda.review_year(r.get("timestamp")) for r in reviews])
    years=years[np.isfinite(years)]
    values=[len(years)]
    values.extend([years.mean(),np.median(years),years.min(),years.max(),years.std()] if len(years) else [np.nan]*5)
    for field in ("rating","verified_purchase","helpful_vote","length"):
        v=[len(eda.words(r.get("text",""))) if field=="length" else r.get(field) for r in reviews]
        observed=[x for x in v if isinstance(x,(int,float))]
        values.extend([len(observed),np.mean(observed) if observed else np.nan,np.std(observed) if observed else np.nan])
    return np.asarray(values)


class Features:
    def __init__(self,data,train):
        self.profiles,self.df=eda.catalog_profiles(data)
        parts=data["product_fields"]
        self.fields=[[set(eda.words(row[j])) for row in parts] for j in (0,1)]
        self.index=[]
        for corpus in (data["documents"],[r[0] for r in parts],[" ".join(r[1:]) for r in parts]):
            vec,_,matrix=build_bm25(corpus)
            self.index.append((vec,matrix.T.tocsr()))
        self.vec=TfidfVectorizer(max_features=18000,dtype=np.float32)
        labels=np.array(data["categories"])[train]
        texts=[query_text(data["train"][i]) for i in train]
        docs=self.vec.fit_transform(texts)
        self.category=MultinomialNB().fit(docs,labels)
        # Catalog metadata receives predictions from a review-text classifier, no catalog gold category lookup.
        self.cat=np.empty((len(parts),len(self.category.classes_)),dtype=np.float32)
        for i in range(0,len(parts),256):
            self.cat[i:i+256]=self.category.predict_proba(self.vec.transform(data["documents"][i:i+256]))
        self.parents=np.unique([s.split(">")[0].strip() for s in self.category.classes_],return_inverse=True)[1]
        self.memory={}
        unique={}
        for i in train:
            for r in data["train"][i]["reviews"]:
                text=" ".join(r["text"].lower().split())
                if text:
                    unique[text]=int(data["labels"][i]) if text not in unique else -1
        self.review_texts=[t for t,p in unique.items() if p>=0]
        for j,t in enumerate(self.review_texts):
            self.memory.setdefault(unique[t],[]).append(j)
        self.memory_vectors=[]
        for analyzer,ngram in (("word",(1,1)),("char_wb",(3,4))):
            v=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=2,max_features=25000,dtype=np.float32)
            self.memory_vectors.append((v,v.fit_transform(self.review_texts)))
        self.profile_stats={int(data["labels"][i]):review_stats(data["train"][i]) for i in train}

    def seen_proxy(self, data, train):
        # Disjoint reviews per product, no duplicated texts or neural scores.
        rng=np.random.default_rng(42)
        samples=[]
        for i in rng.permutation(train):
            reviews=list(dict.fromkeys(" ".join(r["text"].lower().split()) for r in data["train"][i]["reviews"]))
            if len(reviews)==5 and all(reviews):
                samples.append(reviews)
            if len(samples)==300:
                break
        frequencies={}
        for reviews in samples:
            for text in reviews:
                frequencies[text]=frequencies.get(text,0)+1
        samples=[row for row in samples if all(frequencies[t]==1 for t in row)]
        if len(samples)<11:
            return {"eligible":len(samples),"status":"insufficient unique products"}
        # Fit proxy vocabulary and IDF only on profile-side text.
        profiles=[" ".join(row[:3]) for row in samples]
        queries=[" ".join(row[3:]) for row in samples]
        similarities=[]
        for analyzer,ngram in (("word",(1,1)),("char_wb",(3,4))):
            vectorizer=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,max_features=16000,dtype=np.float32)
            matrix=vectorizer.fit_transform(profiles)
            similarities.append((vectorizer.transform(queries)@matrix.T).toarray())
        score=sum(similarities)
        # Randomized gallery order prevents position-based advantages for tied scores.
        gallery=rng.permutation(len(samples))
        top=gallery[np.argsort(-score[:,gallery],axis=1,kind="stable")[:,:10]]
        return {"eligible":len(samples),"profile_reviews":3,"query_reviews":2,
                **measures(top,np.arange(len(samples))),
                "scope":"Training-only proxy, sampled gallery and fewer reviews. Standard unseen metrics are separate."}

    def row(self,row,ids):
        texts=[r["text"] for r in row["reviews"]]
        joined=" ".join(texts)
        q=set(eda.words(joined))
        meta=review_stats(row)
        signals,available=eda.signal_row(texts,[self.profiles[i] for i in ids],meta[1],self.df)
        features={}
        for j,name in enumerate(eda.SIGNALS):
            prefix="D_" if name=="temporal_compatibility" else "C_"
            features[prefix+name]=signals[:,j]
            features[prefix+name+"_available"]=available[:,j]
        bm=[(matrix[ids]@v.transform([joined]).T).toarray().ravel() for v,matrix in self.index]
        for name,score in (("bm25",bm[0]),("title_bm25",3*bm[1]+bm[2])):
            features["C_"+name]=score
            features["C_"+name+"_rank"]=ranks(score[None,:])[0]
        for j,field in enumerate(self.fields):
            matches=[q & field[i] for i in ids]
            freq={}
            for terms in matches:
                for t in terms:
                    freq[t]=freq.get(t,0)+1
            features[f"C_field{j}_overlap"]=[len(t) for t in matches]
            features[f"C_field{j}_contrast"]=[sum(np.log((1+len(ids))/(1+freq[t])) for t in ts) for ts in matches]
        for j,value in enumerate(meta):
            features[f"D_review_stat_{j}"]=np.full(len(ids),value)
        probs=self.category.predict_proba(self.vec.transform([joined]))[0]
        features["E_category"]=self.cat[ids]@probs
        coarse=np.bincount(self.parents,weights=probs)
        features["E_parent"]=self.cat[ids]@coarse[self.parents]
        normalized={" ".join(t.lower().split()) for t in texts}
        eligible=[[j for j in self.memory.get(i,[]) if self.review_texts[j] not in normalized] for i in ids]
        features["F_profile_count"]=[len(x) for x in eligible]
        for i,(v,matrix) in enumerate(self.memory_vectors):
            query=v.transform(texts)
            flat=[j for group in eligible for j in group]
            similarity=(matrix[flat]@query.T).toarray() if flat else np.empty((0,len(texts)))
            offset=0
            agg=np.full((len(ids),4),np.nan)
            for k,group in enumerate(eligible):
                if group:
                    best=similarity[offset:offset+len(group)].max(axis=0)
                    agg[k]=[best.mean(),best.max(),best.min(),(best>.15).sum()]
                offset+=len(group)
            for j,name in enumerate(("mean","max","min","support")):
                features[f"F_{i}_{name}"]=agg[:,j]
        for j,name in ((1,"year"),(7,"rating"),(10,"verified"),(13,"helpful")):
            features["F_distance_"+name]=[abs(meta[j]-self.profile_stats[i][j]) if g else np.nan for i,g in zip(ids,eligible)]
        return np.column_stack(list(features.values())).astype("f"),list(features)


def cache_features(folder,data,train,rows,ids):
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/"features.json"
    names=json.loads(manifest.read_text()) if manifest.exists() else None
    builder=None
    start=time.monotonic()
    for i in tqdm(range(0,len(rows),16),desc="Product features",unit="block"):
        path=folder/f"{i:06}.npz"
        if path.exists() and names:
            continue
        if builder is None:
            builder=Features(data,train)
            if folder.name=="validation":
                write_json(folder/"seen_proxy.json",builder.seen_proxy(data,train))
        batch_start=time.monotonic()
        values=[]
        for row,candidates in zip(rows[i:i+16],ids[i:i+16]):
            features,columns=builder.row(row,candidates)
            if names and names!=columns:
                raise ValueError("Feature order mismatch")
            names=columns
            values.append(features)
        if not (folder/"benchmark.json").exists():
            pair_seconds=(time.monotonic()-batch_start)/max(1,len(values)*ids.shape[1])
            write_json(folder/"benchmark.json",dict(sample_queries=len(values),
                sample_pairs=len(values)*ids.shape[1],projected_feature_seconds=pair_seconds*ids.size,
                projected_test_feature_seconds=pair_seconds*19858*ids.shape[1],
                feature_disk_bytes=ids.size*len(names)*4,peak_rss_bytes=rss_bytes()))
            print(f"First block including indexing: {time.monotonic()-start:.1f}s, RSS {rss_bytes()/2**30:.2f} GiB",flush=True)
        atomic_npz(path,x=np.stack(values))
        if not manifest.exists():
            write_json(manifest,names)
    return names


def matrix(folder,n,depth,columns):
    result=np.empty((n,depth,len(columns)),dtype="f")
    for i in range(0,n,16):
        with np.load(folder/f"{i:06}.npz") as part:
            result[i:i+16]=part["x"][:,:depth,columns]
    return result


def fit(x,y,kind):
    from lightgbm import LGBMClassifier,LGBMRanker
    params=dict(n_estimators=100,num_leaves=15,max_depth=4,learning_rate=.04,reg_lambda=12,
                min_child_samples=80,n_jobs=THREADS,random_state=42,verbosity=-1,device_type="cpu",
                deterministic=True,force_col_wise=True)
    flat=x.reshape(-1,x.shape[-1])
    if kind=="lambdarank":
        return LGBMRanker(**params,objective=kind,lambdarank_truncation_level=13).fit(
            flat,y.ravel(),group=np.full(len(y),y.shape[1]))
    return LGBMClassifier(**params,scale_pos_weight=np.sqrt((y.size-y.sum())/max(1,y.sum()))).fit(flat,y.ravel())


def predict(model,x):
    return model.booster_.predict(x.reshape(-1,x.shape[-1]),num_threads=THREADS).reshape(x.shape[:2])


def blend(ids,score,base,w):
    values=w/(20+ranks(score))+(1-w)/(20+base)
    return np.take_along_axis(ids,np.argsort(-values,axis=1,kind="stable")[:,:10],axis=1)


def paired(pred,gold,baseline):
    a=(pred==gold[:,None]).any(1)
    b=(baseline==gold[:,None]).any(1)
    return dict(**measures(pred,gold),recovered=int((a&~b).sum()),lost=int((b&~a).sum()),
                delta=float(a.mean()-b.mean()))


def choose(rows):
    return max(rows,key=lambda r:(r["selection"]["Recall@10"],r["selection"]["MRR@10"]))


def design(folder,names,ids,scores,cfg,depth,family):
    nn,base,neural_names=neural(ids[:,:depth],scores,cfg)
    cols=[i for i,name in enumerate(names) if name[0]<=family]
    x=np.concatenate((nn,matrix(folder,len(ids),depth,cols)),axis=2) if cols else nn
    return x,base,neural_names+[names[i] for i in cols]


def training_log(root,message):
    line=f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line,flush=True)
    with (root/"training.log").open("a") as stream:
        stream.write(line+"\n")


def experiment(root,folder,names,ids,scores,cfg,gold):
    order=np.random.default_rng(42).permutation(len(ids))
    select,hold=np.array_split(order,2)
    if set(gold[select]) & set(gold[hold]):
        raise ValueError("Historical partition shares products")
    reference=rank_predictions(ids,scores,cfg)
    trials=[]
    for depth in tqdm(DEPTHS,desc="Learning-to-rank depths"):
        for family in "BCDE":
            x,base,_=design(folder,names,ids,scores,cfg,depth,family)
            candidates=ids[:,:depth]
            y=(candidates==gold[:,None]).astype("i1")
            for kind in ("lambdarank","binary"):
                cache=root/f"oof-{depth}-{family}-{kind}.npz"
                started=time.monotonic()
                if not cache.exists():
                    oof=np.empty((len(select),depth),dtype="f")
                    for fold,(tr,ev) in enumerate(GroupKFold(5).split(select,groups=gold[select]),1):
                        shard=cache.with_name(f"{cache.stem}-fold-{fold}.npz")
                        tag=f"depth={depth} family={family} model={kind} fold={fold}/5"
                        if shard.exists():
                            with np.load(shard,allow_pickle=False) as saved:
                                oof[ev]=saved["scores"]
                            training_log(root,f"{tag} reused")
                            continue
                        begin=time.monotonic()
                        training_log(root,f"{tag} start · train={len(tr)} eval={len(ev)} threads={THREADS}")
                        model=fit(x[select[tr]],y[select[tr]],kind)
                        trained=time.monotonic()-begin
                        predictions=predict(model,x[select[ev]])
                        atomic_npz(shard,scores=predictions)
                        oof[ev]=predictions
                        training_log(root,f"{tag} complete · fit={trained:.1f}s total={time.monotonic()-begin:.1f}s RSS={rss_bytes()/2**30:.2f} GiB")
                    atomic_npz(cache,scores=oof)
                with np.load(cache) as saved:
                    oof=saved["scores"]
                for w in (.25,.5,.75,1.):
                    pred=blend(candidates[select],oof,base[select],w)
                    trials.append(dict(depth=depth,family=family,kind=kind,weight=w,
                        selection=paired(pred,gold[select],reference[select]),seconds=time.monotonic()-started))
            del x
    selected=[choose([t for t in trials if t["kind"]==kind and t["weight"]==1]) for kind in ("lambdarank","binary")]
    selected.append(choose([t for t in trials if t["weight"]<1]))
    comparisons=[choose([t for t in trials if t["family"]==family]) for family in "BCDE"]
    for t in selected+comparisons:
        if "held_out" in t:
            continue
        d=t["depth"]
        x,base,feature_names=design(folder,names,ids,scores,cfg,d,t["family"])
        y=(ids[:,:d]==gold[:,None]).astype("i1")
        started=time.monotonic()
        training_log(root,f"Held-out fit start · depth={d} family={t['family']} model={t['kind']}")
        model=fit(x[select],y[select],t["kind"])
        training_log(root,f"Held-out fit complete · {time.monotonic()-started:.1f}s")
        pred=blend(ids[hold,:d],predict(model,x[hold]),base[hold],t["weight"])
        t["held_out"]=paired(pred,gold[hold],reference[hold])
        tag=f"{d}-{t['family']}-{t['kind']}-{t['weight']}"
        atomic_npz(root/f"held-{tag}.npz",rows=hold,candidates=pred)
        t["importance"]=dict(zip(feature_names,model.booster_.feature_importance("gain").tolist()))
        if t in selected and t["held_out"]["delta"]>0 and t["selection"]["delta"]>0:
            t["file"]=tag+".txt"
            started=time.monotonic()
            training_log(root,f"Final refit start · {tag}")
            fit(x,y,t["kind"]).booster_.save_model(str(root/t["file"]))
            training_log(root,f"Final refit complete · {tag} {time.monotonic()-started:.1f}s")
        del x
    return dict(baseline={"held_out":measures(reference[hold],gold[hold]),"selection":measures(reference[select],gold[select])},
                trials=trials,selected=selected,ablations=comparisons,
                memory_decision="F excluded: gold products are disjoint from the original training memory. No validated seen-product gain.")


def run_v11(data_dir,out,mode):
    if mode not in {"SMOKE","EDA","EXPERIMENT","FINAL"}:
        raise ValueError("Choose SMOKE, EDA, EXPERIMENT or FINAL")
    started=time.monotonic()
    config,required=inventory(out,True)
    missing=sorted({str(p if p.suffix!=".npy" else p.parent) for p in required if not p.is_file()})
    if mode=="SMOKE":
        ids=np.array([[7,2,9,4,3,5,6,8,0,1]])
        scores={m:np.arange(10,dtype="f")[None,:] for m in MODELS}
        cfg=dict(depth=10,weights={m:.5 for m in MODELS})
        x,b,_=neural(ids,scores,cfg)
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(blend(ids,scores["V6.3"],b,0),rank_predictions(ids,scores,cfg))
        import importlib.util
        result=dict(status="blocked" if missing or not importlib.util.find_spec("lightgbm") else "ready",
                    missing=missing,lightgbm_available=bool(importlib.util.find_spec("lightgbm")))
        if result["status"]=="ready":
            data=load_data(data_dir,include_product_fields=True)
            _,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
            for test in (False,True):
                sources(data_dir,out,data,val,split,test)
        return result
    data=load_data(data_dir,include_product_fields=True)
    check_course_counts(data["stats"])
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    if split!=SPLIT:
        raise ValueError("Original split mismatch")
    identity=dict(split=split,source=FEATURE_SOURCE,eda=file_sha(Path(eda.__file__)),
                  bm25=file_sha(Path(__file__).with_name("bm25.py")),
                  ensemble=file_sha(Path(__file__).with_name("ensemble_submit.py")),
                  data={n:file_sha(data_dir/n) for n in ("catalog.json","train_gold.json","test_queries.json","category_taxonomy.txt")})
    if mode=="EDA":
        root=out/"V11"/key(identity)[:16]
        root.mkdir(parents=True,exist_ok=True)
        destination=root/"eda"
        if not (destination/"report.json").exists():
            cfg_path,inputs=inventory(out)
            if all(p.is_file() for p in inputs):
                candidates,scores,_=sources(data_dir,out,data,val,split,False)
                bundle=root/"eda-validation.npz"
                atomic_npz(bundle,candidates=candidates,split=split,
                           catalog_hash=identity["data"]["catalog.json"],train_hash=identity["data"]["train_gold.json"],**scores)
                eda.run(data_dir,destination,bundle,cfg_path)
            else:
                eda.run(data_dir,destination)
        return dict(status="complete",eda=str(destination/"report.md"),
                    validation_gold_with_training_profile=len(set(data["labels"][train])&set(data["labels"][val])))
    import lightgbm
    ids,scores,cfg=sources(data_dir,out,data,val,split,False)
    identity.update(config=cfg,lightgbm=lightgbm.__version__,candidates=key_digest(ids),
                    validation_scores={m:key_digest(a) for m,a in scores.items()})
    root=out/"V11"/key(identity)[:16]
    root.mkdir(parents=True,exist_ok=True)
    path=root/"report.json"
    if mode=="EXPERIMENT":
        if path.exists():
            return json.loads(path.read_text())
        rows=[data["train"][i] for i in val]
        folder=root/"validation"
        names=cache_features(folder,data,train,rows,ids)
        result=experiment(root,folder,names,ids,scores,cfg,data["labels"][val])
        result["seen_proxy"]=json.loads((folder/"seen_proxy.json").read_text())
        result["benchmark"]=json.loads((folder/"benchmark.json").read_text())
        result.update(status="complete",runtime_seconds=time.monotonic()-started,peak_bytes=rss_bytes(),identity=identity,
                      report=str(path))
        write_json(path,result)
        return result
    report=json.loads(path.read_text())
    selected=[t for t in report["selected"] if t.get("file")]
    if not selected:
        return dict(status="baseline_retained",submissions=[])
    ids,scores,cfg=sources(data_dir,out,data,val,split,True)
    folder=root/("test-"+key([key_digest(ids)]+[key_digest(scores[m]) for m in MODELS])[:16])
    names=cache_features(folder,data,train,data["test"],ids)
    submissions=[]
    for trial in selected:
        model=lightgbm.Booster(model_file=str(root/trial["file"]))
        depth=trial["depth"]
        columns=[i for i,name in enumerate(names) if name[0]<=trial["family"]]
        predictions=[]
        for i in range(0,len(ids),16):
            small=ids[i:i+16,:depth]
            nn,base,_=neural(small,{m:v[i:i+16] for m,v in scores.items()},cfg)
            with np.load(folder/f"{i:06}.npz") as part:
                x=np.concatenate((nn,part["x"][:,:depth,columns]),axis=2)
            s=model.predict(x.reshape(-1,x.shape[-1]),num_threads=THREADS).reshape(small.shape)
            predictions.append(blend(small,s,base,trial["weight"]))
        dest=folder/Path(trial["file"]).stem/"2022320108_final.csv"
        write_submission(dest,data["test_ids"],np.vstack(predictions),data["item_ids"])
        submissions.append(str(dest))
    return dict(status="complete",submissions=submissions)


def key_digest(array):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
