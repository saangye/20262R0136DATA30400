"""CPU product memory with a product-disjoint, review-disjoint proxy."""
import csv
import json
from pathlib import Path
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

from pipelines.bm25 import build_bm25
from pipelines.common import configure, load_data, top_k, validation_split, write_json, write_submission
from pipelines.v10 import CACHE, file_sha, key
from pipelines.ensemble_submit import measures

BASELINE = Path("artifacts/V11/ecddfb9944f759be/test-e74427355307c3d8/200-D-lambdarank-1.0/2022320108_final.csv")


def clean(text):
    return " ".join(text.casefold().split())


def split_profiles(data, train):
    profiles={}
    frequency={}
    for row in train:
        item=int(data["labels"][row])
        group=profiles.setdefault(item,{})
        for review in data["train"][row]["reviews"]:
            text=clean(review["text"])
            if text:
                frequency[text]=frequency.get(text,0)+1
                group[text]=review["text"]
    return {item:[text for normalized,text in reviews.items() if frequency[normalized]==1]
            for item,reviews in profiles.items()}


class Memory:
    def __init__(self,profiles):
        items,texts=zip(*[(item,text) for item,group in profiles.items() for text in group])
        self.items=np.array(items,dtype=np.int32)
        self.texts=[clean(t) for t in texts]
        self.tfidf=[]
        for analyzer,ngram in (("word",(1,2)),("char_wb",(3,4))):
            vec=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=2,max_features=35000,dtype=np.float32)
            self.tfidf.append((vec,vec.fit_transform(texts).T.tocsr()))
        vec,_,matrix=build_bm25(texts)
        self.bm25=(vec,matrix.astype(np.float32))

    def retrieve(self,queries):
        candidates=[]
        for start in tqdm(range(0,len(queries),16),desc="Sparse memory retrieval"):
            batch=queries[start:start+16]
            texts=[text for row in batch for text in row]
            matrices=[vec.transform(texts)@index for vec,index in self.tfidf]
            vec,index=self.bm25
            bm=(vec.transform(texts)@index).tocsr()
            bm.data=np.maximum(bm.data,0)
            bm.data=bm.data/(bm.data+20)
            combined=(.5*matrices[0]+.3*matrices[1]+.2*bm).tocsr()
            offset=0
            for row in batch:
                by_product={}
                query_texts={clean(t) for t in row}
                for review,text in enumerate(row):
                    lo,hi=combined.indptr[offset:offset+2]
                    vals=combined.data[lo:hi]
                    refs=combined.indices[lo:hi]
                    # Find the strongest reference review per product. Exact matches are ineligible.
                    if len(vals)>80:
                        pick=np.argpartition(vals,-80)[-80:]
                        vals,refs=vals[pick],refs[pick]
                    for val,ref in zip(vals,refs):
                        if val<=0 or self.texts[ref] in query_texts:
                            continue
                        p=int(self.items[ref])
                        v=by_product.setdefault(p,np.zeros(len(row),dtype=np.float32))
                        v[review]=max(v[review],val)
                    offset+=1
                result=[]
                for p,v in by_product.items():
                    high=sorted(v,reverse=True)
                    support=int((v>=.22).sum())
                    confidence=float(.60*high[0]+.25*high[1]+.15*v.mean())
                    result.append((p,confidence,float(high[1]),support))
                candidates.append(sorted(result,key=lambda a:(-a[1],a[0]))[:50])
        return candidates


def lexical_baseline(documents,queries):
    vec,_,index=build_bm25(documents)
    ids=[]
    for i in tqdm(range(0,len(queries),32),desc="Review-disjoint catalog baseline"):
        scores=(vec.transform([" ".join(q) for q in queries[i:i+32]])@index).toarray()
        ids.extend(top_k(s,200) for s in scores)
    return np.asarray(ids)


def apply_memory(baseline,memory,policy):
    threshold,margin,weight=policy
    prediction=baseline[:,:10].copy()
    touched=np.zeros(len(baseline),bool)
    for i,rows in enumerate(memory):
        if not rows:
            continue
        p,s,second,support=rows[0]
        lead=s-(rows[1][1] if len(rows)>1 else 0.)
        if s<threshold or lead<margin or support<2 or second<.22:
            continue
        before=prediction[i]
        # Combine the top memory signal with a bounded rank prior. Existing cross scores are untouched.
        strength=weight*s
        destination=min(9,int(.28/max(strength,1e-9)))
        rest=[int(x) for x in before if x!=p]
        after=np.array(rest[:destination]+[p]+rest[destination:])[:10]
        touched[i]=not np.array_equal(before,after)
        prediction[i]=after
    return prediction,touched


def metrics(pred,gold,base,touched):
    a=(pred==gold[:,None]).any(1)
    b=(base[:,:10]==gold[:,None]).any(1)
    return {**measures(pred,gold),"recovered":int((a&~b).sum()),"lost":int((b&~a).sum()),
            "changed":int(touched.sum()),"delta":float(a.mean()-b.mean())}


def run():
    start=time.monotonic()
    configure(dict(FIELDS=("title","features","description","store"),SEED=42,TOP_K=10,K1=1.5,B=.75,EPSILON=.25))
    data=load_data(Path("."))
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    profiles=split_profiles(data,train)
    assert not set(profiles)&set(data["labels"][val])
    rng=np.random.default_rng(42)
    eligible=[p for p in sorted(profiles) if len(profiles[p])>=5]
    chosen=rng.permutation(eligible)[:3000]
    selection,hold=np.array_split(np.arange(len(chosen)),2)
    withheld=np.zeros(len(chosen),bool)
    for part in (selection,hold):
        withheld[rng.permutation(part)[:len(part)//2]]=True
    selected_products=set(chosen)
    gallery={p:reviews for p,reviews in profiles.items() if p not in selected_products}
    queries=[]
    for i,p in enumerate(chosen):
        reviews=[profiles[p][j] for j in rng.permutation(len(profiles[p]))]
        queries.append(reviews[3:5])
        if not withheld[i]:
            gallery[int(p)]=reviews[:3]
    assert not ({clean(t) for row in queries for t in row}&{clean(t) for row in gallery.values() for t in row})
    identity={"split":split,"seed":42,"source":file_sha(Path(__file__)),"baseline":file_sha(BASELINE),
              "datasets":{n:file_sha(Path(n)) for n in ("catalog.json","train_gold.json","test_queries.json","category_taxonomy.txt")}}
    root=Path("artifacts/V13")/key(identity)[:16]
    root.mkdir(parents=True,exist_ok=True)
    base=lexical_baseline(data["documents"],queries)
    model=Memory(gallery)
    matches=model.retrieve(queries)
    del model
    policies=[(s,m,w) for s in (.32,.42,.52) for m in (.015,.04,.08) for w in (.5,1.)]
    tests=[]
    for policy in policies:
        pred,changed=apply_memory(base,matches,policy)
        s=metrics(pred[selection],chosen[selection],base[selection],changed[selection])
        absent=selection[withheld[selection]]
        safety=metrics(pred[absent],chosen[absent],base[absent],changed[absent])
        tests.append((policy,s,safety))
    safe=[v for v in tests if v[2]["lost"]==0 and v[1]["delta"]>0]
    policy=max(safe,key=lambda v:(v[1]["Recall@10"],v[1]["MRR@10"]))[0] if safe else None
    pred,changed=apply_memory(base,matches,policy or (2.,1.,1.))
    results={"identity":identity,"policy":policy,"selection_trials":tests,
             "training_products_with_profiles":len(profiles),"proxy_queries":len(chosen),
             "proxy_stress_mix":"Half withheld by design. This is not a test prevalence estimate.",
             "splits":{}}
    row_index_by_item={int(data["labels"][i]):j for j,i in enumerate(train)}
    dense=np.load(Path("artifacts")/CACHE/"train-500.npy",mmap_mode="r",allow_pickle=False)
    assert dense.shape==(len(train),500)
    for split_name,part in (("selection",selection),("held_out",hold)):
        for group,ix in (("all",part),("profile_present",part[~withheld[part]]),("profile_withheld",part[withheld[part]])):
            gold=chosen[ix]
            neural=dense[[row_index_by_item[int(p)] for p in gold],:200]
            semantic=(neural==gold[:,None]).any(1)
            retrieved=np.array([any(p==chosen[j] for p,*_ in matches[j]) for j in ix])
            lexical=(base[ix]==gold[:,None]).any(1)
            results["splits"][split_name+"_"+group]={
                "queries":len(ix),"profile_coverage":float((~withheld[ix]).mean()),
                "baseline":measures(base[ix,:10],gold),
                "memory":metrics(pred[ix],gold,base[ix],changed[ix]),
                "memory_top50_gold":int(retrieved.sum()),"lexical_top200_misses":int((~lexical).sum()),
                "memory_gold_outside_lexical_top200":int((retrieved&~lexical).sum()),
                "retrospective_five_review_dense_misses":int((~semantic).sum()),
                "memory_gold_outside_retrospective_dense_top200":int((retrieved&~semantic).sum())}
    results["dense_note"]="Five-review training-cache membership only. Neural rankings saw proxy reference reviews and were excluded from selection and held-out ranking comparisons."
    h=results["splits"]["held_out_all"]["memory"]
    missing=results["splits"]["held_out_profile_withheld"]["memory"]
    adopt=(policy is not None and h["recovered"]-h["lost"]>=max(10,.01*len(hold))
           and missing["lost"]==0 and h["recovered"]>=3*max(1,h["lost"]))
    results["decision"]="generate_experimental_submission" if adopt else "retain_v11"
    results["seconds_before_final"]=time.monotonic()-start
    write_json(root/"report.json",results)
    print("Proxy report",root/"report.json",results["decision"],flush=True)
    if adopt:
        with BASELINE.open(newline="") as stream:
            saved=list(csv.DictReader(stream))
        if [r["query_id"] for r in saved]!=data["test_ids"]:
            raise ValueError("Baseline test IDs differ")
        lookup={name:i for i,name in enumerate(data["item_ids"])}
        test_base=np.array([[lookup[r[f"item_id_{j}"]] for j in range(1,11)] for r in saved])
        memory=Memory(profiles)
        test_queries=[[r["text"] for r in row["reviews"]] for row in data["test"]]
        ranked,interventions=apply_memory(test_base,memory.retrieve(test_queries),policy)
        dest=root/"experimental"/"2022320108_final.csv"
        if not dest.exists():
            write_submission(dest,data["test_ids"],ranked,data["item_ids"])
        results.update(submission=str(dest),test_changed=int(interventions.sum()))
    results["runtime_seconds"]=time.monotonic()-start
    write_json(root/"report.json",results)


if __name__=="__main__":
    run()
