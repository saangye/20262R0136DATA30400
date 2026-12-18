"""Controlled CPU attribute ablation against the saved V11 held-out predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

import numpy as np
from tqdm.auto import tqdm

from pipelines import v11
from pipelines.common import configure, load_data, validation_split, write_json
from pipelines.ensemble_submit import rank_predictions, ranks
from pipelines.v10 import atomic_npz, file_sha, key


def evidence(text):
    eda=v11.eda
    values={name:{round(v,4) for v in vals} for name,vals in eda.numerical(text).items()
            if not name.startswith("dimension_")}
    for a,b,c,unit in eda.DIMENSION.findall(text):
        scale=eda.UNIT[unit.lower()][1]
        dims=tuple(sorted(round(float(x)*scale,3) for x in (a,b,c) if x))
        values.setdefault(f"dimensions_{len(dims)}",set()).add(dims)
    scrubbed=eda.MEASURE.sub(" ",eda.DIMENSION.sub(" ",text))
    codes={re.sub(r"[-/]", "", t) for t in eda.words(scrubbed) if eda.identifier(t)}
    return values,codes


def attributes(reviews,profiles):
    parsed=[evidence(r["text"]) for r in reviews]
    counts=Counter()
    for vals,codes in profiles:
        counts.update((k,v) for k,vs in vals.items() for v in vs)
        counts.update(("code",c) for c in codes)
    output=[]
    for cv,cc in profiles:
        signals=[]
        rare=[]
        for qv,qc in parsed:
            shared=[(k,v) for k,vs in qv.items() for v in vs & cv.get(k,set())]
            conflict=sum(len(vs)==len(cv[k])==1 and not(vs & cv[k])
                         for k,vs in qv.items() if k in cv and k!="length")
            codes=qc & cc
            signals.append((len(shared),conflict,len(qv.keys()-cv.keys()),len(codes),
                            int(bool(qc) and not cc)))
            rare.append(max((np.log((1+len(profiles))/(1+counts[p]))
                             for p in shared+[("code",c) for c in codes]),default=0.))
        s=np.asarray(signals)
        output.append(np.r_[s.max(0),s.sum(0),(s>0).sum(0),max(rare),sum(rare)])
    return np.asarray(output,dtype=np.float32)


def run(root):
    start=time.monotonic()
    configure({"FIELDS":v11.eda.FIELDS,"SEED":42,"TOP_K":10})
    report=json.loads((root/"report.json").read_text())
    trial=report["selected"][0]
    depth,kind,family,weight=(trial[k] for k in ("depth","kind","family","weight"))
    data=load_data(Path("."),include_product_fields=True)
    _,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    ids,scores,cfg=v11.sources(Path("."),Path("artifacts"),data,val,split,False)
    assert v11.key_digest(ids)==report["identity"]["candidates"]
    assert all(v11.key_digest(a)==report["identity"]["validation_scores"][m] for m,a in scores.items())
    assert all(file_sha(Path(name))==digest for name,digest in report["identity"]["data"].items())
    gold=data["labels"][val]
    reference=rank_predictions(ids,scores,cfg)
    names=json.loads((root/"validation/features.json").read_text())
    x,base,_=v11.design(root/"validation",names,ids,scores,cfg,depth,family)
    ids=ids[:,:depth]
    y=(ids==gold[:,None]).astype("i1")
    select,hold=np.array_split(np.random.default_rng(42).permutation(len(ids)),2)
    assert not set(gold[select]) & set(gold[hold])
    out=Path("artifacts/V12")/key([file_sha(Path(__file__)),file_sha(root/"report.json")])[:16]
    out.mkdir(parents=True,exist_ok=True)
    cache=out/"attributes.npz"
    if not cache.exists():
        profiles=[evidence(" ".join(p[:2])) for p in data["product_fields"]]
        extra=np.stack([attributes(data["train"][row]["reviews"],[profiles[j] for j in candidates])
                        for row,candidates in tqdm(zip(val,ids),total=len(val),desc="V12 attribute features")])
        atomic_npz(cache,features=extra)
        del profiles
    else:
        with np.load(cache,allow_pickle=False) as stored:
            extra=stored["features"]
    del data
    baseline=None
    rows={}
    for label,width in (("V11",0),("attributes",15),("attributes_and_rarity",17)):
        began=time.monotonic()
        train=x[select] if not width else np.concatenate((x[select],extra[select,:,:width]),axis=2)
        model=v11.fit(train,y[select],kind)
        del train
        held=x[hold] if not width else np.concatenate((x[hold],extra[hold,:,:width]),axis=2)
        score=v11.predict(model,held)
        del held
        prediction=v11.blend(ids[hold],score,base[hold],weight)
        matched=(prediction==gold[hold,None]).any(1)
        if baseline is None:
            with np.load(root/f"held-{depth}-{family}-{kind}-{weight}.npz") as saved:
                assert np.array_equal(saved["rows"],hold) and np.array_equal(saved["candidates"],prediction)
            baseline=prediction
            rank=(ranks(weight/(20+ranks(score))+(1-weight)/(20+base[hold]))*y[hold]).sum(1)
            near=(rank>=11)&(rank<=20)
        rows[label]={**v11.paired(prediction,gold[hold],baseline),
                     "vs_original_ensemble":v11.paired(prediction,gold[hold],reference[hold]),
                     "v11_near_misses_recovered":int((matched&near).sum()),"seconds":time.monotonic()-began}
        print(label,rows[label],flush=True)
    write_json(out/"report.json",{"metrics":rows,"held_out_queries":len(hold),"near_misses":int(near.sum()),
                                 "seconds":time.monotonic()-start})
    print(out/"report.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    assert evidence("500 mL")[0]==evidence("0.5 L")[0]
    assert evidence("2 x 3 cm")[0]["dimensions_2"]=={(20.,30.)}
    run(args.run)
