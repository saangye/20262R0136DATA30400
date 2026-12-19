"""Reconstruct the earlier V17-C policy with archived lightweight scores."""
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from pipelines.common import validation_split, write_json, write_submission
from pipelines.ensemble_submit import ranks
from pipelines.v10 import CACHE
from tools.v14_temporal import dates, profile
from tools.v17_expand import calibrate, probability, promote, proposal
from tools.v21_neural import dataset
from tools.v22_recovery import ART,V15,V17


def run(out):
    start=time.monotonic()
    data=dataset()
    _,val,_=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    select,_=np.array_split(np.random.default_rng(42).permutation(len(val)),2)
    ids=np.load(ART/CACHE/"validation-500.npy",mmap_mode="r")[select]
    x=np.load(V17/"validation-features.npy",mmap_mode="r")[select]
    with np.load(V17/"light-validation.npz") as z: light=z["selection"]
    with np.load(V15/"validation-R_top10.npz") as z: old=z["selection"]
    b,o,p,q=proposal(ids,old,light,x)
    model=calibrate(p,q,b,o,data["labels"][val][select],"C")
    del x
    with np.load(V17/"final-scores.npz") as z:
        test,scores=z["candidates"],z["lightweight"]
        assert z["query_ids"].tolist()==data["test_ids"] and z["catalog_item_ids"].tolist()==data["item_ids"]
    raw=np.load(V15/"final-R_top10.npy",mmap_mode="r")
    ranking=[]
    with np.load(ART/"V14/426211e69dd67a67/profiles.npz") as z: dates_expected=z["priors"][:,0,0]
    med=profile(dates(data["test"]))[:,0]
    prior=json.loads((V17/"report.json").read_text())["metrics"]["C"]
    for i in range(0,len(test),64):
        sl=slice(i,i+64); c=test[sl]
        candidate=np.zeros((*c.shape,21),dtype="f")
        with np.load(V17/"lexical-test"/f"{i:06}.npz") as block:
            candidate[:,:,2]=block["values"][:,:,0]
            candidate[:,:,14]=block["values"][:,:,3]
        candidate[:,:,20]=abs(med[sl,None]-dates_expected[c])
        b,o,p,q=proposal(c,1/(20+ranks(raw[sl])),scores[sl],candidate)
        pred,_=promote(b,o,probability(model,p,q,"C"),prior["threshold"])
        ranking.append(pred)
    dest=out/"V17-C"/"2022320108_final.csv"
    if not dest.exists(): write_submission(dest,data["test_ids"],np.vstack(ranking),data["item_ids"])
    r=json.loads((out/"report.json").read_text())
    r["submissions"]["V17-C"]={"path":str(dest.resolve()),"validation":prior,
                              "previous_reason":"V17-D won selection","seconds":time.monotonic()-start}
    write_json(out/"report.json",r)
    print(dest)


if __name__=="__main__":
    import sys
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))
