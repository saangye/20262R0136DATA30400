"""Pairwise complementarity audit on aligned archived validation rankings."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from pipelines.common import validation_split, write_json
from pipelines.v10 import CACHE
from tools.v20_promotion import proposal
from tools.v21_neural import dataset
from tools.v23_adaptive import ART, V15, V17, V19


def run(out):
    data=dataset()
    _,val,_=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)[1]
    gold=data["labels"][val][hold]
    ids=np.load(ART/CACHE/"validation-500.npy",mmap_mode="r")[hold]
    with np.load(V17/"held-D.npz") as z: baseline=z["candidates"]
    with np.load(V19/"held-C.npz") as z: old=z["candidates"]
    with np.load(V19/"held-D.npz") as z: prob=z["match_probabilities"]
    with np.load(V15/"validation-R_top10.npz") as z: raw=z["held_out"]
    with np.load(V17/"light-validation.npz") as z: light=z["held_out"]
    order=np.column_stack((np.argsort(-raw,axis=1,kind="stable"),200+np.argsort(-light[:,200:],axis=1,kind="stable")))
    c,p=np.take_along_axis(ids,order,axis=1),np.take_along_axis(prob,order,axis=1)
    models={"V17-D":baseline,"V19-C":old,"V20-C":proposal(p,c,baseline,"C",.025)[0],
            "V20-D":proposal(p,c,baseline,"D",.025)[0]}
    output={}
    for (a,x),(b,y) in combinations(models.items(),2):
        overlap=(x[:,:,None]==y[:,None,:]).any(2).sum(1)
        xhit=(x==gold[:,None]).any(1);yhit=(y==gold[:,None]).any(1)
        output[f"{a} vs {b}"]={"mean_overlap":float(overlap.mean()),"different_sets":int((overlap<10).sum()),
                               "only_first_correct":int((xhit&~yhit).sum()),"only_second_correct":int((yhit&~xhit).sum()),
                               "oracle_union_recall":float((xhit|yhit).mean())}
    write_json(out/"pairwise.json",output)


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))
