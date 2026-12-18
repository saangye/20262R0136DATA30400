"""Remove helpful-vote matching while holding V15-P's temporal features fixed."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from sklearn.model_selection import GroupKFold

from pipelines import v11
from pipelines.common import configure, load_data, validation_split, write_json
from tools.v15_metadata import ART, PREV, ROOT, dates, extra_features, fit, interval, predict, rank_score, review_targets, temporal_features, top


def run(out):
    start=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42,TOP_K=10))
    data=load_data(Path("."))
    _,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    ids,scores,cfg=v11.sources(Path("."),ART,data,val,split,False)
    gold=data["labels"][val]
    rows=[data["train"][i] for i in val]
    times=dates(rows)
    names=json.loads((ROOT/"validation/features.json").read_text())
    x,_,_=v11.design(ROOT/"validation",names,ids,scores,cfg,200,"D")
    with np.load(PREV/"profiles.npz",allow_pickle=False) as stored:
        pri=stored["priors"]
    with np.load(out/"metadata.npz",allow_pickle=False) as stored:
        product=stored["product"]
    x=np.concatenate((x,temporal_features(pri,ids,times,(0,)),
                      extra_features(product,pri,ids,times,review_targets(rows),[])),axis=2)
    y=(ids==gold[:,None]).astype("i1")
    select,hold=np.array_split(np.random.default_rng(42).permutation(len(ids)),2)
    preds=np.empty((len(select),10),dtype=ids.dtype)
    for tr,ev in GroupKFold(3).split(select,groups=gold[select]):
        model=fit(x[select[tr]],y[select[tr]],"base")
        preds[ev]=top(ids[select[ev]],rank_score(predict(model,x[select[ev]],"base")))
    model=fit(x[select],y[select],"base")
    held=top(ids[hold],rank_score(predict(model,x[hold],"base")))
    with np.load(out/"validation-P.npz",allow_pickle=False) as stored:
        pselect=top(ids[select],stored["selection"])
        pheld=top(ids[hold],stored["held_out"])
    write_json(out/"helpful-ablation.json",{"without_helpful_selection":v11.measures(preds,gold[select]),
                "with_helpful_selection":v11.measures(pselect,gold[select]),
                "without_helpful_held_out":v11.paired(held,gold[hold],pheld),
                "with_helpful_held_out":v11.measures(pheld,gold[hold]),
                "paired_ci_without_minus_with":interval(pheld,held,gold[hold]),
                "seconds":time.monotonic()-start})
    print(out/"helpful-ablation.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    run(parser.parse_args().run)
