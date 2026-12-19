"""Rebuild the fixed V24-C1 architecture in a separate run directory."""
import argparse
import hashlib
from pathlib import Path
import random

import numpy as np
from joblib import dump, load
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.common import configure, load_data, validation_split, write_json, write_submission
from pipelines.diagnostics import load_model_artifacts
from pipelines.ensemble_submit import ranks
from pipelines.final_score_cache import load_bundle
from pipelines.v10 import atomic_npz, file_sha
from tools import v14_temporal as v14, v15_metadata as v15, v17_expand as v17, v19_matching as v19
from tools.v20_promotion import proposal
from tools.v21_cpu import score
from tools.v22_recovery import protect
from tools.v24_consensus import materialize, resolve

CFG = dict(depth=200, adaptive=True, dense_mode="rank_post", dense_weight=.375,
           fusion="score", normalization="zscore", rank_constant=20, temperature=1.,
           weights={"V6.3": .35, "V8.0": .65})
DATA_FILES = ("catalog.json", "train_gold.json", "test_queries.json", "category_taxonomy.txt")


def parameters(args):
    return dict(SEED=42, FIELDS=("title","features","description","store"), VALIDATION_FRACTION=.2,
                TOP_K=10, K1=1.5, B=.75, EPSILON=.25, BATCH_SIZE=64,
                CUTOFFS=(1,5,10,20,50,100,200), BERT_MAX_LENGTH=128, BERT_BATCH_SIZE=32,
                SUBMISSION_NAME="2022320108_final.csv", AUTO_BF16=True, AUTO_RECOVERY_STEPS=32,
                V5_BATCH=8, V5_TEMPERATURE=.07, V51_BUDGET_MINUTES=args.budget_minutes,
                V7_DIMENSION=128, V7_BENCHMARK_ONLY=False, V7_MAX_ESTIMATED_HOURS=args.budget_minutes/60,
                V63_PREFIX_FRACTION=.25, V63_BUDGET_MINUTES=args.budget_minutes, V63_FINAL_DEPTH=200,
                V6_TRAIN_BATCH=4, V6_SCORE_BATCH=32, V6_RECOVERY_STEPS=250,
                V8_ELECTRA_DIR=args.electra, V8_MINING_DEPTH=50, V8_NEGATIVE_COUNTS=(4,2,1,1),
                V8_ALLOW_TRAINING=True, V8_BUDGET_MINUTES=args.budget_minutes, V8_FINAL_DEPTH=200)


def completed(report, stage):
    if report.get("status") != "complete":
        raise SystemExit(f"{stage}: {report.get('status')}. Inspect the stage report and rerun with the same output directory.")


def train_neural(args, cfg):
    from pipelines.v51 import run_v51
    from pipelines.v63 import run_v63
    from pipelines.v8 import run_v8

    def run(fn, mode, **kwargs):
        configure(cfg)
        result = fn(args.data, args.output, mode, args.bert, "cuda", **kwargs)
        if mode != "BENCHMARK":
            completed(result, f"{fn.__name__} {mode}")
        return result

    dense = run(run_v51, "EXPERIMENT")
    cfg["V6_RETRIEVER"] = Path(dense["artifacts"]["checkpoint"])
    bert = run(run_v63, "EXPERIMENT", frozen_only=True)
    cfg["V8_V63_REPORT"] = Path(bert["artifacts"]["report"])
    run(run_v63, "FINAL", frozen_only=True)
    electra = run(run_v8, "EXPERIMENT")
    run(run_v8, "FINAL")
    return bert, electra


def aligned_scores(args, data, val, split, bert, electra):
    reports = {name: (Path(r["artifacts"]["report"]).parent, r)
               for name, r in (("V6.3", bert), ("V8.0", electra))}
    hashes = {"catalog": file_sha(args.data/"catalog.json"), "labels": file_sha(args.data/"train_gold.json")}
    val_ids, scores, tests = None, {}, {}
    test_hash = file_sha(args.data/"test_queries.json")[:16]
    cache = Path(bert["artifacts"]["retrieval_cache"])
    full_test = np.load(cache/f"test-{test_hash}-500.npy", allow_pickle=False)
    for name, (folder, _) in reports.items():
        artifact = load_model_artifacts(name, reports, args.output, data["labels"][val],
                                        len(data["item_ids"]), split, hashes)
        if val_ids is not None:
            np.testing.assert_array_equal(val_ids, artifact["ranks"])
        val_ids = artifact["ranks"]
        scores[name] = artifact["scores"]
        _, queries, items, ids, relevance, _ = load_bundle(folder/"final-depth-200"/f"test-{test_hash}")
        np.testing.assert_array_equal(queries, data["test_ids"])
        np.testing.assert_array_equal(items, data["item_ids"])
        np.testing.assert_array_equal(ids, full_test[:, :200])
        tests[name] = relevance
    return cache, val_ids, full_test, scores, tests


def cpu_rank(args, data, train, val, cache, ids, test, cross, test_cross):
    out = args.output/"cpu"
    out.mkdir(exist_ok=True)
    saved = out/"rank-scores.npz"
    if saved.exists():
        with np.load(saved, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], test)
            return z["raw"], z["light"], z["anchor"]
    gold = data["labels"][val]
    vrows = [data["train"][i] for i in val]
    trows = data["test"]
    vf, tf = out/"validation-features", out/"test-features"
    vn = v11.cache_features(vf, data, train, vrows, ids[:, :200])
    tn = v11.cache_features(tf, data, train, trows, test[:, :200])
    if vn != tn:
        raise ValueError("Validation and test feature names differ")
    x, base, _ = v11.design(vf, vn, ids[:, :200], cross, CFG, 200, "D")
    embeddings = np.load(cache/"catalog.npy", mmap_mode="r")
    targets = v14.profile(v14.dates([data["train"][i] for i in train]))
    eligible = np.isfinite(targets[:, 0])
    labels = data["labels"][train][eligible]
    categories = np.asarray(data["categories"])
    dates = v14.dates(vrows)
    prior, quality = v14.estimators(data["documents"], embeddings, labels, targets[eligible],
                                    categories[train][eligible],
                                    np.setdiff1d(np.arange(len(embeddings)), labels),
                                    (gold, categories[val]), v14.profile(dates))
    product, metadata_metrics, _ = v15.learn(data, train, val, embeddings, prior)
    write_json(out/"metadata-report.json", {"temporal": quality, "estimators": metadata_metrics,
                                           "retained_metadata_indices": [1]})
    atomic_npz(out/"metadata.npz", priors=prior, product=product)

    def features(shared, c, b, times, review_metadata):
        extra = v15.extra_features(product, prior, c, times, review_metadata, [1])
        return np.concatenate((shared, v14.temporal_features(prior, c, times, (0,)),
                               extra, v15.relative(extra, b)), axis=2)

    x = features(x, ids[:, :200], base, dates, v15.review_targets(vrows))
    y = (ids[:, :200] == gold[:, None]).astype("i1")
    select, _ = np.array_split(np.random.default_rng(42).permutation(len(ids)), 2)
    from sklearn.model_selection import GroupKFold
    folds = list(GroupKFold(3).split(select, groups=gold[select]))
    v15_oof = np.empty((len(select), 200), dtype="f")
    for tr, ev in folds:
        model = v15.fit(x[select[tr]], y[select[tr]], "top")
        v15_oof[ev] = v15.rank_score(v15.predict(model, x[select[ev]], "top"))
    model = v15.fit(x, y, "top")
    model.booster_.save_model(str(out/"R_top10.txt"))
    del x
    td, tm = v14.dates(trows), v15.review_targets(trows)
    columns = [i for i,n in enumerate(tn) if n[0] <= "D"]
    raw = []
    for i in range(0, len(test), 16):
        sl = slice(i, i+16)
        c = test[sl, :200]
        neural, b, _ = v11.neural(c, {n:s[sl] for n,s in test_cross.items()}, CFG)
        with np.load(tf/f"{i:06}.npz", allow_pickle=False) as z:
            shared = np.concatenate((neural, z["x"][:,:,columns]), axis=2)
        raw.append(v15.predict(model, features(shared,c,b,td[sl],tm[sl]), "top").astype("f"))
    raw = np.vstack(raw)

    x = v17.feature_block(out/"lexical-validation", data, vrows, ids, prior, product, vf)
    y = (ids == gold[:,None]).astype("i1")
    light_oof = np.empty((len(select),500), dtype="f")
    for tr, ev in folds:
        model = v15.fit(x[select[tr]],y[select[tr]],"top")
        light_oof[ev] = v15.predict(model,x[select[ev]],"top")
    model = v15.fit(x[select],y[select],"top")
    model.booster_.save_model(str(out/"light-selection.txt"))
    base, outer, pair, inverse = v17.proposal(ids[select],v15_oof,light_oof,x[select])
    calibrator = v17.calibrate(pair,inverse,base,outer,gold[select],"D")
    dump(calibrator,out/"v17-calibrator.joblib")
    del x
    x = v17.feature_block(out/"lexical-test",data,trows,test,prior,product,tf)
    light, anchor = [], []
    for i in range(0,len(test),128):
        sl = slice(i,i+128)
        values = v15.predict(model,x[sl],"top").astype("f")
        base, outer, pair, inverse = v17.proposal(test[sl],v15.rank_score(raw[sl]),values,x[sl])
        prediction, _ = v17.promote(base,outer,v17.probability(calibrator,pair,inverse,"D"),.01)
        light.append(values)
        anchor.append(prediction)
    light, anchor = np.vstack(light), np.vstack(anchor)
    atomic_npz(saved,ids=test,raw=raw,light=light,anchor=anchor)
    return raw, light, anchor


def fit_matcher(args,data,train,cache,pool):
    saved = args.output/"cpu"/"metadata-matcher.joblib"
    if saved.exists():
        return load(saved)
    rng = np.random.default_rng(42)
    eligible = [p for p,r in pool.items() if len(r)>=5 and np.isfinite(v19.measurements(r)[:,0]).all()]
    if len(eligible)<9000:
        raise ValueError("V19 requires 9,000 eligible products")
    order = rng.permutation(eligible)[:9000]
    blocks = np.array_split(order,6)
    met, records = {}, {}
    for p in order:
        records[p] = [pool[p][j] for j in rng.permutation(len(pool[p]))[:5]]
        met[p] = v19.measurements(records[p])
    categories = {int(data["labels"][i]):data["categories"][i] for i in train}
    dense = np.load(cache/"train-500.npy",mmap_mode="r")
    neighbors = {int(data["labels"][i]):dense[j,:200] for j,i in enumerate(train)}
    pairs = [v19.pairs(block,met,categories,neighbors,rng) for block in blocks[:3]]
    model = v19.fit("logit",np.concatenate([x[0] for x in pairs]),np.concatenate([x[1] for x in pairs]))
    group = blocks[3]
    ids = v19.lexical_baseline(data["documents"],[[r["text"] for r in records[p][2:]] for p in group])
    refs = np.full((len(data["item_ids"]),5,5),np.nan,dtype="f")
    for p in group[len(group)//2:]:
        refs[p,:2] = met[p][:2]
    probs,_ = v19.candidate_scores(ids,np.stack([met[p][2:] for p in group]),refs,model,None)
    known = np.isfinite(probs)
    from sklearn.linear_model import LogisticRegression
    calibrator = LogisticRegression(C=2).fit(probs[known,None],(ids==group[:,None])[known])
    dump((model,calibrator),saved)
    return model,calibrator


def final_rank(out,data,train,cache,ids,cross,raw,light,anchor,args):
    pool = v19.index_profiles(data,train)
    model, calibration = fit_matcher(args,data,train,cache,pool)
    blocked = {v19.clean(r["text"]) for q in data["test"] for r in q["reviews"]}
    refs = np.full((len(data["item_ids"]),5,5),np.nan,dtype="f")
    for p,rows in pool.items():
        allowed = [r for r in rows if v19.clean(r["text"]) not in blocked]
        if len(allowed)>=5:
            refs[p] = v19.measurements(allowed[:5])
    queries = np.stack([v19.measurements(q["reviews"]) for q in data["test"]])
    predictions = []
    for i in range(0,len(ids),256):
        sl = slice(i,i+256)
        c,s,anc = ids[sl],raw[sl],anchor[sl]
        p = score(c,queries[sl],refs,model,None,True)
        known = np.isfinite(p)
        p[known] = v19.posterior(p[known],calibration)
        backbone = v19.base_scores(c,anc,s)
        outer = (anc[:,9,None]==c[:,200:]).any(1)
        backbone[:,200:] = -100
        for j in np.flatnonzero(outer):
            backbone[j,c[j]==anc[j,9]] = -np.log(10)
        old19 = protect(c,v19.corrected(c,p,backbone,"C",.3)[0],anc)
        order = np.column_stack((np.argsort(-s,axis=1,kind="stable"),
                                200+np.argsort(-light[sl,200:],axis=1,kind="stable")))
        ordered = np.take_along_axis(c,order,axis=1)
        prob = np.take_along_axis(p,order,axis=1)
        old20,old20d = (proposal(prob,ordered,anc,mode,.025)[0] for mode in ("C","D"))
        a,b = cross["V6.3"][sl],cross["V8.0"][sl]
        blank = np.zeros_like(p)
        ready = materialize(c,s,p,a,b,blank,anc,old19,old20,old20d,anc,blank,known)
        result,_ = resolve(c,s,p,a,b,blank,known,ready,None,None,.32,("C1-relative-metadata",))["C1-relative-metadata"]
        predictions.append(result)
    write_submission(out,data["test_ids"],np.vstack(predictions),data["item_ids"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=Path("."))
    cli.add_argument("--output",type=Path,default=Path("artifacts/scratch-final"))
    cli.add_argument("--bert",type=Path,default=Path("artifacts/models/bert-base-uncased-26c976d"))
    cli.add_argument("--electra",type=Path,default=Path("artifacts/models/electra-base-discriminator-1ae76a9"))
    cli.add_argument("--budget-minutes",type=int,default=720)
    cli.add_argument("--check",action="store_true",help="Check inputs and CUDA only; do not train")
    args = cli.parse_args()
    for name in ("data","output","bert","electra"):
        setattr(args,name,getattr(args,name).expanduser().resolve())
    if args.budget_minutes<=0:
        cli.error("--budget-minutes must be positive")
    for path in [*(args.data/n for n in DATA_FILES),args.bert/"config.json",args.bert/"model.safetensors",
                 args.electra/"config.json",args.electra/"pytorch_model.bin"]:
        if not path.is_file():
            cli.error(f"Missing {path}")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        cli.error("CUDA with BF16 is required for the neural training stages")
    if args.check:
        print("Course inputs, base weight files and CUDA BF16 are available.")
        return
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    cfg = parameters(args)
    args.output.mkdir(parents=True,exist_ok=True)
    manifest = args.output/"scratch-inputs.json"
    identity = {"data": {n:file_sha(args.data/n) for n in DATA_FILES},
                "base": {str(d): {p.name:file_sha(p) for p in sorted(d.iterdir()) if p.is_file()}
                         for d in (args.bert,args.electra)},
                "torch":str(torch.__version__), "ensemble":CFG}
    import json
    if manifest.exists() and json.loads(manifest.read_text())!=identity:
        cli.error("Inputs differ. Choose a new --output directory.")
    if not manifest.exists() and any(args.output.iterdir()):
        cli.error("Choose an empty --output directory for a new scratch run.")
    write_json(manifest,identity)
    bert,electra = train_neural(args,cfg)
    configure(cfg)
    data = load_data(args.data,include_product_fields=True)
    train,val,split = validation_split(data["labels"],data["item_ids"],data["train_ids"])
    cache,ids,test,cross,test_cross = aligned_scores(args,data,val,split,bert,electra)
    raw,light,anchor = cpu_rank(args,data,train,val,cache,ids,test,cross,test_cross)
    out = args.output/cfg["SUBMISSION_NAME"]
    if not out.exists():
        final_rank(out,data,train,cache,test,test_cross,raw,light,anchor,args)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{out}  SHA-256 {digest}",flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
