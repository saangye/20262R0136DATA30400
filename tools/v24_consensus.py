"""CPU-only candidate disagreement resolution, anchored to the exact V23-A3."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from joblib import load
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.common import validation_split, write_json
from pipelines.ensemble_submit import ranks
from pipelines.v10 import CACHE, key, file_sha
from tools.v13_memory import clean
from tools.v16_metadata_memory import index_profiles, measurements
from tools.v19_matching import V15, V17, base_scores, corrected, posterior
from tools.v20_promotion import proposal
from tools.v21_cpu import corrections, read_bundle, references, gallery, rank_score, score, identifiers
from tools.v22_recovery import ART, V19, V21, dataset, baseline_csv, protect
from tools.v23_adaptive import V22, variants, index_population, temporal, persist_csv, read_raw_review_dates

RULES = {
    "A1-relative": "Relative neural, metadata log-odds, rank and score margins",
    "A2-neural-agreement": "Agreement across BERT, ELECTRA and dense retrieval",
    "A3-incumbent": "Relative evidence with incumbent strength protection",
    "B1-tiebreak": "Consensus only for near ties in relative evidence",
    "B2-consensus-protection": "Protect incumbents backed by two historical rankings",
    "B3-correlation-aware": "Discount shared evidence across correlated historical rankings",
    "C1-relative-metadata": "Relative metadata log-odds between reference-backed candidates",
    "C2-temporal": "Additional temporal evidence residualized against metadata confidence",
    "C3-reference-aware": "Require reference-backed positive evidence for a one-sided comparison",
    "D1-single-replacement": "At most one high-margin boundary replacement",
    "D2-multiple-replacement": "Up to two individually qualifying boundary replacements",
    "D3-adaptive-boundary": "Adaptive shortlist boundary with agreement and margin protection",
}
ORIGINAL = ART / "V23/0d61a955b3feedaf/2022320108_final_V23-A3-disagreement.csv"
SETTINGS = {"tie_margin": .09, "strict_margin": .24, "adaptive_margin": .18,
            "metadata_minimum": .06, "temporal_weight": .35, "seed": 42}


def materialize(ids, raw, p, a, b, td, anchor, old19, old20, old20d, signed, delta, reference):
    original = variants(ids, raw, p, a, b, td, anchor, old19, old20, old20d, signed, delta)["A3-disagreement"]
    if np.any(np.isfinite(p) & ~reference):
        raise ValueError("Finite metadata evidence without a reference profile")
    pos = index_population(ids, (original, old19, old20, old20d))
    rows = np.arange(len(ids))[:, None]
    support = np.zeros((3, *ids.shape), dtype=bool)
    for j in range(3):
        support[j, rows, pos[j+1]] = True
    channel_rank = np.stack((ranks(raw), ranks(a), ranks(b), np.broadcast_to(np.arange(1,201),raw.shape)))
    return original, pos[0], support, channel_rank


def resolve(ids, raw, p, a, b, td, reference, prepared, weights, time_prior, selected_margin, only=None):
    base, positions, support, channel_rank = prepared
    outputs = {}
    for name in (RULES if only is None else only):
        tick = time.monotonic()
        answer = base.copy()
        for i, incumbent in enumerate(positions):
            votes = support[:, i].sum(axis=0)
            # Historical disagreements and nearby V15 candidates only.
            eligible = (votes > 0)
            eligible[:200] |= channel_rank[0,i] <= 18
            eligible[incumbent] = False
            ch = np.flatnonzero(eligible)
            slots = np.arange(6 if name == "D3-adaptive-boundary" else 8, 10)
            inc = incumbent[slots]
            if not len(ch):
                continue
            x, y = ch[:,None], inc[None,:]
            comparable = (x < 200) & (y < 200)
            xx, yy = np.minimum(x,199), np.minimum(y,199)
            rr = channel_rank[:,i]
            rank_delta = np.log1p(rr[:,yy]) - np.log1p(rr[:,xx])
            raw_delta = (raw[i,xx] - raw[i,yy]) / max(raw[i].std(), .01)
            neural = np.where(comparable, .55*np.tanh(raw_delta) + .45*np.tanh(rank_delta[0]), 0.)
            agreement = np.where(comparable, np.mean(np.sign(rank_delta[1:]), axis=0), 0.)
            known = reference[i] & np.isfinite(p[i])
            both = known[x] & known[y]
            prob = np.clip(np.nan_to_num(p[i], nan=.01), .001, .999)
            odds = np.log(prob / (1-prob))
            meta = np.where(both, np.tanh((odds[x]-odds[y])/3), 0.)
            positive = np.where(known[x] & ~known[y] & (prob[x]>=SETTINGS["metadata_minimum"]),
                                np.tanh(np.maximum(0, odds[x] - np.log(.04/.96))/3), 0.)
            negative = np.where(known[y] & ~known[x] & (prob[y]>=SETTINGS["metadata_minimum"]),
                                np.tanh(np.maximum(0, odds[y] - np.log(.04/.96))/3), 0.)
            vote = (votes[x].astype(float)-votes[y])/3
            relative = .55*neural + .35*meta + .15*vote
            margin = selected_margin
            protected = (votes[y] >= 2) & (y < 200) & (rr[0,yy]<=10)
            valid = np.ones(relative.shape, bool)
            if name == "A2-neural-agreement":
                relative += .30*agreement
                valid &= comparable & (agreement > 0)
            elif name == "A3-incumbent":
                relative -= .20*protected + .12*(votes[y]>=2)
            elif name == "B1-tiebreak":
                valid &= (abs(relative) <= SETTINGS["tie_margin"]) & (vote>0)
                relative += .55*vote
            elif name == "B2-consensus-protection":
                valid &= votes[y] < 2
            elif name == "B3-correlation-aware":
                weighted = weights @ support[:,i]
                relative += .45*(weighted[x]-weighted[y])
            elif name == "C1-relative-metadata":
                relative += .45*meta
                valid &= both & (meta>0)
            elif name == "C2-temporal":
                bins = np.searchsorted([.02,.05,.10,.25], prob, side="right")
                residual = td[i] - time_prior[bins]
                extra = residual[x]-residual[y]
                relative += SETTINGS["temporal_weight"]*extra
                valid &= both & (td[i,x]>0) & (td[i,y]>0) & (extra>0)
            elif name == "C3-reference-aware":
                relative += .60*(positive-negative)
                valid &= (both & (meta>0)) | (positive>0)
            elif name.startswith(("D1","D2")):
                relative += .33*(positive-negative)
                margin = SETTINGS["strict_margin"]
                valid &= ~protected
            elif name == "D3-adaptive-boundary":
                relative += .25*agreement + .30*(positive-negative)
                valid &= ~protected & (~comparable | (abs(raw_delta)<1.25) | (meta>.55))
                margin = SETTINGS["adaptive_margin"]
            utility = np.where(valid, relative, -np.inf)
            for _ in range(2 if name.startswith("D2") else 1):
                u, v = np.unravel_index(utility.argmax(), utility.shape)
                if utility[u,v] < margin:
                    break
                answer[i,slots[v]] = ids[i,ch[u]]
                utility[u,:] = -np.inf
                utility[:,v] = -np.inf
        outputs[name] = (answer, time.monotonic()-tick)
    return outputs


def evaluate(pred, base, gold, ids, reference):
    fresh = ~np.any(pred[:,:,None]==base[:,None,:],axis=2)
    removed = ~np.any(base[:,:,None]==pred[:,None,:],axis=2)
    changed = fresh.any(1)
    m = v11.paired(pred,gold,base)
    m.update(changed_sets=int(changed.sum()), replacements=int(fresh.sum()),
             replacement_precision=m["recovered"]/max(1,int(fresh.sum())),
             removed_gold=int(((base==gold[:,None]) & removed).sum()),
             disagreement_accuracy=float(((pred==gold[:,None]).any(1)&changed).sum()/max(1,int(changed.sum()))),
             oracle_union=float(((pred==gold[:,None]).any(1)|(base==gold[:,None]).any(1)).mean()))
    has_gold_ref = ((ids==gold[:,None]) & reference).any(1)
    success = (pred==gold[:,None]).any(1)
    base_success = (base==gold[:,None]).any(1)
    m["gold_reference_groups"] = {
        label: {"queries":int(mask.sum()),"baseline_hits":int((base_success&mask).sum()),
                "new_hits":int((success&mask).sum())}
        for label,mask in (("available",has_gold_ref),("unavailable_or_outside_pool",~has_gold_ref))
    }
    return m


def main():
    started=time.monotonic()
    data=dataset()
    train,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    test_candidates,cross,_=v11.sources(Path("."),ART,data,val,split,True)
    qids,items=data["test_ids"],data["item_ids"]
    lookup={s:i for i,s in enumerate(items)}
    def archived(f):return baseline_csv(f,qids,lookup)
    exact={m:archived(V22/m/"2022320108_final.csv") for m in ("V19-C","V20-C","V20-D")}
    anchor=archived(V17/"2022320108_final.csv")
    signed=archived(ART/"V21/V21-C/2022320108_final.csv")
    with np.load(V17/"final-scores.npz") as z:
        ids=z["candidates"]
        assert z["query_ids"].tolist()==qids and z["catalog_item_ids"].tolist()==items
    with np.load(V15/"final-alignment.npz") as z:
        assert np.array_equal(ids[:,:200],z["candidates"])
    assert np.array_equal(test_candidates,ids[:,:200])
    raw=np.load(V15/"final-R_top10.npy",mmap_mode="r")
    match=np.load(V22/"test-matching.npy",mmap_mode="r")
    _,_,cal,_=load(V19/"correction-D.joblib")
    params=json.loads((V21/"report.json").read_text())
    cfg=params["match_selection"][params["selected_match"]]
    pool=index_profiles(data,train)
    blocked={clean(r["text"]) for q in data["test"] for r in q["reviews"]}
    dt=np.full((len(items),5),np.nan,dtype="f")
    for p,rows in pool.items():
        valid=[r for r in rows if clean(r["text"]) not in blocked]
        if len(valid)>=5: dt[p]=measurements(valid[:5])[:,0]
    observed=read_raw_review_dates([q["reviews"] for q in data["test"]])
    # Actual unseen validation with archived ranking scores and the same gates.
    hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)[1]
    vid=np.load(ART/CACHE/"validation-500.npy",mmap_mode="r")[hold]
    gold=data["labels"][val][hold]
    with np.load(V17/"held-D.npz") as z: va=z["candidates"]
    with np.load(V15/"validation-R_top10.npz") as z: vr=z["held_out"]
    with np.load(V17/"light-validation.npz") as z: light=z["held_out"]
    with np.load(V19/"held-C.npz") as z: v19=z["candidates"]
    with np.load(V19/"held-D.npz") as z: vp=z["match_probabilities"]
    validate_candidates,vcross,_=v11.sources(Path("."),ART,data,val,split,False)
    assert np.array_equal(validate_candidates[hold],vid[:,:200])
    order=np.column_stack((np.argsort(-vr,axis=1,kind="stable"),200+np.argsort(-light[:,200:],axis=1,kind="stable")))
    sorted_ids=np.take_along_axis(vid,order,axis=1); sorted_prob=np.take_along_axis(vp,order,axis=1)
    v20c=proposal(sorted_prob,sorted_ids,va,"C",.025)[0]
    v20d=proposal(sorted_prob,sorted_ids,va,"D",.025)[0]
    proxy,pa,imeta=read_bundle(data)
    held=np.flatnonzero([r["partition"]=="holdout" for r in proxy["rows"]])
    background=references(data,proxy)
    model,cols=load(V21/"matcher.joblib")
    actual_rows=[data["train"][val[i]]["reviews"] for i in hold]
    validation_dates=read_raw_review_dates(actual_rows)
    val_blocked={clean(r["text"]) for row in actual_rows for r in row}
    refs=np.full((len(items),5,5),np.nan,dtype="f")
    for j,rs in pool.items():
        eligible=[r for r in rs if clean(r["text"]) not in val_blocked]
        if len(eligible)>=5: refs[j]=measurements(eligible[:5])
    rawmeta=score(vid,np.stack([measurements(r) for r in actual_rows]),refs,model,cols,True)
    vb=base_scores(vid,va,vr);outside=(va[:,9,None]==vid[:,200:]).any(1)
    vb[:,200:]=-100
    for i in np.flatnonzero(outside):vb[i,vid[i]==va[i,9]]=-np.log(10)
    changed=corrections(vb,rawmeta,cfg["center"],cfg["alpha"],cfg["adaptive"])
    vs=protect(vid,identifiers(changed,vid),va)
    real_inputs = (vid,vr,vp,vcross["V6.3"][hold],vcross["V8.0"][hold],
                   temporal(validation_dates,refs[vid,:,0]),va,v19,v20c,v20d,vs,changed-vb)
    real_ref = np.isfinite(refs[vid,:,0]).any(2)
    observed_proxy = np.stack([measurements([data["train"][r["row"]]["reviews"][j]
                               for j in r["query_reviews"]]) for r in proxy["rows"]])
    _,_,oldcal,oldcorrector = load(V19/"correction-C.joblib")

    def proxy_inputs(ix, mask_gold=False):
        c = pa["ids"][ix]
        gold = np.array([proxy["rows"][i]["gold"] for i in ix])
        reference = gallery(data,proxy,ix,background,3,True)
        availability = np.isfinite(reference[c,:,0]).any(2)
        d = temporal(observed_proxy[ix,:,0],reference[c,:,0])
        m = score(c,observed_proxy[ix],reference,model,cols,True)
        if mask_gold:
            missing = c == gold[:,None]
            m[missing] = np.nan
            d[missing] = 0
            availability[missing] = False
        p = m.copy()
        ok = np.isfinite(p)
        p[ok] = posterior(p[ok],oldcal)
        br = rank_score(c,pa["dense"][ix],pa["V6.3"][ix],pa["V8.0"][ix])
        orig = identifiers(br,c)
        new = corrections(br,m,cfg["center"],cfg["alpha"],cfg["adaptive"])
        old,_ = corrected(c,p,br,"C",.3,oldcorrector)
        perm = np.argsort(-br,axis=1,kind="stable")
        si = np.take_along_axis(c,perm,axis=1)
        sp = np.take_along_axis(p,perm,axis=1)
        c20 = proposal(sp,si,orig,"C",.025)[0]
        d20 = proposal(sp,si,orig,"D",.025)[0]
        args = (c,br[:,:200],p,pa["V6.3"][ix],pa["V8.0"][ix],d,orig,old,c20,d20,
                identifiers(new,c),new-br)
        return args, availability, gold

    def prepare(args, ref):
        return materialize(*args,ref)

    def compute(args, ref, ready, weights, prior, margin, only=None):
        return resolve(*args[:6],ref,ready,weights,prior,margin,only)

    selection = np.flatnonzero([r["partition"]!="holdout" for r in proxy["rows"]])
    s, sref, sgold = proxy_inputs(selection)
    sready = prepare(s,sref)
    masks = sready[2]
    overlap = np.array([[(l&r).sum()/max(1,(l|r).sum()) for r in masks] for l in masks])
    accuracy = np.array([((s[0]==sgold[:,None])&m).any(1).mean() for m in masks])
    weights = accuracy/overlap.sum(1)
    weights /= weights.sum()
    bins = np.searchsorted([.02,.05,.10,.25],s[2],side="right")
    usable = np.isfinite(s[2]) & (s[5]>0)
    fallback = float(np.mean(s[5][usable])) if usable.any() else 0.
    prior = np.array([s[5][usable&(bins==j)].mean() if (usable&(bins==j)).any() else fallback
                      for j in range(5)])
    trials = {}
    for margin in (.20,.26,.32):
        ranking,_ = compute(s,sref,sready,weights,prior,margin,["A1-relative"])["A1-relative"]
        trials[margin] = v11.measures(ranking,sgold)["Recall@10"]
    margin = max(trials,key=lambda x:(trials[x],x))
    configuration = {"rules":RULES,"settings":SETTINGS,"relative_margin":margin,
                     "selection_margin_trials":trials,"selection_queries":len(selection),
                     "vote_weights_V19C_V20C_V20D":weights.tolist(),"selection_vote_accuracy":accuracy.tolist(),
                     "selection_vote_jaccard":overlap.tolist(),"temporal_conditional_means":prior.tolist(),
                     "split":split,"v23_source_sha256":file_sha(Path("tools/v23_adaptive.py")),
                     "proxy_bundle_sha256":key(imeta),"baseline_csv_sha256":file_sha(ORIGINAL)}
    fingerprint=key([file_sha(Path(__file__)),configuration,file_sha(V22/"report.json")])[:16]
    out=ART/"V24"/fingerprint
    import sys
    if len(sys.argv)==2:
        out = Path(sys.argv[1])
        if not (out/"submission-manifest.json").is_file():
            raise ValueError("Resume directory has no submission manifest")
        if key(json.loads((out/"configuration.json").read_text())) != key(configuration):
            raise ValueError("Resume configuration mismatch")
    out.mkdir(parents=True,exist_ok=True)
    if not (out/"configuration.json").exists():
        write_json(out/"configuration.json",configuration)
    stage_path = out/"submission-manifest.json"
    test_stage_seconds = None
    if stage_path.exists():
        manifest = json.loads(stage_path.read_text())
        if set(manifest) != set(RULES):
            raise ValueError("Resume requires a complete test manifest")
        for entry in manifest.values():
            if entry["status"] == "verified":
                path = Path(entry["csv"])
                if file_sha(path) != entry["sha256"]:
                    raise ValueError(f"CSV identity differs: {path}")
                from pipelines.common import check_rankings
                check_rankings(archived(path),19858,10,len(items))
            else:
                archived(Path(entry["equivalent_csv"]))
        log = out.parent/"execution.log"
        if log.exists():
            first = getattr(log.stat(),"st_birthtime",None)
            if first is not None and stage_path.stat().st_mtime >= first:
                test_stage_seconds = stage_path.stat().st_mtime - first
    else:
        old_a3=archived(ORIGINAL)
        expected=np.empty_like(old_a3)
        preds={name:np.empty_like(old_a3) for name in RULES}
        secs=dict.fromkeys(RULES,0.)
        print("V24 selection complete; scoring cached test candidates",flush=True)
        for i in range(0,len(ids),256):
            sl=slice(i,i+256)
            c=ids[sl]
            probs=np.array(match[sl])
            known=np.isfinite(probs)
            probs[known]=posterior(probs[known],cal)
            b=base_scores(c,anchor[sl],raw[sl])
            d=corrections(b,match[sl],cfg["center"],cfg["alpha"],cfg["adaptive"])-b
            candidate_dates=dt[c]
            reference=np.isfinite(candidate_dates).any(2)
            args=(c,raw[sl],probs,cross["V6.3"][sl],cross["V8.0"][sl],
                  temporal(observed[sl],candidate_dates),anchor[sl],exact["V19-C"][sl],exact["V20-C"][sl],
                  exact["V20-D"][sl],signed[sl],d)
            ready=prepare(args,reference)
            expected[sl]=ready[0]
            for name,(ranking,elapsed) in compute(args,reference,ready,weights,prior,margin).items():
                preds[name][sl]=ranking
                secs[name]+=elapsed
        np.testing.assert_array_equal(expected,old_a3)
        existing={}
        for path in sorted(ART.rglob("2022320108_final*.csv"),key=lambda p:(out in p.parents,p)):
            try:
                existing.setdefault(v11.key_digest(archived(path)),str(path.resolve()))
            except (KeyError,ValueError):
                continue
        manifest={}
        for name,pred in preds.items():
            path=out/f"2022320108_final_V24-{name}.csv"
            digest=v11.key_digest(pred)
            entry={ "method":RULES[name],"test_changed_sets":int((np.sort(pred,axis=1)!=np.sort(old_a3,axis=1)).any(1).sum()),
                     "test_changed_order":int((pred!=old_a3).any(1).sum()),"test_seconds":secs[name]}
            manifest[name]=entry
            equivalent=existing.get(digest)
            if equivalent and equivalent!=str(path.resolve()):
                entry.update(status="duplicate",equivalent_csv=equivalent)
            else:
                if path.exists():
                    np.testing.assert_array_equal(archived(path),pred)
                else:
                    persist_csv(path,qids,items,pred)
                entry.update(status="verified",csv=str(path.resolve()),sha256=file_sha(path))
                existing[digest]=str(path.resolve())
            write_json(out/"submission-manifest.json",manifest)
    report={"configurations":manifest,"configuration":configuration,"exact_test_baseline_verified":True,
            "prior_test_stage_seconds_approx":test_stage_seconds}
    print("V24 submissions verified; measuring held-out and actual unseen results",flush=True)
    for label,(args,ref,target) in {
        "seen_proxy":proxy_inputs(held),
        "unseen_proxy":proxy_inputs(held,True),
        "actual_unseen":(real_inputs,real_ref,gold),
    }.items():
        ready=prepare(args,ref)
        report[label+"_baseline"]=v11.measures(ready[0],target)
        report[label+"_component_complementarity"]={
            n:v11.paired(p,target,ready[0]) for n,p in zip(("V19-C","V20-C","V20-D"),args[7:10])
        }
        for name,(pred,elapsed) in compute(args,ref,ready,weights,prior,margin).items():
            manifest[name][label]=evaluate(pred,ready[0],target,args[0],ref)
            manifest[name].setdefault("validation_seconds",0.)
            manifest[name]["validation_seconds"]+=elapsed
    report["runtime_seconds"]=time.monotonic()-started
    write_json(out/"report.json",report)
    write_json(out/"submission-manifest.json",manifest)
    registry=ART/"experiment_registry.json"
    history=json.loads(registry.read_text())
    # Public results are supplied measurements and are never used for fitting.
    history.setdefault("V23",{})["kaggle_public_recall_at_10"]=.77872
    history["V23"]["best_public_configuration"]="A3-disagreement"
    history["V24"]={"experiment_id":"V24","status":"complete","report":str(out/"report.json"),
                    "submissions":sum(r["status"]=="verified" for r in manifest.values()),
                    "kaggle_public_recall_at_10":None}
    write_json(registry,history)
    print(out/"report.json",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
