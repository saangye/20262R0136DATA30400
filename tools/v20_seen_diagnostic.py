"""Read-only audit of metadata identification, ranking, and oracle headroom."""
import csv
import json
from pathlib import Path
import time

from joblib import load
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from pipelines import v11
from pipelines.common import configure, load_data, validation_split, write_json
from pipelines.v10 import CACHE, file_sha, key
from tools.v14_temporal import interval
from tools.v19_matching import features, candidate_scores, posterior, index_profiles, measurements

ART=Path("artifacts")
V17=ART/"V17/c414a7d0b0c70b43"
V19=ART/"V19/0112e550b18e6c8b"
V20=ART/"V20/8335aeebc5a1dd4c"
V15=ART/"V15/5993f9a663ff223f"
CUTS=(10,20,50,100,200,500)


def stats(array):
    a=np.asarray(array); a=a[np.isfinite(a)]
    return {"n":int(len(a)),"mean":float(a.mean()) if len(a) else None,
            "p10":float(np.quantile(a,.1)) if len(a) else None,"median":float(np.median(a)) if len(a) else None,
            "p90":float(np.quantile(a,.9)) if len(a) else None}


def gold_rank(ids,gold):
    same=ids==gold[:,None]
    return np.where(same.any(1),same.argmax(1)+1,0)


def recall_row(label,ids,gold,seen):
    rank=gold_rank(ids,gold)
    return {"method":label,"queries":len(ids),**{f"R@{k}":float(((rank>0)&(rank<=k)).mean()) for k in CUTS if k<=ids.shape[1]},
            "seen_pool":float(np.mean(np.isin(ids,seen))),"seen_top1":float(np.mean(np.isin(ids[:,:1],seen))),
            "seen_top10":float(np.mean(np.isin(ids[:,:10],seen))),"gold_missing":int((rank==0).sum()),
            **{f"gold_{a}_{b}":int(((rank>=a)&(rank<=b)).sum()) for a,b in ((1,10),(11,20),(21,50),(51,100),(101,200),(201,500))}}


def compare(label,pred,base,gold):
    h=gold_rank(pred,gold)>0
    b=gold_rank(base,gold)>0
    return {"method":label,**v11.paired(pred,gold,base),"both_correct":int((h&b).sum()),
            "both_wrong":int((~h&~b).sum()),"oracle_union":float((h|b).mean()),"ci95":interval(base,pred,gold)}


def calibration(prob,truth):
    bins=[]; ece=0.
    for a,b in zip((0,.005,.01,.025,.05,.1,.25,.5),(.005,.01,.025,.05,.1,.25,.5,1.00001)):
        m=(prob>=a)&(prob<b)
        if m.any():
            avg=float(prob[m].mean()); rate=float(truth[m].mean())
            bins.append({"lo":a,"hi":b,"n":int(m.sum()),"prediction":avg,"observed":rate})
            ece+=float(m.mean())*abs(avg-rate)
    return {"brier":float(np.mean((prob-truth)**2)),"ece":ece,"bins":bins}


def csv_file(path,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,columns);w.writeheader();w.writerows(rows)


def main():
    started=time.monotonic()
    configure(dict(FIELDS=v11.eda.FIELDS,SEED=42))
    data=load_data(Path("."))
    tr,val,split=validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    original=json.loads((V17/"report.json").read_text())
    reference19=json.loads((V19/"report.json").read_text())
    audit=json.loads((V20/"report.json").read_text())
    identity=[file_sha(Path(__file__)),file_sha(V17/"report.json"),file_sha(V19/"report.json"),split]
    out=ART/"V20"/"seen-oracle"/key(identity)[:16]
    out.mkdir(parents=True,exist_ok=True)
    dense=np.load(ART/CACHE/"validation-500.npy",mmap_mode="r")
    assert v11.key_digest(dense)==original["identity"][2]
    _,hold=np.array_split(np.random.default_rng(42).permutation(len(val)),2)
    ids=dense[hold]; gold=data["labels"][val][hold]
    with np.load(V17/"held-D.npz") as z: base=z["candidates"]
    with np.load(V19/"held-D.npz") as z:
        assert np.array_equal(z["rows"],hold)
        fusion=z["candidates"]; probs=z["match_probabilities"]
    assert v11.measures(base,gold)["Recall@10"]==original["metrics"]["D"]["held"]["Recall@10"]
    pool=index_profiles(data,tr)
    seen_ids=np.asarray([p for p,r in pool.items() if len(r)>=5])
    assert not np.isin(gold,seen_ids).any()
    metadata_ids=np.take_along_axis(ids,np.argsort(-np.nan_to_num(probs,nan=-np.inf),axis=1,kind="stable"),axis=1)
    score_order=np.sort(np.nan_to_num(probs,nan=-np.inf),axis=1)[:,::-1]
    metadata_ids[~np.isfinite(score_order)]=-1
    actual=[recall_row("real_unseen_dense",ids,gold,seen_ids),recall_row("real_unseen_metadata",metadata_ids,gold,seen_ids),
            recall_row("real_unseen_V17_top10",base,gold,seen_ids),recall_row("real_unseen_V19_top10",fusion,gold,seen_ids)]
    fusions=[compare("V17-D",base,base,gold),compare("metadata_only",metadata_ids[:,:10],base,gold),
             compare("V19-D",fusion,base,gold)]
    oracle=base.copy()
    select=(gold_rank(base,gold)==0)&(gold_rank(fusion,gold)>0)
    oracle[select]=fusion[select]
    fusions.append(compare("oracle_union_V17_V19",oracle,base,gold))
    damaged=(gold_rank(base,gold)>0)&(gold_rank(fusion,gold)==0)
    recovered=(gold_rank(base,gold)==0)&(gold_rank(fusion,gold)>0)
    def record_errors(label,mask):
        old_rank=gold_rank(base[mask],gold[mask])
        pre_rank=gold_rank(ids[mask],gold[mask])
        return {"group":label,"queries":int(mask.sum()),"original_top10_rank":stats(old_rank[old_rank>0]),
                "dense_gold_rank":stats(pre_rank[pre_rank>0]),"metadata_scores":stats(probs[mask]),
                "seen_candidate_share":float(np.isin(ids[mask],seen_ids).mean()) if mask.any() else None}
    errors=[record_errors("damaged",damaged),record_errors("recovered",recovered),
            record_errors("both_right",(gold_rank(base,gold)>0)&~damaged)]
    known=np.isfinite(probs)
    cal=calibration(probs[known],(ids==gold[:,None])[known])
    model,cols,calibrator,_=load(V19/"correction-D.joblib")
    # Reconstruct the exact V19 classifier held-out product cohort and review split.
    rng=np.random.default_rng(42)
    products=rng.permutation([p for p,r in pool.items() if len(r)>=5 and np.isfinite(measurements(r)[:,0]).all()])[:9000]
    held=np.array_split(products,6)[-1]
    met={}
    for p in products:
        met[p]=measurements([pool[p][j] for j in rng.permutation(len(pool[p]))[:5]])
    held_m=np.stack([met[p] for p in held])
    q,r=held_m[:,2:],held_m[:,:2]
    lookup={int(p):i for i,p in enumerate(held)}
    labels={int(data["labels"][i]):data["categories"][i] for i in tr}
    training_dense=np.load(ART/CACHE/"train-500.npy",mmap_mode="r")
    train_index={int(data["labels"][i]):j for j,i in enumerate(tr)}
    scores=np.empty((len(held),len(held)),dtype="f")
    # All gallery profiles are eligible without consulting the query label.
    for i in range(len(held)):
        x=features(np.broadcast_to(q[i],(len(held),3,5)),r)
        scores[i]=model.predict_proba(x if cols is None else x[:,cols])[:,1]
    ranking=np.argsort(-scores,axis=1,kind="stable")
    available=held[ranking[:,:500]]
    withheld=held[ranking]
    withheld=withheld[withheld!=held[:,None]].reshape(len(held),-1)[:,:500]
    actual += [recall_row("proxy_same_queries_metadata_present",available,held,held),
               recall_row("proxy_same_queries_gold_memory_removed",withheld,held,held)]
    positives=scores.diagonal()
    groups={k:[] for k in ("random","same_category","dense_five_review_mined","metadata_similar")}
    for i,p in enumerate(held):
        foreign=np.flatnonzero(held!=p)
        groups["random"].append(rng.choice(foreign,10,replace=False))
        same=[j for j in foreign if labels[int(held[j])]==labels[int(p)]]
        groups["same_category"].append(np.asarray(same[:10],dtype=int))
        nearest=[lookup[int(j)] for j in training_dense[train_index[int(p)],:500] if j in lookup and j!=p]
        groups["dense_five_review_mined"].append(np.asarray(nearest[:10],dtype=int))
        by_time=np.argsort(abs(np.median(r[:,:,0],axis=1)-np.median(q[i,:,0])),kind="stable")
        groups["metadata_similar"].append(by_time[by_time!=i][:10])
    negatives=[]
    for label,rows in groups.items():
        active=np.array([len(a)>0 for a in rows])
        pp=positives[active]; nn=np.concatenate([scores[i,a] for i,a in enumerate(rows) if len(a)])
        yy=np.r_[np.ones(len(pp)),np.zeros(len(nn))]
        values=np.r_[pp,nn]
        fpr,tpr,_=roc_curve(yy,values)
        comparisons=np.concatenate([positives[i]-scores[i,a] for i,a in enumerate(rows) if len(a)])
        negatives.append({"type":label,"queries":int(active.sum()),"negative_pairs":len(nn),
            "prevalence":float(yy.mean()),"auc":roc_auc_score(yy,values),"pr_auc":average_precision_score(yy,values),
            "positive_mean":float(pp.mean()),"negative_mean":float(nn.mean()),
            "fpr_at_80_tpr":float(fpr[np.flatnonzero(tpr>=.8)[0]]),
            "fpr_at_90_tpr":float(fpr[np.flatnonzero(tpr>=.9)[0]]),
            "pairwise_accuracy":float(((comparisons>0)+.5*(comparisons==0)).mean()),
            "negatives_outranking_gold":int((comparisons<0).sum()),
            "query_R@10":float(np.mean([1+(scores[i,a]>positives[i]).sum()+(scores[i,a]==positives[i]).sum()<=10
                                       for i,a in enumerate(rows) if len(a)]))})
    with np.load(V17/"final-scores.npz") as z:
        final_ids=z["candidates"]; final_prob=z["confidence"]
    assert v11.key_digest(final_ids[:,:200])==v11.key_digest(np.load(V15/"final-alignment.npz")["candidates"])
    sample=np.random.default_rng(42).choice(len(final_ids),512,replace=False)
    refs=np.full((len(data["item_ids"]),5,5),np.nan,dtype="f")
    # Exclude reference texts repeated in any sampled query.
    from tools.v13_memory import clean
    test_rows=[data["test"][i]["reviews"] for i in sample]
    duplicates={clean(r["text"]) for rows in test_rows for r in rows}
    for p in seen_ids:
        rr=[r for r in pool[p] if clean(r["text"]) not in duplicates]
        if len(rr)>=5: refs[p]=measurements(rr[:5])
    test_meta=np.stack([measurements(x) for x in test_rows])
    ts,_=candidate_scores(final_ids[sample],test_meta,refs,model,cols,True)
    ts_known=np.isfinite(ts);ts[ts_known]=posterior(ts[ts_known],calibrator)
    real_times=np.stack([measurements(data["train"][val[i]]["reviews"]) for i in hold])
    def mean_profile_size(candidates):
        return float(np.isin(candidates,seen_ids).mean())
    calibrated_proxy=posterior(scores,calibrator)
    diag=np.eye(len(held),dtype=bool)
    v15_final=np.load(V15/"final-R_top10.npy",mmap_mode="r")
    with np.load(V15/"validation-R_top10.npz") as prior:
        v15_held=prior["held_out"]
    def margin(rows):
        top10=np.sort(rows,axis=1)[:,-10:]
        return stats(top10[:,-1]-top10[:,0])
    shifts=[{"population":"proxy_seen_gold_memory","queries":len(held),"query_reviews":3,"reference_reviews":2,
             "gold_score":stats(calibrated_proxy.diagonal()),"query_year":stats(np.median(q[:,:,0],axis=1)),
             "metadata_candidate_score":stats(calibrated_proxy),"profile_share":1.},
            {"population":"proxy_same_queries_without_gold_memory","queries":len(held),"query_reviews":3,"reference_reviews":2,
             "query_year":stats(np.median(q[:,:,0],axis=1)),"metadata_candidate_score":stats(calibrated_proxy[~diag]),
             "profile_share":(len(held)-1)/len(held)},
            {"population":"real_unseen","queries":len(hold),"query_reviews":5,"reference_reviews":5,
             "query_year":stats(np.median(real_times[:,:,0],axis=1)),"metadata_candidate_score":stats(probs),
             "profile_share":mean_profile_size(ids),"V15_reciprocal_rank_margin":margin(v15_held)},
            {"population":"test_sample","queries":len(sample),"query_reviews":5,"reference_reviews":5,
             "query_year":stats(np.median(test_meta[:,:,0],axis=1)),"metadata_candidate_score":stats(ts),
             "profile_share":mean_profile_size(final_ids[sample]),"V17_gate_score":stats(final_prob[sample]),"V15_reciprocal_rank_margin":margin(1/(20+v11.ranks(v15_final[sample])))}]
    pd=reference19["comparisons"]["D"]
    gain=pd["proxy_seen"]["delta"]; loss=pd["real_unseen"]["delta"]
    sensitivity=[{"hypothetical_seen":p,"expected_delta":p*gain+(1-p)*loss,
                  "max_unseen_loss_supported":p*gain/(1-p)} for p in (.2,.3,.4,.46,.5,.6,.7)]
    report={"identity":identity,"candidate_recall":actual,"negative_types":negatives,"fusion":fusions,
            "ablation":reference19["metadata_ablation"],"failure_audit":audit["audit"],"error_groups":errors,"distribution":shifts,
            "calibration_real_unseen":cal,"sensitivity":sensitivity,"illustrative_break_even":-loss/(gain-loss),
            "test_profile_candidate_share":mean_profile_size(final_ids),
            "proxy_note":"Same three reviews in both metadata conditions. The second removes only the gold reference. The gallery is restricted to the held-out classifier product cohort. No same-query neural scores exist.",
            "blockers":["No frozen V17 neural scores for the three-review query subset.",
                        "No aligned three-review review-similarity shortlist or cross-encoder hard negatives. Five-review dense candidates used strictly to identify hard-negative products.",
                        "No labels for test seen-product prevalence. Whole-catalog lexical-plus-neural union gains on the paired proxy cannot be measured from these archives."],
            "runtime_seconds":time.monotonic()-started}
    write_json(out/"report.json",report)
    for filename,rows in (("candidate_recall",actual),("negative_type_analysis",negatives),("fusion_comparison",fusions),
                          ("error_decomposition",errors),("distribution_shift",shifts),("sensitivity_analysis",sensitivity),
                          ("metadata_ablation",[{"removed":k,**v} for k,v in report["ablation"].items()])):
        csv_file(out/(filename+".csv"),rows)
    dense_row=actual[0]
    md=f"""# Seen Signal Diagnostic & Oracle Analysis

## Executive Summary
V19은 V17-D 대비 기존 unseen 검증에서 {fusions[2]['lost']}개를 잃고 {fusions[2]['recovered']}개를 회수했다.
paired proxy와 실제 unseen에 공통 V17 점수가 없어 실제 seen 순증은 미측정이다.

## 기존 실험 구현 검증
| 항목 | V17-D | V19 |
|---|---|---|
| 후보 | 고정 V5.1 top-500 | 같은 후보의 V17 순위에 보정 |
| 검증 기준선 | 원래 5리뷰 검증 | seen proxy는 3리뷰 BM25, 실제 unseen은 V17-D |
| 학습 | top-500 LambdaMART / 선택적 승격 | 동일 상품 3+2 양성, 다른 상품의 category·dense·random 음성 |
| 분할 | 기존 seed 42 검증 절반 | 분류 학습·보정·선택·평가 상품 분리 |
| 결합 | top-9 유지·10위 후보 교체 | 메타데이터 보정으로 기존 순위 변경, 참조 없는 후보는 보너스 0 |
| 평가 | R@10 {fusions[0]['Recall@10']:.4f} | 실제 unseen {fusions[2]['Recall@10']:.4f} |
| 매칭 분류 | 해당 없음 | HGB ROC-AUC {reference19['classifiers']['full_hist']['held_pair']['auc']:.4f}, PR-AUC {reference19['classifiers']['full_hist']['held_pair']['pr_auc']:.4f} |

## Seen 활용 실패 원인
동일 쿼리에서 정답 프로필만 제거해 메타데이터 자체의 효과를 측정했다. 신경망 랭킹 개선과는 별개다.
기존 unseen 홀드아웃 정답에는 참조가 없지만, 후보 오답에는 참조가 있을 수 있다.
V19 편향은 참조가 있는 후보에만 적용되는 보정에서 나타나며, 실제 unseen 매칭 보정 쌍의 정답 prevalence는 0이다.

## Candidate Recall 병목
Dense R@200 {dense_row['R@200']:.4f}, R@500 {dense_row['R@500']:.4f}.
대응되는 3리뷰 Dense/V17 후보, 학습 리뷰 유사도 및 cross-encoder 점수가 없어 seen 후보 union은 미측정이다.
후보에 정답이 없는 쿼리도 분모에 포함된다.

## Metadata Matching 병목
negative_type_analysis.csv는 난이도별 AUC, PR-AUC, prevalence 및 오탐을 분리한다.
순위 후보로부터 채굴한 hard negative는 음성 선정에만 사용했다. 동일 3리뷰 cross-encoder hard negative는 미측정이다.

## Score Fusion 병목
기존 V19-D에서 정답이 밀린 {fusions[2]['lost']}개 중 {audit['audit']['protected_by_top_nine']}개는 top-9 보호로 남길 수 있었다.
실제 unseen에서 관측 가능한 보정 확률의 ECE는 {cal['ece']:.5f}였다. 참조가 없는 정답이 평가에서 제외된 조건부 오탐 진단이다.

## Validation Reliability
3리뷰 재인코딩 없이 V17과 동일한 seen 검증은 불가능하다. 리뷰 개수와 참조 개수는 paired proxy의 두 조건에서 동일하다.
test의 후보 참조 비율은 정답 seen 비율을 알려주지 않는다.

## Oracle Headroom
실제 unseen V17–V19 union R@10은 {fusions[2]['oracle_union']:.4f}. oracle은 진단 전용이다.
sensitivity_analysis.csv는 약한 BM25 seen proxy와 실제 unseen 수치를 섞은 가정이다.

## Recommended Next Experiment
동일 3리뷰로 512개 쿼리를 새로 검색하고 후보 200개를 V6.3·V8로 채점한 뒤, 정답 참조만 on/off한다.
두 모델 합계 204,800개 입력 쌍이며, 기존 약 280 pairs/s 기준 pair scoring만 약 12분이다.
V5.1 쿼리 인코딩과 입력 전처리는 별도다. 기존 신경망의 원래 학습 리뷰 노출은 남아 있다.
"""
    (out/"diagnostic_report.md").write_text(md)
    print(out/"report.json")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
