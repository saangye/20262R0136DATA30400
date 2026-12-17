"""Aggregate-only CPU exploration of course product identification data."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from pipelines.common import configure, field_types, load_data, validation_split

FIELDS = ("title", "features", "description", "store")
MODELS = ("V6.3", "V8.0")
RUN_IDS = ("69c6632b070bd37c", "ee9ea5647157b721")
TOKEN = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", re.I)
DATE = re.compile(r"\b(?:released?|launched?|first available|manufactured|copyright|model year)\s*[:©-]?\s*(?:in\s+)?((?:19|20)\d{2})\b", re.I)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
BRAND = re.compile(r"\b(?:brand|manufacturer)\s*:\s*([a-z0-9][a-z0-9 '-]{1,30})", re.I)
MEASURE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*-?\s*(tb|gb|mb|mah|ah|mm|cm|inch(?:es)?|in|ml|l|kw|w|v|kg|g|pack|count|pcs|hz)(?![a-z])", re.I)
DIMENSION = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*[x×]\s*(\d+(?:\.\d+)?)(?:\s*[x×]\s*(\d+(?:\.\d+)?))?\s*(mm|cm|inch(?:es)?|in)(?![a-z])", re.I)
UNIT = {"tb":("storage",1000),"gb":("storage",1),"mb":("storage",.001),
        "mah":("charge",1),"ah":("charge",1000),"mm":("length",1),"cm":("length",10),
        "in":("length",25.4),"inch":("length",25.4),"inches":("length",25.4),
        "ml":("volume",1),"l":("volume",1000),"kw":("power",1000),"w":("power",1),
        "v":("voltage",1),"kg":("mass",1000),"g":("mass",1),
        "pack":("quantity",1),"count":("quantity",1),"pcs":("quantity",1),"hz":("frequency",1)}
SIGNALS = ("model_identifier", "brand_or_store", "numeric_agreement", "numeric_contradiction",
           "rare_overlap", "rare_phrase", "review_agreement", "single_review_evidence", "temporal_compatibility")


def words(text):
    return TOKEN.findall(text.casefold())


def identifier(token):
    return (4 <= len(token) <= 30 and any(c.isdigit() for c in token)
            and any(c.isalpha() for c in token) and token not in {"1st","2nd","3rd","4th","5th"})


def numerical(text):
    result = defaultdict(set)
    for number, unit in MEASURE.findall(text):
        key, scale = UNIT[unit.lower()]
        result[key].add(float(number)*scale)
    for a,b,c,unit in DIMENSION.findall(text):
        scale = UNIT[unit.lower()][1]
        dimensions = sorted(float(value)*scale for value in (a,b,c) if value)
        for position,value in enumerate(dimensions):
            result[f"dimension_{len(dimensions)}_{position}"].add(value)
    return result


def review_year(value):
    if value is None or isinstance(value, bool):
        return np.nan
    try:
        number = float(value)
        if not np.isfinite(number):
            return np.nan
        if abs(number) >= 1e14:
            number /= 1e6
        elif abs(number) >= 1e11:
            number /= 1e3
        result = datetime.fromtimestamp(number, timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        try:
            result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return np.nan
    return result.year + (result.timetuple().tm_yday-1)/365.25 if 1970 <= result.year <= 2100 else np.nan


def stats(values):
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count":0}
    return {"count":len(array), "mean":float(array.mean()), "std":float(array.std()),
            "p10":float(np.quantile(array,.1)), "median":float(np.median(array)),
            "p90":float(np.quantile(array,.9))}


def summaries(records):
    values = defaultdict(list)
    spans, centers, variances = [], [], []
    previous = Counter()
    for row in records:
        reviews = row["reviews"]
        times = np.array([review_year(review.get("timestamp")) for review in reviews])
        valid = times[np.isfinite(times)]
        centers.append(float(np.mean(valid)) if len(valid) else np.nan)
        spans.append(float(np.ptp(valid)*365.25) if len(valid)>1 else np.nan)
        variances.append(float(np.var(valid)) if len(valid)>1 else np.nan)
        for review in reviews:
            text = review.get("text") or ""
            tokens = words(text)
            values["review_words"].append(len(tokens))
            for field in ("rating","helpful_vote","verified_purchase"):
                x = review.get(field)
                if isinstance(x, (int,float)):
                    values[field].append(x)
            previous["explicit_metadata_style_date"] += bool(DATE.search(text))
            previous["standalone_year_mention"] += bool(YEAR.search(text))
            previous["model_like_identifier"] += any(identifier(token) for token in tokens)
            previous["typed_numeric"] += bool(numerical(text))
            previous["parseable_timestamp"] += int(np.isfinite(review_year(review.get("timestamp"))))
            previous["reviews"] += 1
    report = {"values":{key:stats(array) for key,array in values.items()}, "review_counts":dict(previous),
              "within_query_span_days":stats(spans), "query_mean_review_year":stats(centers),
              "within_query_variance_years_squared":stats(variances)}
    report["between_query_mean_variance_years_squared"] = (
        float(np.nanvar(centers)) if np.isfinite(centers).any() else None)
    if "rating" in values and "verified_purchase" in values and len(values["rating"]) == len(values["verified_purchase"]):
        report["rating_by_verified_purchase"] = {
            str(flag):stats([r for r,v in zip(values["rating"],values["verified_purchase"]) if bool(v)==flag])
            for flag in (False,True)}
    return report, np.array(centers), np.array(spans)


def catalog_profiles(data):
    fields = data["product_fields"]
    df = Counter()
    for document in data["documents"]:
        df.update({token for token in words(document) if len(token) >= 4 and not token.isdecimal()})
    profiles = []
    for title, features, description, store in fields:
        prominent = f"{title} {features}"
        all_text = " ".join((prominent, description, store))
        tokens = words(all_text)
        models = {re.sub(r"[-/]", "", t) for t in words(prominent) if identifier(t)}
        rare = {t for t in tokens if (df.get(t,1) <= 30 and len(t)>=4 and not t.isdecimal())}
        # Restrict exact phrase evidence to title to avoid generic long descriptions.
        title_tokens = words(title)
        phrases = set(zip(title_tokens,title_tokens[1:]))
        brand = BRAND.search(features)
        names = {tuple(words(store)), tuple(words(brand.group(1))) if brand else ()} - {()}
        dates = sorted({int(y) for y in DATE.findall(" ".join((prominent, description)))})
        profiles.append((models, rare, phrases, names, numerical(prominent), dates))
    return profiles, df


def signal_row(reviews, profiles, year, df):
    parsed = []
    for text in reviews:
        tokens = words(text)
        codes = {re.sub(r"[-/]", "", t) for t in tokens if identifier(t)}
        parsed.append((set(tokens),codes,set(zip(tokens,tokens[1:])), " "+" ".join(tokens)+" ", numerical(text)))
    output = np.zeros((len(profiles),len(SIGNALS)), dtype=np.float32)
    coverage = np.zeros_like(output,dtype=bool)
    for j,(codes,rare,phrases,names,numbers,dates) in enumerate(profiles):
        evidence, overlap, examples, matches, conflicts = [], [], [], [], []
        for qs,qcodes,qp,qtext,qn in parsed:
            code_count = len(qcodes & codes)
            hits = qs & rare
            rarity = sum(1/np.log2(2+df.get(word,1)) for word in hits)
            name_hit = any(" "+" ".join(name)+" " in qtext for name in names)
            phrase_hits = sum(any(t in rare for t in pair) for pair in phrases & qp)
            pairs = qn.keys() & numbers.keys()
            joint = {key:any(abs(a-b)<=max(.01,.005*max(a,b)) for a in qn[key] for b in numbers[key])
                     for key in pairs}
            agreement = sum(joint.values())
            conflict = sum(not value and key!="length" and len(numbers[key])==len(qn[key])==1
                           for key,value in joint.items())
            evidence.append((code_count, name_hit, phrase_hits))
            overlap.append(rarity)
            matches.append(agreement)
            conflicts.append(conflict)
            examples.append(code_count+agreement+phrase_hits+rarity)
        column = list(zip(*evidence)) if evidence else [(),(),()]
        active = [x>0 for x in examples]
        has_time = np.isfinite(year) and len(dates)==1
        output[j] = [max(column[0]), max(column[1]), max(matches), -max(conflicts),
                     max(overlap), max(column[2]), sum(active), max(examples) if sum(active)==1 else 0,
                     -min(max(dates[0]-year,0),10) if has_time else 0]
        coverage[j] = [bool(codes and any(x[1] for x in parsed)),bool(names),
                       any(numbers.keys() & x[4].keys() for x in parsed),
                       any(numbers.keys() & x[4].keys() for x in parsed),bool(rare),bool(phrases),
                       bool(codes or numbers or rare or phrases),bool(codes or numbers or rare or phrases),has_time]
    return output, coverage


def digest(path):
    with path.open("rb") as source:
        value = hashlib.sha256()
        for block in iter(lambda: source.read(1024**2), b""):
            value.update(block)
    return value.hexdigest()


def export_scores(data_dir, artifacts, output):
    from pipelines.diagnostics import load_model_artifacts, read_json

    configure({"FIELDS":FIELDS, "SEED":42, "TOP_K":10})
    data = load_data(data_dir)
    _, valid, split = validation_split(data["labels"], data["item_ids"], data["train_ids"], fraction=.2)
    sources = {name:(artifacts/name/key, read_json(artifacts/name/key/"report.json"))
               for name,key in zip(MODELS,RUN_IDS)}
    hashes = {key:digest(data_dir/file) for key,file in
              (("catalog","catalog.json"),("labels","train_gold.json"))}
    loaded = {name:load_model_artifacts(name,sources,artifacts,data["labels"][valid],
                                      len(data["item_ids"]),split,hashes) for name in MODELS}
    candidates = loaded[MODELS[0]]["ranks"][:,:200]
    if any(not np.array_equal(candidates, row["ranks"][:,:200]) for row in loaded.values()):
        raise ValueError("Validation candidate order differs between models")
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream,candidates=candidates.astype(np.int32),
                            split=split,catalog_hash=hashes["catalog"],train_hash=hashes["labels"],
                            **{k:row["scores"] for k,row in loaded.items()})


def schema(data_dir, data):
    from pipelines.common import read_records

    catalog, _ = read_records(data_dir/"catalog.json","item_id")
    records = {"catalog":catalog,"train":data["train"],"test":data["test"]}
    def completeness(rows):
        counts = Counter(key for row in rows for key,value in row.items()
                         if value is not None and (not isinstance(value,(str,list,dict)) or bool(value)))
        return {key:{"present":sum(types.values()),"nonempty":counts[key]}
                for key,types in field_types(rows).items()}
    paths = [line.strip() for line in (data_dir/"category_taxonomy.txt").read_text().splitlines() if line.strip()]
    categories = Counter(data["categories"])
    store_categories = defaultdict(Counter)
    for item,category in zip(data["labels"],data["categories"]):
        store = data["product_fields"][item][3]
        if store:
            store_categories[store][category] += 1
    return {**data["stats"],"completeness":{name:completeness(rows) for name,rows in records.items()},
            "taxonomy_depth":dict(Counter(len(re.split(r"\s*(?:>|\||/)\s*",x)) for x in paths)),
            "queries_per_observed_category":stats(list(categories.values())),
            "category_count_per_labeled_store":stats([len(x) for x in store_categories.values()]),
            "most_common_category_share_per_store_min_5_labels":
                stats([max(x.values())/sum(x.values()) for x in store_categories.values() if sum(x.values())>=5]),
            "catalog_words_by_field":{field:stats([len(words(row[i])) for row in data["product_fields"]])
                                      for i,field in enumerate(FIELDS)},
            "catalog_store_frequency":stats(list(Counter(p[3] for p in data["product_fields"] if p[3]).values())),
            "item_id_character_lengths":stats([len(x) for x in data["item_ids"]])}


def temporal(data, profiles, train_year, valid, candidates=None):
    categories = defaultdict(list)
    for name, year in zip(data["categories"], train_year):
        if np.isfinite(year):
            categories[name].append(year)
    dates = [x[-1] for x in profiles]
    known = np.array([x[0] if len(x)==1 else np.nan for x in dates])
    report = {"catalog_with_explicit_date":sum(bool(d) for d in dates),
              "catalog_with_one_unambiguous_year":int(np.isfinite(known).sum()),
              "catalog_explicit_anchor_year":stats(known),
              "category_std_of_query_mean_year":stats([np.std(v) for v in categories.values() if len(v)>1]),
              "query_mean_minus_gold_metadata_year":stats(train_year-known[data["labels"]]),
              "note":"Review timestamps are query-visible. Candidate years use explicit catalog text only. "
                     "Category labels and other products' review dates are descriptive and excluded from scoring."}
    if candidates is not None:
        neighbors = candidates[:,:10]
        gold = data["labels"][valid]
        gaps = np.abs(known[neighbors]-known[gold,None])
        report["explicit_year_gap_to_dense_top10_incorrect_candidates"] = stats(gaps[neighbors != gold[:,None]])
        report["dense_top200_with_explicit_date_fraction"] = float(np.isfinite(known[candidates]).mean())
    return report


def validate_scores(path,data_dir,split,size):
    with np.load(path,allow_pickle=False) as source:
        if (str(source["split"]) != split or str(source["catalog_hash"]) != digest(data_dir/"catalog.json")
                or str(source["train_hash"]) != digest(data_dir/"train_gold.json")):
            raise ValueError("Validation bundle split or input fingerprint differs")
        ids, models = source["candidates"], {name:source[name] for name in MODELS}
    if (ids.ndim!=2 or ids.shape[1]!=200 or ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=size
            or np.any(np.diff(np.sort(ids,axis=1),axis=1)==0)
            or any(x.shape!=ids.shape or x.dtype!=np.float32 or not np.isfinite(x).all() for x in models.values())):
        raise ValueError("Invalid validation candidates or scores")
    return ids, models


def measures(ranked,gold):
    hit = ranked == gold[:,None]
    return {"Recall@10":float(hit.any(axis=1).mean()),
            "MRR@10":float((hit/np.arange(1,11)).sum(axis=1).mean())}


def evaluate(data,valid,ids,models,cfg,profiles,df,years):
    from pipelines.ensemble_submit import rank_predictions
    from tqdm.auto import tqdm

    gold = data["labels"][valid]
    if len(ids) != len(valid):
        raise ValueError("Validation row count differs")
    baseline = rank_predictions(ids, models, cfg)
    depth = cfg["depth"]
    ids = ids[:,:depth]
    probabilities = np.zeros(ids.shape,dtype=np.float64)
    for name in MODELS:
        raw = models[name][:,:depth]
        order = np.argsort(-raw,axis=1,kind="stable")
        probabilities += 1/(20+np.argsort(order,axis=1,kind="stable")+1)
    probabilities += .25/(20+np.arange(1,depth+1))
    fallback = np.take_along_axis(ids,np.argsort(-probabilities,axis=1,kind="stable"),axis=1)
    # Preserve the verified ensemble top ten, then append other candidates by a fixed rank vote.
    width = min(30,depth)
    shortlist = np.array([np.r_[top,rest[~np.isin(rest,top)]][:width] for top,rest in zip(baseline,fallback)])
    features = np.empty((*shortlist.shape,len(SIGNALS)), dtype=np.float32)
    coverage = np.empty_like(features,dtype=bool)
    for k in tqdm(range(len(valid)), desc="Aggregate CPU signal probes"):
        i = valid[k]
        reviews = [r["text"] for r in data["train"][i]["reviews"]]
        features[k],coverage[k] = signal_row(reviews,[profiles[j] for j in shortlist[k]],years[i],df)
    order = np.random.default_rng(42).permutation(len(gold))
    selection, held = np.split(order,[len(order)//2])
    success = (baseline==gold[:,None]).any(axis=1)
    present = (ids==gold[:,None]).any(axis=1)
    selected = shortlist==gold[:,None]
    failures = ~success
    main = {"baseline":measures(baseline,gold),"baseline_selection":measures(baseline[selection],gold[selection]),
            "baseline_held_out":measures(baseline[held],gold[held]),"baseline_config":cfg,
            "candidate_recall_at_baseline_depth":float(present.mean()),
            "candidate_depth":depth,"retrieval_misses_at_baseline_depth":int((~present).sum()),
            "reranking_misses_at_baseline_depth":int((present&failures).sum()),
            "probe_shortlist_depth":width,"reranking_failures_within_probe_shortlist":int((failures&selected.any(axis=1)).sum()),
            "signals":{}}
    base_score = 1/(20+np.arange(1,width+1))
    for index,name in enumerate(SIGNALS):
        x = features[:,:,index]
        eligible = coverage[:,:,index]
        magnitude = np.max(np.abs(x),axis=1,keepdims=True)
        x_scaled = np.divide(x,magnitude,out=np.zeros_like(x),where=magnitude>0)
        def pick(weight):
            scores = base_score + weight*x_scaled
            return np.take_along_axis(shortlist,np.argsort(-scores,axis=1,kind="stable")[:,:10],axis=1)
        weight = max((0.,.0025,.005,.01,.02),key=lambda w:tuple(
            measures(pick(w)[selection],gold[selection]).values()))
        prediction = pick(weight)
        improved = (prediction==gold[:,None]).any(axis=1)
        matched = selected.any(axis=1)
        rows = np.flatnonzero(matched)
        preference = []
        for row in rows:
            at = int(np.argmax(selected[row]))
            if not eligible[row,at] or success[row]:
                continue
            others = x[row,:10][eligible[row,:10]]
            if len(others):
                preference.extend(np.sign(x[row,at]-others))
        main["signals"][name] = {
            "coverage_gold_in_shortlist":float(eligible[selected].mean()) if rows.size else None,
            "coverage_negative":float(eligible[~selected].mean()),
            "gold_signal_when_covered":stats(x[selected&eligible]),
            "incorrect_top10_signal_when_covered":stats(x[:,:10][~selected[:,:10]&eligible[:,:10]]),
            "covered_failed_gold_vs_covered_top10_win_rate_with_half_ties":
                float((np.asarray(preference)+1).mean()/2) if preference else None,
            "compared_failure_pairs":len(preference),"selection_weight":weight,
            "selection":measures(prediction[selection],gold[selection]),
            "held_out":measures(prediction[held],gold[held]),
            "held_out_recovered":int((improved[held]&~success[held]).sum()),
            "held_out_lost":int((~improved[held]&success[held]).sum())}
    return main


def run(data_dir, output, scores=None, configuration=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    started = time.monotonic()
    configure({"FIELDS":FIELDS,"SEED":42,"TOP_K":10})
    data = load_data(data_dir,include_product_fields=True)
    _, valid, split = validation_split(data["labels"],data["item_ids"],data["train_ids"],fraction=.2)
    audit = schema(data_dir,data)
    train, train_year, train_span = summaries(data["train"])
    test, test_year, test_span = summaries(data["test"])
    profile_start = time.monotonic()
    profiles, df = catalog_profiles(data)
    profile_seconds = time.monotonic() - profile_start
    probe_start = time.monotonic()
    ids = models = validation = None
    if scores:
        ids, models = validate_scores(scores,data_dir,split,len(profiles))
        cfg = json.loads(configuration.read_text())
        if "family_results" in cfg:
            cfg = cfg["family_results"]["ensemble"]["selected"]["config"]
        validation = evaluate(data,valid,ids,models,cfg,profiles,df,train_year)
        found = (ids==data["labels"][valid,None]).any(axis=1)
        validation["retrieval_misses_at_200"] = int((~found).sum())
        validation["candidate_recall_at_200"] = float(found.mean())
    probe_seconds = time.monotonic() - probe_start
    report = {"split":split,"timing":{"catalog_profiles_seconds":profile_seconds,
              "score_validation_and_probes_seconds":probe_seconds if validation else None},"audit":audit,"train":train,"test":test,
              "catalog_signal_availability":{key:sum(bool(x[j]) for x in profiles) for j,key in
                   enumerate(("model_identifier","rare_overlap","title_phrase","brand_or_store","typed_numeric","explicit_date"))},
              "temporal":temporal(data,profiles,train_year,valid,ids),
              "validation":validation,"public_kaggle_reference":.69835}
    if validation:
        base = validation["baseline_held_out"]["Recall@10"]
        ordered = sorted(validation["signals"].items(),
                         key=lambda pair: pair[1]["selection"]["Recall@10"],reverse=True)
        report["recommendations"] = [
            {"signal":name,"selection_weight":info["selection_weight"],
             "delta_held_out_recall_at_10":info["held_out"]["Recall@10"]-base,
             "decision":"replicate on a fresh split" if info["held_out"]["Recall@10"]>base else "defer",
             "compute":"CPU feature extraction and score fusion; no GPU needed",
             "scope":"reranking only; retrieval impact unmeasured"}
            for name,info in ordered]
    else:
        report["recommendations"] = [{"decision":"Run the cached-score probes before prioritizing new features."}]
    report["runtime_seconds"] = time.monotonic()-started
    output.mkdir(parents=True,exist_ok=False)
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    text = ["# Exact product identification", "", f"Runtime {report['runtime_seconds']:.1f} seconds.", "",
            "## Temporal evidence", "",
            f"Unambiguous catalog year anchors: {report['temporal']['catalog_with_one_unambiguous_year']:,}.",
            f"Median within-query review span in days (train / test): "
            f"{train['within_query_span_days'].get('median', 'unavailable')} / "
            f"{test['within_query_span_days'].get('median', 'unavailable')}.",
            "Timestamp concentration alone cannot identify a candidate. The proxy requires an explicit catalog year.",
            "", "## Validation probes", ""]
    if validation:
        text.extend([f"Baseline held-out Recall@10: {base:.5f}. "
                     f"Dense retrieval misses at 200: {validation['retrieval_misses_at_200']:,}. "
                     f"Reranking misses at ensemble depth {validation['candidate_depth']}: "
                     f"{validation['reranking_misses_at_baseline_depth']:,}.", "",
                     "| Signal | Selection weight | Held-out R@10 | Held-out MRR@10 | Recovered | Lost |",
                     "|---|---:|---:|---:|---:|---:|"])
        for name, row in ordered:
            text.append(f"| {name} | {row['selection_weight']:.4f} | {row['held_out']['Recall@10']:.5f} | "
                        f"{row['held_out']['MRR@10']:.5f} | {row['held_out_recovered']} | {row['held_out_lost']} |")
        text.extend(["","Weights were chosen on the existing selection half. The holdout has been used in prior experiments.",
                     "These are shortlist probes. They cannot establish whether a signal will recover retrieval misses."])
    else:
        text.append("No cached scores supplied. Error analysis and Recall@10 probes were skipped.")
    text.extend(["", "## Next experiments", ""])
    for item in report["recommendations"]:
        if "signal" in item:
            text.append(f"- {item['signal']}: {item['decision']}. Held-out change "
                        f"{item['delta_held_out_recall_at_10']:+.5f}. {item['compute']}.")
        else:
            text.append(f"- {item['decision']}")
    (output/"report.md").write_text("\n".join(text)+"\n")
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for label,year,span in (("Train",train_year,train_span),("Test",test_year,test_span)):
        observed_years = year[np.isfinite(year)]
        if len(observed_years):
            axes[0].hist(observed_years,bins=np.arange(1970,2102),
                         weights=np.full(len(observed_years),1/len(observed_years)),
                         histtype="step",label=label)
        observed = np.sort(span[np.isfinite(span)])
        axes[1].plot(observed,np.arange(1,len(observed)+1)/max(len(observed),1),label=label)
    axes[0].set(xlabel="Mean review year",ylabel="Fraction per year")
    axes[1].set(xlabel="Within-query span (days)",ylabel="Cumulative fraction")
    for ax in axes:
        ax.legend()
    fig.savefig(output/"review-temporal.png",dpi=150)
    plt.close(fig)
    if validation:
        fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
        ax.barh([name for name,_ in ordered],[row["held_out"]["Recall@10"]-base for _,row in ordered])
        ax.invert_yaxis()
        ax.set(xlabel="Held-out Recall@10 change")
        fig.savefig(output/"signal-lift.png",dpi=150)
        plt.close(fig)
    print(f"Aggregate report saved to {output} ({report['runtime_seconds']:.1f}s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action",required=True)
    for action in ("run","export-scores"):
        command = commands.add_parser(action)
        command.add_argument("--data-dir",type=Path,default=Path("."))
        command.add_argument("--out",type=Path,required=True)
        if action=="run":
            command.add_argument("--scores",type=Path)
            command.add_argument("--configuration",type=Path)
        else:
            command.add_argument("--artifacts",type=Path,default=Path("artifacts"))
    args = parser.parse_args()
    if args.action=="run":
        if bool(args.scores) != bool(args.configuration):
            parser.error("Provide --scores and --configuration together for validation probes")
        run(args.data_dir,args.out,args.scores,args.configuration)
    else:
        export_scores(args.data_dir,args.artifacts,args.out)


if __name__=="__main__":
    main()
