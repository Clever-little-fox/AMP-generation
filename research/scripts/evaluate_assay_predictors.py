"""构建实验标签并拟合回归基线。"""

import argparse
import csv
import json
import math
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from runtime import DATA_DIR, sha256
from descriptor_features import extra_features
from amp_generation.descriptors import AMINO_ACIDS, BASE_FEATURES as FEATURES, describe_base as describe

NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
MIC_TARGET = "Escherichia coli ATCC 25922"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def name(record, field):
    return str((record.get(field) or {}).get("name") or "").strip()


def concentration_um(assay, mass):
    text = str(assay.get("concentration") or "").strip()
    if not NUMBER.fullmatch(text):
        return None
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        return None
    unit = name(assay, "unit").lower().replace("μ", "µ")
    if unit in ("µm", "um"):
        return value
    if unit in ("µg/ml", "ug/ml"):
        return value * 1000 / mass
    return None


def featurize(sequence):
    raw = describe(sequence)
    n = len(sequence)
    mono = [sequence.count(aa) / n for aa in AMINO_ACIDS]
    counts = Counter(sequence[i:i+2] for i in range(n-1))
    di = [counts[a+b] / (n-1) for a in AMINO_ACIDS for b in AMINO_ACIDS]
    return [raw[k] for k in FEATURES] + list(extra_features(sequence, "global")) + mono + di


def metrics(truth, prediction):
    return dict(n=len(truth), mae_log10_um=float(mean_absolute_error(truth, prediction)),
                rmse_log10_um=float(np.sqrt(np.mean((truth-prediction)**2))),
                r2=float(r2_score(truth,prediction)) if len(truth)>1 else None)


def fit_endpoint(rows):
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    if len(train) < 30 or len(val) < 5:
        return None, dict(status="insufficient_labels", train=len(train), val=len(val))
    x=np.array([featurize(r["sequence"]) for r in train])
    y=np.array([r["log10_um"] for r in train])
    groups=[r["cluster_id"] for r in train]
    choices=[]
    for alpha in (1.0,10.0,100.0,1000.0):
        oof=np.empty(len(y))
        for fit,check in GroupKFold(n_splits=3).split(x,y,groups):
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
            model.fit(x[fit],y[fit])
            oof[check]=model.predict(x[check])
        choices.append((metrics(y,oof)["mae_log10_um"],alpha,metrics(y,oof)))
    _,alpha,cv=min(choices,key=lambda item:item[0])
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,y)
    vx=np.array([featurize(r["sequence"]) for r in val])
    vy=np.array([r["log10_um"] for r in val])
    pred=model.predict(vx)
    baseline=np.full(len(vy),np.median(y))
    stats=dict(status="exploratory",train=len(train),validation=len(val),alpha=alpha,
               group_cv=cv,validation_metrics=metrics(vy,pred),
               train_median_baseline=metrics(vy,baseline),
               label_train_min=float(y.min()),label_train_max=float(y.max()))
    for r,p in zip(val,pred):
        r["validation_pred_log10_um"]=float(p)
    return model,stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path, default=DATA_DIR)
    parser.add_argument("--candidates",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    manifest_path=args.data_dir/"split_manifest.csv"
    manifest=read_csv(manifest_path)
    assays=[]; excluded=Counter(); digest=__import__("hashlib").sha256()
    for row in manifest:
        if row["split"]=="test":
            continue
        path=Path(f"data/raw/dbaasp/details/peptide_{row['peptide_id']}.json")
        payload=path.read_bytes()
        digest.update(__import__("hashlib").sha256(payload).digest())
        detail=json.loads(payload)
        if str(detail["id"])!=row["peptide_id"] or detail["sequence"]!=row["sequence"]:
            raise ValueError(f"Raw detail mismatch for {path}")
        mass=extra_features(row["sequence"],"global")[0]
        endpoints=[
            ("ecoli_mic",a,name(a,"activityMeasureGroup")=="MIC"
             and str(a.get("activityMeasureValue") or "").strip()=="MIC")
            for a in detail.get("targetActivities") or [] if name(a,"targetSpecies")==MIC_TARGET]
        endpoints += [
            ("human_hc50",a,str(a.get("activityMeasureForLysisValue") or "").strip()=="50% Hemolysis")
            for a in detail.get("hemoliticCytotoxicActivities") or []
            if name(a,"targetCell")=="Human erythrocytes"]
        for endpoint,a,correct_endpoint in endpoints:
            if not correct_endpoint:
                excluded[endpoint+"_other_endpoint"]+=1
                continue
            value=concentration_um(a,mass)
            if value is None:
                excluded[endpoint+"_censored_range_or_unsupported"]+=1
                continue
            medium=name(a,"medium")
            assays.append(dict(endpoint=endpoint,peptide_id=row["peptide_id"],
                               sequence=row["sequence"],split=row["split"],cluster_id=row["cluster_id"],
                               assay_id=a.get("id"),concentration_raw=a.get("concentration"),
                               unit_raw=name(a,"unit"),concentration_um=value,log10_um=math.log10(value),
                               medium=medium,reference_local=a.get("reference"),
                               ph=a.get("ph"),cfu=a.get("cfu")))
    grouped=defaultdict(list)
    for a in assays:
        grouped[a["endpoint"],a["peptide_id"]].append(a)
    labels=[]
    for (endpoint,pid),group in grouped.items():
        values=[r["log10_um"] for r in group]
        r=group[0]
        labels.append(dict(endpoint=endpoint,peptide_id=pid,sequence=r["sequence"],
                           split=r["split"],cluster_id=r["cluster_id"],log10_um=float(np.median(values)),
                           assays=len(group),log10_spread=max(values)-min(values),
                           media_count=len({r["medium"] for r in group if r["medium"]}),
                           validation_pred_log10_um=""))
    models={}; summary=dict(
        units="log10 micromolar",mic_target=MIC_TARGET,hemolysis_target="Human erythrocytes, 50% Hemolysis",
        aggregation="median log10 concentration across exact assays of matching endpoint",
        limitations=["Assay culture conditions are retained but pooled in this first sequence-only model.",
                     "Only exact positive concentration values in supported units were used; censored values excluded.",
                     "HC50 is a concentration endpoint and does not evaluate non-erythrocyte toxicity.",
                     "Candidate scores are exploratory, not experimental activity or safety evidence."],
        feature_count=len(featurize("ACDEFGHIKLMNPQRSTVWY")),
        excluded_assays=dict(excluded),detail_snapshot_sha256=digest.hexdigest(),
        inputs={str(p):sha256(p) for p in (manifest_path,args.candidates)},endpoints={})
    for endpoint in ("ecoli_mic","human_hc50"):
        model,stats=fit_endpoint([r for r in labels if r["endpoint"]==endpoint])
        summary["endpoints"][endpoint]=stats
        if model is not None:
            models[endpoint]=model
    candidates=read_csv(args.candidates)
    sequences=sorted({r[k] for r in candidates for k in ("sequence","lead")})
    matrix=np.array([featurize(s) for s in sequences])
    predictions={endpoint:dict(zip(sequences,model.predict(matrix))) for endpoint,model in models.items()}
    for row in candidates:
        row["predictor_status"]="exploratory_sequence_ridge"
        for endpoint,values in predictions.items():
            v=float(values[row["sequence"]]); lead=float(values[row["lead"]])
            row[f"predicted_{endpoint}_log10_um"]=v
            row[f"lead_predicted_{endpoint}_log10_um"]=lead
            row[f"delta_{endpoint}_log10_um"]=v-lead
        row["predicted_activity"]="see predicted_ecoli_mic_log10_um" if "ecoli_mic" in predictions else ""
        row["predicted_hemolysis"]="see predicted_human_hc50_log10_um" if "human_hc50" in predictions else ""
        row["predicted_toxicity"]=""
    args.out.mkdir(parents=True,exist_ok=False)
    def save(name,rows):
        with (args.out/name).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    save("assays.csv",assays);save("labels.csv",labels);save("scored_candidates.csv",candidates)
    with (args.out/"models.pkl").open("wb") as f:
        pickle.dump(models,f)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
