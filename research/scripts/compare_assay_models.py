"""通过训练集分组交叉验证比较活性回归模型。"""

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from evaluate_assay_predictors import featurize, metrics, read_csv
from descriptor_features import extra_features
from amp_generation.descriptors import CONFIG
from runtime import sha256


def features(sequence, mode):
    full = featurize(sequence)
    if mode == "full":
        return full
    values = full[:33] + list(extra_features(sequence, "local"))
    n = len(sequence)
    scales = [CONFIG["gravy_scale"], CONFIG["moment_scale"],
              {aa: float(aa in "KR") for aa in CONFIG["gravy_scale"]}]
    for scale in scales:
        encoded = np.array([scale[aa] for aa in sequence])

        values.extend(float(np.mean(encoded[:-lag] * encoded[lag:])) for lag in (1,2,3))
        values.extend(float(np.mean(part)) for part in np.array_split(encoded,3))
    return values


def specs():
    for mode in ("compact","full"):
        for alpha in (10,100,1000,10000):
            yield f"{mode}_ridge_{alpha}",mode,make_pipeline(StandardScaler(),Ridge(alpha=alpha))
        for c in (0.3,1,3):
            yield f"{mode}_svr_{c}",mode,make_pipeline(StandardScaler(),SVR(C=c,epsilon=.2))
    for leaf in (3,10):
        yield f"compact_extra_{leaf}","compact",ExtraTreesRegressor(
            n_estimators=200,min_samples_leaf=leaf,max_features=.7,n_jobs=2,random_state=42,
            criterion="absolute_error")
    for leaf in (10,25):
        yield f"compact_hist_{leaf}","compact",HistGradientBoostingRegressor(
            loss="absolute_error",max_iter=120,max_leaf_nodes=7,min_samples_leaf=leaf,
            l2_regularization=10,learning_rate=.05,random_state=42,early_stopping=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--candidates",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    labels=read_csv(args.source/"labels.csv")

    log=[]; predictions=[]; selected={}; summary={}
    configurations=list(specs())
    for endpoint in ("ecoli_mic","human_hc50"):
        train=[r for r in labels if r["endpoint"]==endpoint and r["split"]=="train"]
        val=[r for r in labels if r["endpoint"]==endpoint and r["split"]=="val"]
        assert len({r["peptide_id"] for r in train+val})==len(train)+len(val)
        tx={mode:np.array([features(r["sequence"],mode) for r in train]) for mode in ("compact","full")}
        vx={mode:np.array([features(r["sequence"],mode) for r in val]) for mode in tx}
        y=np.array([float(r["log10_um"]) for r in train])
        vy=np.array([float(r["log10_um"]) for r in val])
        groups=[r["cluster_id"] for r in train]
        folds=list(GroupKFold(3).split(tx["compact"],y,groups))
        for fit,check in folds:
            assert {groups[i] for i in fit}.isdisjoint(groups[i] for i in check)
        outcomes=[]
        for name,mode,prototype in configurations:
            oof=np.empty(len(y))
            for fit,check in folds:
                model=clone(prototype).fit(tx[mode][fit],y[fit])
                oof[check]=model.predict(tx[mode][check])
            cv=metrics(y,oof)
            outcomes.append((cv["mae_log10_um"],name,mode,prototype,cv))
            log.append(dict(endpoint=endpoint,model=name,feature_mode=mode,**cv))
            print(endpoint,name,round(cv["mae_log10_um"],4),flush=True)
        _,name,mode,prototype,cv=min(outcomes,key=lambda r:r[0])
        model=clone(prototype).fit(tx[mode],y)
        pred=model.predict(vx[mode])
        baseline=np.full(len(vy),np.median(y))
        selected[endpoint]=(mode,model)
        summary[endpoint]=dict(
            selected_by="minimum train-only 3-fold cluster-CV MAE",model=name,
            features=tx[mode].shape[1],train=len(train),validation=len(val),group_cv=cv,
            validation_metrics=metrics(vy,pred),train_median_baseline=metrics(vy,baseline),
            previous_validation=metrics(vy,np.array([float(r["validation_pred_log10_um"]) for r in val])))
        for r,a,b in zip(val,pred,baseline,strict=True):
            predictions.append(dict(endpoint=endpoint,peptide_id=r["peptide_id"],
                                    cluster_id=r["cluster_id"],measured=float(r["log10_um"]),
                                    predicted=float(a),median_baseline=float(b),
                                    previous=float(r["validation_pred_log10_um"])))
    candidates=read_csv(args.candidates)
    seqs=sorted({r[k] for r in candidates for k in ("sequence","lead")})
    for endpoint,(mode,model) in selected.items():
        values=dict(zip(seqs,model.predict(np.array([features(s,mode) for s in seqs])),strict=True))
        for r in candidates:
            r[f"v2_predicted_{endpoint}_log10_um"]=float(values[r["sequence"]])
            r[f"v2_lead_{endpoint}_log10_um"]=float(values[r["lead"]])
            r[f"v2_delta_{endpoint}_log10_um"]=float(values[r["sequence"]]-values[r["lead"]])
            r["predictor_status"]="exploratory_v2_pending_independent_test"
    args.out.mkdir(parents=True,exist_ok=False)
    def save(name,rows):
        with (args.out/name).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    save("cv_trials.csv",log);save("validation_predictions.csv",predictions)
    save("scored_candidates.csv",candidates)
    with (args.out/"models.pkl").open("wb") as f:
        pickle.dump(selected,f)
    report=dict(endpoints=summary,
                protocol="All configurations compared on training folds only. Selected models evaluated on frozen validation.",
                units="log10 micromolar",inputs={str(path):sha256(path) for path in
                    (args.source/"labels.csv",args.candidates)},
                limitations=["Validation peptides have been used repeatedly during project exploration.",
                             "Assay conditions and interval measurements require further modeling.",
                             "Candidate predictions are exploratory and have not been experimentally verified."])
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
