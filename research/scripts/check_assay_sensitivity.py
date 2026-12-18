"""检查培养条件与极端标签的敏感性。"""
import json
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from compare_assay_models import features,specs
from evaluate_assay_predictors import read_csv,metrics

import argparse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2] / 'research/outputs')
    args=parser.parse_args()
    root=args.out
    source=root/"assay_predictors_v1"
    rows=read_csv(source/"labels.csv")
    assays=read_csv(source/"assays.csv")
    best=json.loads((root/"assay_predictors_v2/summary.json").read_text())["endpoints"]
    models={name:(mode,proto) for name,mode,proto in specs()}
    studies={}
    for endpoint in ("ecoli_mic","human_hc50"):
     train=[r for r in rows if r["endpoint"]==endpoint and r["split"]=="train"]
     val=[r for r in rows if r["endpoint"]==endpoint and r["split"]=="val"]
     mode,proto=models[best[endpoint]["model"]]
     if endpoint=="ecoli_mic":
      mhb={}
      for r in assays:
       if r["endpoint"]==endpoint and r["medium"]=="MHB":
        mhb.setdefault(r["peptide_id"],[]).append(float(r["log10_um"]))
      restricted=[dict(r,log10_um=float(np.median(mhb[r["peptide_id"]]))) for r in train+val
                  if r["peptide_id"] in mhb]
      tr=[r for r in restricted if r["split"]=="train"]
      va=[r for r in restricted if r["split"]=="val"]

      label="ecoli_MHB_only"
     else:
      tr=[r for r in train if r["peptide_id"] not in ("24273","24289","24285")]
      va=val
      label="hc50_flagged_extremes_excluded_from_training"
     y=np.array([float(r["log10_um"]) for r in tr])
     x=np.array([features(r["sequence"],mode) for r in tr])
     vx=np.array([features(r["sequence"],mode) for r in va])
     vy=np.array([float(r["log10_um"]) for r in va])
     oof=np.empty(len(y))
     groups=[r["cluster_id"] for r in tr]
     for fit,check in GroupKFold(3).split(x,y,groups):
      model=clone(proto).fit(x[fit],y[fit]);oof[check]=model.predict(x[check])
     fitted=clone(proto).fit(x,y)
     original=clone(proto).fit(np.array([features(r["sequence"],mode) for r in train]),
                               np.array([float(r["log10_um"]) for r in train]))
     studies[label]=dict(model=best[endpoint]["model"],train=len(tr),validation_n=len(va),
                          group_cv=metrics(y,oof),validation=metrics(vy,fitted.predict(vx)),
                          same_validation_original_training=metrics(vy,original.predict(vx)),
                          note="Sensitivity analysis only; primary predictor and candidate scores retained.")
    print(json.dumps(studies,indent=2))
    (root/"assay_predictors_v2/sensitivity.json").write_text(json.dumps(studies,indent=2)+"\n")


if __name__ == '__main__':
    main()
