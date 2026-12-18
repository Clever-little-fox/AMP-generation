"""复核遮盖结果并绘制恢复率图。"""
import json
from pathlib import Path
import csv
import numpy as np
from evaluate_frozen_test_masks import summarize

import argparse


from amp_generation.plotting import plt, configure_plots, save_figure
configure_plots()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1] / 'experiments/outputs/frozen_test_masks_v1')
    args=parser.parse_args()
    root=args.out
    s=json.loads((root/"summary.json").read_text())
    with (root/"per_template.csv").open() as f:
     rows=list(csv.DictReader(f))
    int_fields=("masked","direct_correct","correct","top1","hit32","matched","candidates")
    for r in rows:
     for k in int_fields:r[k]=int(r[k])
     r["seconds"]=float(r["seconds"])
     assert r["template"].count("X")==r["masked"]
     assert len(r["prediction"])==len(r["original"])
     assert all(a=="X" or a==b for a,b in zip(r["template"],r["prediction"]))
     assert r["correct"]==sum(a==b for a,b,x in zip(r["original"],r["prediction"],r["template"]) if x=="X")
     assert r["top1"]==int(r["correct"]==r["masked"]) and r["top1"]<=r["hit32"]
    pairs={}
    for r in rows:
     key=r["peptide_id"]
     pairs.setdefault(key,set()).add(r["masked"])
    assert len(pairs)==s["test_peptides"] and all(len(v)==1 for v in pairs.values())
    methods=("random","contiguous","protected")
    for name in methods:
     base=[r for r in rows if r["strategy"]==name and r["mode"]=="baseline"]
     assert summarize(base)==s["runs"][name+"_all"]["all"]
     for r in base:
      if name=="protected":
       assert all(x!="X" for a,x in zip(r["original"],r["template"]) if a in "KRWFY")
      if name=="contiguous":
       inds=[i for i,a in enumerate(r["template"]) if a=="X"]
       assert inds==list(range(inds[0],inds[-1]+1))
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.5))
    for ax,bucket,title in zip(axes,("all","9+"),("Matched test cohort","At least 9 masked residues")):
     vals=[s["runs"][name+"_matched"][bucket] for name in methods]
     bars=ax.bar(["Random","Contiguous","Protected"],[100*r["exact_recovery_rate"] for r in vals],
                 color=["#31799c","#0c806e","#a66532"])
     ax.bar_label(bars,labels=[f'{r["exact_recovered"]}/{r["cases"]}' for r in vals],padding=4)
     ax.set_ylim(0,105);ax.set_ylabel("Exact sequence recovery at rank 1 (%)")
     ax.set_title(title,loc="left",fontweight="bold")
     ax.spines[["top","right"]].set_visible(False)
     ax.grid(axis="y",alpha=.15)
    fig.suptitle("Frozen independent test evaluation",fontweight="bold")
    fig.text(.5,.01,"30% masking; exact target descriptors; same beam and swap budgets across mask shapes",
             ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.94))
    save_figure(fig, root/"test_recovery.png")
    print("Verified every template, metric and fixed-backbone prediction")
    for method in methods:
     a=s["runs"][method+"_matched"]["all"]
     b=s["runs"][method+"_matched"]["9+"]
     print(method,a,b)
    print("protected unavailable",s["protected_unavailable"])


if __name__ == '__main__':
    main()
