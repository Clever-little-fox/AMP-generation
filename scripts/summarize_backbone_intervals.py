"""汇总改造结果并绘制对比图。"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


from amp_generation.plotting import plt, configure_plots, save_figure
configure_plots()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    summary=json.loads((args.out/"summary.json").read_text())
    with (args.out/"per_lead.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (args.out/"shortlist.csv").open() as f:
        shortlist=list(csv.DictReader(f))
    with Path("data/processed/dbaasp_split_v2/split_manifest.csv").open(encoding="utf-8-sig") as f:
        clusters={r["peptide_id"]:r["cluster_id"] for r in csv.DictReader(f)}
    tables={method:{r["peptide_id"]:r for r in rows if r["method"]==method}
            for method in summary["methods"]}
    reference=tables["target_center"]
    for method,table in tables.items():
        assert table.keys()==reference.keys()
        groups=defaultdict(lambda:[0,0,0])
        for pid,r in table.items():
            v=groups[clusters[pid]]
            v[0]+=int(reference[pid]["has_hit"])-int(r["has_hit"])
            v[1]+=int(reference[pid]["unique_hits"])-int(r["unique_hits"])
            v[2]+=1
        values=np.array(list(groups.values()))
        draws=np.random.default_rng(42).integers(len(values),size=(10000,len(values)))
        sums=values[draws].sum(axis=1)
        summary["methods"][method]["target_success_difference_ci95"]=np.quantile(sums[:,0]/sums[:,2],[.025,.975]).tolist()
        summary["methods"][method]["target_unique_hits_difference_ci95"]=np.quantile(sums[:,1]/sums[:,2],[.025,.975]).tolist()
        chosen=[r for r in shortlist if r["method"]==method]
        summary["methods"][method]["shortlist_nearest_mean"]=float(np.mean([float(r["nearest_training_similarity"]) for r in chosen]))
        summary["methods"][method]["shortlist_nearest_ge_0p8"]=sum(float(r["nearest_training_similarity"])>=.8 for r in chosen)
        summary["methods"][method]["shortlist_exact_training_matches"]=sum(r["training_exact_match"]=="True" for r in chosen)

    names=list(tables)
    labels=["Uniform\nreplacement","Train-frequency\nreplacement","Original\ncondition","Target-center\ncondition"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    colors=["#94a3b8","#64748b","#2879a3","#0d8067"]
    for ax,key,title in zip(axes,("successful","mean_unique_hits"),
                            ("Leads with at least one hit","Unique hits per lead")):
        vals=[summary["methods"][n][key] for n in names]
        if key=="successful":
            vals=[100*v/len(reference) for v in vals]
        bars=ax.bar(labels,vals,color=colors)
        ax.bar_label(bars,labels=[f"{v:.1f}"+("%" if key=="successful" else "") for v in vals],padding=3)
        ax.set_title(title,loc="left",fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_ylim(0,max(vals)*1.22)
    fig.suptitle("Fixed-backbone editing with property interval goals",fontweight="bold")
    fig.text(.5,.01,f"Net charge +1 to +3; GRAVY change within 0.5; 32 candidates per method; {summary['split']} leads",
             ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.92))
    save_figure(fig, args.out/"editing_results.png")
    plt.close(fig)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["methods"],indent=2))


if __name__ == '__main__':
    main()
