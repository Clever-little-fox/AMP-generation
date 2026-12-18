"""汇总回归模型的配对差异并绘图。"""
import json
from pathlib import Path
import numpy as np
from evaluate_assay_predictors import read_csv
import argparse


from amp_generation.plotting import plt, configure_plots, save_figure
configure_plots()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[2] / 'research/outputs/assay_predictors_v2')
    args=parser.parse_args()
    root=args.out
    summary=json.loads((root/"summary.json").read_text())
    rows=read_csv(root/"validation_predictions.csv")
    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    for ax,endpoint,title in zip(axes,("ecoli_mic","human_hc50"),
                                ("E. coli ATCC 25922 MIC","Human erythrocyte HC50")):
     group=[r for r in rows if r["endpoint"]==endpoint]
     clusters={}
     for r in group:
      truth=float(r["measured"])
      value=clusters.setdefault(r["cluster_id"],[0,0,0])
      value[0]+=abs(float(r["previous"])-truth)-abs(float(r["predicted"])-truth)
      value[1]+=abs(float(r["median_baseline"])-truth)-abs(float(r["predicted"])-truth)
      value[2]+=1
     values=np.array(list(clusters.values()))
     indices=np.random.default_rng(42).integers(len(values),size=(10000,len(values)))
     total=values[indices].sum(axis=1)
     stats=summary["endpoints"][endpoint]
     stats["mae_reduction_vs_previous_ci95"]=np.quantile(total[:,0]/total[:,2],[.025,.975]).tolist()
     stats["mae_reduction_vs_median_ci95"]=np.quantile(total[:,1]/total[:,2],[.025,.975]).tolist()
     stats["validation_clusters"]=len(values)
     stats["status"]="exploratory_low_validation_r2"
     vals=[stats[k]["mae_log10_um"] for k in ("train_median_baseline","previous_validation","validation_metrics")]
     bars=ax.bar(["Median\nbaseline","Previous\nRidge","CV-selected\nmodel"],vals,color=["#94a3b8","#64748b","#078075"])
     ax.bar_label(bars,fmt="%.3f",padding=3)
     ax.set_title(f"{title}\nValidation n={len(group)}",loc="left",fontsize=11)
     ax.set_ylim(0,1.1)
     ax.spines[["top","right"]].set_visible(False)
     ax.set_ylabel("MAE in log10 micromolar (lower is better)")
    fig.suptitle("Assay prediction after training-only model selection",fontweight="bold")
    fig.tight_layout()
    save_figure(fig, root/"validation_comparison.png")
    plt.close(fig)
    (root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary["endpoints"],indent=2))


if __name__ == '__main__':
    main()
