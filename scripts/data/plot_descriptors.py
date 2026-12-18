"""绘制当前数据集的条件分布与相关性。"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from common import ROOT, read_csv, write_csv
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from amp_generation.paths import DATA_DIR
from amp_generation.descriptors import BASE_FEATURES as FEATURES, describe_base as describe
from amp_generation.descriptors import FEATURES as CONDITION_FEATURES, describe as describe_condition


from amp_generation.plotting import plt, configure_plots, save_figure
configure_plots()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output directory already exists")
    rows = []
    names = ("train", "val", "test") if args.split == "all" else (args.split,)
    for name in names:
        group = read_csv(args.data_dir / f"{name}.csv")
        if not group or any(r["split"] != name for r in group):
            raise ValueError(f"Empty or mismatched split: {name}")
        rows.extend(group)
    if len({r["peptide_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    features = list(CONDITION_FEATURES)
    values = []
    for row in rows:
        raw = describe_condition(row["sequence"])
        if any(not np.isclose(float(row[k]), raw[k], atol=1e-11, rtol=0) for k in FEATURES):
            raise ValueError(f"Descriptor mismatch: {row['peptide_id']}")
        values.append([raw[k] for k in features])
    matrix = np.array(values)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite values")
    args.out.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(5, 3, figsize=(13, 14), layout="constrained")
    for i, ax in enumerate(axes.flat):
        if i >= len(features):
            ax.set_visible(False)
            continue
        ax.hist(matrix[:, i], bins=30, color="#31799c", edgecolor="white")
        ax.set_title(features[i].replace("_", " "), fontsize=9)
    fig.suptitle(f"13 raw condition features | {args.split} | {len(rows):,} peptides")
    save_figure(fig, args.out / "descriptor_distributions.png")
    plt.close(fig)
    std = matrix.std(axis=0)
    z = (matrix - matrix.mean(axis=0)) / np.where(std > 0, std, 1)
    corr = z.T @ z / len(rows)
    corr[std == 0, :] = np.nan
    corr[:, std == 0] = np.nan
    fig, ax = plt.subplots(figsize=(12, 11), layout="constrained")
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(features)), features, rotation=65, ha="right", fontsize=8)
    ax.set_yticks(range(len(features)), features, fontsize=8)
    for i in range(len(features)):
        for j in range(len(features)):
            label = f"{corr[i, j]:.2f}" if np.isfinite(corr[i, j]) else "N/A"
            ax.text(j, i, label, ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Pearson r; N/A for constant features")
    save_figure(fig, args.out / "descriptor_correlations.png")
    plt.close(fig)
    write_csv(args.out / "descriptor_correlations.csv", [dict(feature=f, **{
        k: float(corr[i, j]) if np.isfinite(corr[i, j]) else ""
        for j, k in enumerate(features)}) for i, f in enumerate(features)])
    report = dict(data_dir=str(args.data_dir.resolve()), split=args.split, rows=len(rows),
                  features=features, feature_count=len(features), scaled=False)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
