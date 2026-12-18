"""改造候选与汇总结果复核。"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_backbone_intervals import in_goal, sha256
from amp_generation.descriptors import describe_base as describe
from amp_generation.data import PROTECTED


from amp_generation.plotting import plt, configure_plots, save_figure
configure_plots()

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.out / "summary.json").read_text())
    protocol = json.loads((args.out / "protocol.json").read_text())
    validation = json.loads((args.validation / "summary.json").read_text())
    assert summary["split"] == protocol["split"] == "test"
    for path, digest in protocol["inputs"].items():
        assert sha256(Path(path)) == digest, path
    source_hash_matches = sha256(Path("scripts/evaluate_backbone_intervals.py")) == protocol["script_sha256"]
    candidates = read(args.out / "candidates.csv")
    cases = read(args.out / "per_lead.csv")
    shortlist = read(args.out / "shortlist.csv")
    test_path = next(Path(p) for p in protocol["inputs"] if p.endswith("test_scaled.csv"))
    test = {r["peptide_id"]: r["sequence"] for r in read(test_path)}
    train_path = next(Path(p) for p in protocol["inputs"] if p.endswith("train_scaled.csv"))
    train = {r["sequence"] for r in read(train_path)}
    assert {r["peptide_id"] for r in cases} == test.keys()
    grouped = defaultdict(list)
    for r in candidates:
        sequence, lead, template = r["sequence"], r["lead"], r["template"]
        assert lead == test[r["peptide_id"]]
        positions = {i for i, a in enumerate(template) if a == "X"}
        assert len(positions) == max(1, round(.3 * len(lead)))
        assert positions == {int(i) - 1 for i in r["edited_positions"].split(";")}
        assert len(sequence) == len(lead) == len(template)
        assert all(template[i] == lead[i] == sequence[i] for i in range(len(lead)) if i not in positions)
        assert all(i not in positions for i, a in enumerate(lead) if a in PROTECTED)
        raw, original = describe(sequence), describe(lead)
        assert all(math.isclose(raw[k], float(r[k]), abs_tol=1e-12) for k in raw)
        assert (r["goal_hit"] == "True") == (sequence != lead and in_goal(raw, original))
        assert int(r["changes"]) == sum(a != b for a, b in zip(sequence, lead))
        assert (r["training_exact_match"] == "True") == (sequence in train)
        grouped[r["peptide_id"], r["method"]].append(r)
    for r in cases:
        if r["eligible"] == "0":
            lead = test[r["peptide_id"]]
            assert sum(a not in PROTECTED for a in lead) < max(1, round(.3 * len(lead)))
            continue
        group = grouped[r["peptide_id"], r["method"]]
        assert len(group) == protocol["budget"]
        assert {int(c["draw"]) for c in group} == set(range(protocol["budget"]))
        hits = {c["sequence"] for c in group if c["goal_hit"] == "True"}
        assert int(r["unique_hits"]) == len(hits)
        assert int(r["has_hit"]) == bool(hits)
        assert int(r["unique"]) == len({c["sequence"] for c in group})
    for method, values in summary["methods"].items():
        group = [r for r in cases if r["method"] == method]
        assert values["successful"] == sum(int(r["has_hit"]) for r in group)
        assert values["leads"] == len(group)
        assert math.isclose(values["mean_unique_hits"], np.mean([int(r["unique_hits"]) for r in group]))
    short_keys = [(r["peptide_id"], r["method"]) for r in shortlist]
    assert len(short_keys) == len(set(short_keys)) == sum(v["successful"] for v in summary["methods"].values())
    assert all(r["goal_hit"] == "True" and r["nearest_evaluated"] == "True" for r in shortlist)
    assert all(r in grouped[r["peptide_id"], r["method"]] for r in shortlist)
    audit = dict(passed=True, source_hash_matches=source_hash_matches,
                 source_note="Historical evaluator source was removed; candidate audit does not certify historical source identity." if not source_hash_matches else "Evaluator source matches protocol.",
                 candidates=len(candidates), eligible=sum(r["method"] == "target_center" for r in cases),
                 unavailable=sum(r["eligible"] == "0" for r in cases), shortlisted=len(shortlist),
                 backbone_preserved_fraction=1.0,
                 shortlist_exact_training_matches=sum(r["training_exact_match"] == "True" for r in shortlist),
                 checks="Input hashes; split membership; budget; protected and visible positions; all descriptors; hit labels; aggregates; shortlist membership")
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    methods = list(summary["methods"])
    labels = ["Uniform", "Train frequency", "Original condition", "Target condition"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(methods))
    for offset, source, label, color in ((-.18, validation, "Validation", "#94a3b8"),
                                         (.18, summary, "Test", "#0d8067")):
        for ax, key in zip(axes, ("successful", "mean_unique_hits")):
            vals = [source["methods"][m][key] for m in methods]
            if key == "successful":
                vals = [100*v/source["methods"][m]["leads"] for m, v in zip(methods, vals)]
            bars = ax.bar(x+offset, vals, .36, label=label, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    for ax, title in zip(axes, ("Leads with a valid edit (%)", "Unique valid edits per lead")):
        ax.set_xticks(x, labels, rotation=15)
        ax.set_title(title, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=.18)
    axes[0].legend(frameon=False)
    fig.suptitle("Fixed-backbone editing: frozen validation protocol on test", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, args.out / "validation_test_comparison.png")
    plt.close(fig)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
