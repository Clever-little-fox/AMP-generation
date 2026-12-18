"""可选研究任务分发。"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "train-variants": "scripts/train_p1.py",
    "train-baseline": "modules/train_baseline.py",
    "train-scorer": "scripts/train_sequence_scorer.py",
    "ablation": "scripts/evaluate_descriptor_ablation.py",
    "swaps": "scripts/evaluate_masked_swaps.py",
    "reconstruct-comparison": "scripts/evaluate_frozen_test_masks.py",
    "assay-labels": "scripts/evaluate_assay_predictors.py",
    "assay-compare": "scripts/compare_assay_models.py",
    "assay-summary": "scripts/summarize_assay_comparison.py",
    "assay-sensitivity": "scripts/check_assay_sensitivity.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (
        ROOT / "research/scripts", ROOT / "research/modules", ROOT / "scripts", ROOT / "src"))
    forwarded = args.args[1:] if args.args[:1] == ["--"] else args.args
    raise SystemExit(subprocess.call([sys.executable, str(ROOT / "research" / TASKS[args.task]),
                                     *forwarded], cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
