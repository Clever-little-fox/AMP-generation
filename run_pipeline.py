"""主流程命令分发。"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    "data-fetch": "scripts/data/dbaasp_fetch.py",
    "data-audit": "scripts/data/audit_dbaasp_list.py",
    "data-download": "scripts/data/download_dbaasp_details.py",
    "data-parse": "scripts/data/parse_dbaasp_details.py",
    "data-build": "scripts/data/build_dataset.py",
    "data-rebuild": "scripts/data/rebuild_reconstruction_split.py", #从v1前置表中读取，构建只增加训练集的v2
    "data-check": "scripts/data/check_split.py",
    "data-verify": "scripts/data/verify_descriptors.py",
    "data-plot": "scripts/data/plot_descriptors.py",
    "train": "scripts/train_p1.py",
    "retrain": "scripts/retrain.py",
    "reconstruct": "scripts/evaluate_frozen_test_masks.py",
    "edit": "scripts/evaluate_backbone_intervals.py",
    "reconstruct-summary": "scripts/summarize_frozen_test_masks.py",
    "edit-summary": "scripts/summarize_backbone_intervals.py",
    "edit-audit": "scripts/audit_backbone_test.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments passed to the selected script")
    args = parser.parse_args()
    forwarded = args.args[1:] if args.args[:1] == ["--"] else args.args
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT / "scripts"),
                                        env.get("PYTHONPATH", "")])
    return subprocess.call([sys.executable, str(ROOT / TASKS[args.task]), *forwarded], cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
