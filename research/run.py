"""条件消融和原始详情审计入口。"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "answer-information": "answer_information_ablation.py",
    "answer-information-summary": "summarize_answer_information.py",
    "detail-provenance": "audit_detail_provenance.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in (
        ROOT / "scripts", ROOT / "src", ROOT / "research/scripts"))
    forwarded = args.args[1:] if args.args[:1] == ["--"] else args.args
    return subprocess.call([sys.executable, str(ROOT / "research/scripts" / TASKS[args.task]),
                            *forwarded], cwd=ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
