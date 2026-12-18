"""串联数据校验、训练和可选测试。"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from amp_generation.paths import DATA_DIR


def plan_steps(args):
    """生成执行步骤及命令参数。"""
    out = args.out.resolve()
    data = out / "dataset" if args.raw else (args.data_dir or DATA_DIR).resolve()
    steps = []
    if args.raw:
        steps.append(("build", ["data-build", "--raw", str(args.raw.resolve()),
                                "--out", str(data), "--seed", str(args.seed)]))

    check = ["data-check", "--data-dir", str(data), "--out", str(out / "data_check")]
    if args.nearest:
        check.append("--nearest")
    steps.append(("check", check))
    steps.append(("verify", ["data-verify", "--data-dir", str(data), "--split", "train",
                              "--out", str(out / "descriptor_check.json")]))
    steps.append(("train", ["train", "--data-dir", str(data), "--out", str(out / "model"),
                             "--epochs", str(args.epochs), "--patience", str(args.patience),
                             "--batch-size", str(args.batch_size), "--lr", str(args.lr),
                             "--weight-decay", str(args.weight_decay), "--seed", str(args.seed)]))
    if args.evaluate_test:
        steps.append(("test", ["reconstruct", "--data-dir", str(data),
                                "--checkpoint", str(out / "model/best.pt"),
                                "--out", str(out / "test")]))
        steps.append(("test_summary", ["reconstruct-summary", "--out", str(out / "test")]))
    return data, [(name, [sys.executable, str(ROOT / "run_pipeline.py"), *command])
                  for name, command in steps]

def run_step(command, log_path):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)
        except BaseException:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   check=False)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        finally:
            process.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, help="Existing compatible dataset; default v2")
    source.add_argument("--raw", type=Path, help="Explicitly build a NEW split from raw detail JSON first")
    parser.add_argument("--out", type=Path, required=True, help="New run directory; current weights are never overwritten")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nearest", action="store_true", help="Also run the slower exact cross-split neighbor audit")
    parser.add_argument("--evaluate-test", action="store_true", help="Explicitly evaluate the held-out set after training")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan; do not create output or execute commands")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output directory must not exist")
    if min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("epochs, patience and batch-size must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Invalid optimizer parameters")
    data, steps = plan_steps(args)
    source_dir = args.raw.resolve() if args.raw else data
    if not source_dir.is_dir():
        parser.error(f"Source directory does not exist: {source_dir}")
    if source_dir == args.out.resolve() or source_dir in args.out.resolve().parents:
        parser.error("Output must be outside the source dataset/raw directory")
    if args.raw:
        if next(source_dir.glob("peptide_*.json"), None) is None:
            parser.error("No peptide_*.json raw details found")
    else:
        required = ["summary.json", "scaler.json", "split_manifest.csv"]
        required += [f"{name}{suffix}.csv" for name in ("train", "val", "test") for suffix in ("", "_scaled")]
        missing = [name for name in required if not (data / name).is_file()]
        if missing:
            parser.error(f"Incomplete dataset: {missing}")
    for name, command in steps:
        print(f"[{name}] {subprocess.list2cmdline(command)}", flush=True)
    if args.dry_run:
        return
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "logs").mkdir()
    state = dict(status="running", python=sys.executable, data_dir=str(data),
                 built_from_raw=bool(args.raw), independent_test_enabled=args.evaluate_test,
                 options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                 checkpoint=str(args.out.resolve() / "model/best.pt"), steps=[])
    state_path = args.out / "pipeline.json"
    def save():
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    save()
    try:
        for name, command in steps:
            record = dict(name=name, command=command, status="running")
            state["steps"].append(record)
            save()
            start = time.perf_counter()
            try:
                run_step(command, args.out / "logs" / f"{name}.log")
                if name == "train" and not (args.out / "model/best.pt").is_file():
                    raise RuntimeError("Trainer completed without best.pt")
            except BaseException as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                record["seconds"] = time.perf_counter() - start
                save()
            record["status"] = "complete"
            save()
        state["status"] = "complete"
    except KeyboardInterrupt:
        state["status"] = "interrupted"
        raise
    except Exception as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save()
    print(f"Retraining complete. New checkpoint: {state['checkpoint']}")


if __name__ == "__main__":
    main()
