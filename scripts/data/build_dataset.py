"""从原始详情构建新的聚类划分与训练标准化参数。"""
import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from common import ROOT, write_csv
from rebuild_reconstruction_split import scan_details, cluster_training
from amp_generation.descriptors import CONFIG_SHA256, BASE_FEATURES as FEATURES, describe_base as describe, standardize_base as standardize

NAMES = ("train", "val", "test")


def assign_splits(rows, ratios, seed):
    """按完整相似性分量分配集合，近似满足目标比例。"""
    groups = defaultdict(list)
    for row in rows:
        groups[row["cluster_id"]].append(row)
    if len(groups) < 3:
        raise ValueError("At least three similarity components are required for three splits")
    components = [groups[key] for key in sorted(groups)]
    random.Random(seed).shuffle(components)
    components.sort(key=len, reverse=True)  # 同样大小的分量保留随机顺序。
    targets = {name: ratio * len(rows) for name, ratio in zip(NAMES, ratios, strict=True)}
    counts = dict.fromkeys(NAMES, 0)
    tables = {name: [] for name in NAMES}
    for position, group in enumerate(components):
        empty = [name for name in NAMES if not tables[name]]
        remaining = len(components) - position
        allowed = empty if remaining == len(empty) else NAMES
        def cost(name):
            return sum((counts[key] + (len(group) if key == name else 0) - targets[key]) ** 2
                       / targets[key] for key in NAMES)
        selected = min(allowed, key=lambda name: (cost(name), NAMES.index(name)))
        for row in group:
            row["split"] = selected
        tables[selected].extend(group)
        counts[selected] += len(group)
    for table in tables.values():
        table.sort(key=lambda row: int(row["peptide_id"]))
    return tables, max(map(len, components))


def prepare(raw_dir, threshold, ratios, seed):
    inventory, digest = scan_details(raw_dir)
    if not inventory:
        raise ValueError(f"No peptide_*.json details found in {raw_dir}")
    ids = [r["peptide_id"] for r in inventory]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source peptide IDs")
    rows, seen = [], {}
    for item in sorted(inventory, key=lambda r: int(r["peptide_id"])):
        item["representative_id"] = ""
        item["decision"] = item["structure_tier"]
        if item["structure_tier"] != "linear":
            continue
        sequence = item["sequence"]
        if sequence in seen:
            item.update(decision="duplicate_sequence", representative_id=seen[sequence])
            continue
        seen[sequence] = item["peptide_id"]
        item.update(decision="included", representative_id=item["peptide_id"])
        rows.append(dict(peptide_id=item["peptide_id"], sequence=sequence, **describe(sequence),
                         evidence_status="gram_tag_present_unadjudicated" if item["database_gram_negative_tag"]
                         else "gram_tag_absent_unadjudicated",
                         activity_positive_label="not_assigned",
                         reconstruction_inclusion="linear_sequence_reconstruction",
                         split="", descriptor_config_sha256=CONFIG_SHA256, cluster_id=""))
    if len(rows) < 3:
        raise ValueError("At least three eligible unique sequences are required")
    cluster_training(rows, threshold, prefix="fresh_cluster")
    tables, largest = assign_splits(rows, ratios, seed)
    matrix = np.array([[r[f] for f in FEATURES] for r in tables["train"]], dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite training descriptors")
    std = matrix.std(axis=0)
    scaler = dict(features=list(FEATURES), fitted_on="train", training_rows=len(matrix),
                  mean=matrix.mean(axis=0).tolist(), std=std.tolist(),
                  scale=np.where(std == 0, 1, std).tolist(), variance_ddof=0,
                  descriptor_config_sha256=CONFIG_SHA256)
    clusters = {}
    manifest = []
    for name, table in tables.items():
        if not table:
            raise ValueError(f"Empty split: {name}")
        for row in table:
            if clusters.setdefault(row["cluster_id"], name) != name:
                raise RuntimeError("Similarity component crosses splits")
            manifest.append({key: row[key] for key in ("peptide_id", "sequence", "cluster_id", "split")})
    report = dict(input_rows=len(rows), detail_records=len(inventory),
                  detail_snapshot_sha256=digest, seed=seed, threshold=str(threshold),
                  similarity_definition="1 - Levenshtein distance / max(lengths)",
                  requested_ratios=dict(zip(NAMES, ratios, strict=True)),
                  split_counts={name: len(table) for name, table in tables.items()},
                  actual_ratios={name: len(table) / len(rows) for name, table in tables.items()},
                  clusters=len(clusters), largest_cluster=largest,
                  decisions=dict(Counter(r["decision"] for r in inventory)),
                  structure_counts=dict(Counter(r["structure_tier"] for r in inventory)),
                  scaler_fitted_on="train", holdout_membership="new; NOT historical v1/v2",
                  source_raw_dir=str(raw_dir.resolve()),
                  scope="Sequence reconstruction eligibility; no MIC/hemolysis activity-positive label",
                  limitations=["Only locally available details are included.",
                               "Whole-component allocation can deviate from requested ratios.",
                               "Existing checkpoints/scalers cannot be reused as a matched evaluation."])
    return tables, scaler, manifest, inventory, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/dbaasp/details")
    parser.add_argument("--out", type=Path, required=True, help="New dataset directory; never overwrite v2")
    parser.add_argument("--similarity", default="0.8")
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        threshold = Fraction(args.similarity)
    except (ValueError, ZeroDivisionError):
        parser.error("similarity must be a number or fraction")
    if not 0 < threshold <= 1:
        parser.error("similarity must be in (0, 1]")
    if not all(np.isfinite(r) and r > 0 for r in args.ratios) or not np.isclose(sum(args.ratios), 1, atol=1e-12, rtol=0):
        parser.error("ratios must be positive, finite and sum to 1")
    if not args.raw.is_dir() or args.out.exists():
        parser.error("Raw directory must exist; output must not exist")

    tables, scaler, manifest, audit, report = prepare(args.raw, threshold, args.ratios, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dataset-build-", dir=args.out.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        for name, rows in tables.items():
            write_csv(stage / f"{name}.csv", rows)
            scaled = [dict(row, **dict(zip(FEATURES, standardize(row, scaler), strict=True))) for row in rows]
            write_csv(stage / f"{name}_scaled.csv", scaled)
        write_csv(stage / "split_manifest.csv", manifest)
        write_csv(stage / "detail_audit.csv", audit)
        (stage / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
        report["builder_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report["shared_rules_sha256"] = hashlib.sha256(Path(__file__).with_name("rebuild_reconstruction_split.py").read_bytes()).hexdigest()
        (stage / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
