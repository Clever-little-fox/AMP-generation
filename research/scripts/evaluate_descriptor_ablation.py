"""描述符条件与搜索约束消融。"""

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from runtime import (DATA_DIR, COUNT_FEATURES, describe, distance, load_models, predict,
                               read_table, remaining_counts, sha256, torch)
from descriptor_features import FEATURE_GROUPS, MASSES, TRANSFER, extra_features
from amp_generation.descriptors import AMINO_ACIDS, CONFIG

AA_GROUP = {aa: i for i, (group, _) in enumerate(COUNT_FEATURES) for aa in group}
KD = {aa: round(10 * value) for aa, value in CONFIG["gravy_scale"].items()}
HYDROPHOBIC = set(CONFIG["hydrophobic_residues"])
SHIFT = -min(KD.values())
OPTIONS = [(aa, AA_GROUP.get(aa, len(COUNT_FEATURES)), KD[aa], int(aa in HYDROPHOBIC))
           for aa in AMINO_ACIDS]
GROUP_OPTIONS = [set((kd, hydro) for _, g, kd, hydro in OPTIONS if g == group)
                 for group in range(len(COUNT_FEATURES) + 1)]
ADDITIVE_WEIGHTS = (
    {aa: round(1000 * MASSES[aa]) for aa in AMINO_ACIDS},
    {aa: round(100 * TRANSFER[aa]) for aa in AMINO_ACIDS},
)
GROUP_OFFSETS = tuple(tuple(min(weights[aa] for aa, g, _, _ in OPTIONS if g == group)
                            for group in range(len(GROUP_OPTIONS)))
                      for weights in ADDITIVE_WEIGHTS)
NORMALIZED_WEIGHTS = {
    aa: tuple(weights[aa] - offsets[group]
              for weights, offsets in zip(ADDITIVE_WEIGHTS, GROUP_OFFSETS))
    for aa, group, _, _ in OPTIONS
}
ADDITIVE_OPTIONS = tuple(
    tuple({(NORMALIZED_WEIGHTS[aa][axis], hydro) for aa, g, _, hydro in OPTIONS if g == group}
          for group in range(len(GROUP_OPTIONS)))
    for axis in range(len(ADDITIVE_WEIGHTS))
)
JOINT_OPTIONS = tuple(
    tuple(sorted({(kd, hydro, *NORMALIZED_WEIGHTS[aa])
                  for aa, g, kd, hydro in OPTIONS if g == group}))
    for group in range(len(GROUP_OPTIONS))
)


@lru_cache(maxsize=100_000)
def attainable(counts, hydrophobic):
    """用位集表示剩余组成可达的疏水性总和。"""
    positions = sum(counts)
    if not 0 <= hydrophobic <= positions:
        return 0
    if positions == 0:
        return 1
    group = next(i for i, count in enumerate(counts) if count)
    updated = decrement(counts, group)
    result = 0
    for kd, hydro in GROUP_OPTIONS[group]:
        result |= attainable(updated, hydrophobic - hydro) << (SHIFT + kd)
    return result


def decrement(counts, index):
    return (*counts[:index], counts[index] - 1, *counts[index + 1:])


@lru_cache(maxsize=512)
def attainable_extra(axis, counts, hydrophobic):
    """计算组成和疏水配额下单项加性特征的可达总和。"""
    positions = sum(counts)
    if not 0 <= hydrophobic <= positions:
        return 0
    if positions == 0:
        return 1
    group = next(i for i, count in enumerate(counts) if count)
    updated = decrement(counts, group)
    result = 0
    for weight, hydro in ADDITIVE_OPTIONS[axis][group]:
        result |= attainable_extra(axis, updated, hydrophobic - hydro) << weight
    return result


def extra_remainders(template, counts, global_target):
    mass, boman = global_target
    length = len(template)
    raw = (round(1000 * (mass + 18.015 * (length - 1))), round(100 * boman * length))
    return tuple(total - sum(weights[aa] for aa in template if aa != "X")
                 - sum(n * offset for n, offset in zip(counts, offsets))
                 for total, weights, offsets in zip(raw, ADDITIVE_WEIGHTS, GROUP_OFFSETS))


@lru_cache(maxsize=200_000)
def jointly_attainable(counts, kd_sum, hydrophobic, mass, boman):
    """检查剩余组成能否同时满足各项目标总和。"""
    positions = sum(counts)
    if not positions:
        return kd_sum == hydrophobic == mass == boman == 0
    bit = kd_sum + SHIFT * positions
    if bit < 0 or not (attainable(counts, hydrophobic) >> bit) & 1:
        return False
    if any(value < 0 or not (attainable_extra(axis, counts, hydrophobic) >> value) & 1
           for axis, value in enumerate((mass, boman))):
        return False
    group = next(i for i, count in enumerate(counts) if count)
    updated = decrement(counts, group)
    return any(jointly_attainable(updated, kd_sum - kd, hydrophobic - hydro,
                                  mass - weight, boman - energy)
               for kd, hydro, weight, energy in JOINT_OPTIONS[group])


def constrained_beam(template, probabilities, target, width, *, order=None, refresh=None,
                     global_target=None, joint=False):
    if joint and global_target is None:
        raise ValueError("Joint feasibility requires mass and Boman targets")
    masked = [i for i, aa in enumerate(template) if aa == "X"]
    order = list(range(len(masked))) if order is None else order
    if sorted(order) != list(range(len(masked))) or len(probabilities) != len(masked):
        raise ValueError("Decoder needs one probability row per masked position")
    visible = [aa for aa in template if aa != "X"]
    target_sum = round(target["gravy_kd"] * len(template) * 10) - sum(KD[aa] for aa in visible)
    target_hydro = (round(target["hydrophobic_fraction"] * len(template))
                    - sum(aa in HYDROPHOBIC for aa in visible))
    counts = remaining_counts(template, target)
    extras = () if global_target is None else extra_remainders(template, counts, global_target)
    beam = [(0.0, "", counts, target_sum, target_hydro, extras)]
    for position, index in enumerate(order):
        if refresh is not None and position:
            weight_rows = refresh([state[1] for state in beam], position)
        else:
            weight_rows = [probabilities[index]] * len(beam)
        shift = SHIFT * (len(probabilities) - position - 1)
        expanded = []
        for (score, prefix, counts, kd_sum, n_hydro, extras), weights in zip(beam, weight_rows, strict=True):
            for (aa, group, kd, hydro), weight in zip(OPTIONS, weights, strict=True):
                if not counts[group]:
                    continue
                updated = decrement(counts, group)
                new_sum, new_hydro = kd_sum - kd, n_hydro - hydro
                bit = new_sum + shift
                if bit < 0 or not (attainable(updated, new_hydro) >> bit) & 1:
                    continue
                new_extras = tuple(a - b for a, b in zip(extras, NORMALIZED_WEIGHTS[aa])) if extras else ()
                if joint:
                    extra_possible = jointly_attainable(updated, new_sum, new_hydro, *new_extras)
                else:
                    extra_possible = all(value >= 0 and (attainable_extra(axis, updated, new_hydro) >> value) & 1
                                         for axis, value in enumerate(new_extras))
                if not extra_possible:
                    continue
                expanded.append((score + math.log(max(weight, 1e-30)), prefix + aa,
                                 updated, new_sum, new_hydro, new_extras))
        beam = sorted(expanded, key=lambda entry: entry[0], reverse=True)[:width]
    candidates = []
    for _, suffix, counts, kd_sum, n_hydro, extras in beam:
        if any(counts) or kd_sum or n_hydro or any(extras):
            raise RuntimeError("Beam contains a completion violating a hard constraint")
        sequence = list(template)
        for index, aa in zip(order, suffix, strict=True):
            sequence[masked[index]] = aa
        candidates.append("".join(sequence))
    if not candidates and global_target is None:
        raise RuntimeError("No feasible completion")
    return candidates


def cluster_interval(reference, comparison):
    clusters = defaultdict(lambda: [0, 0])
    for first, second in zip(reference, comparison, strict=True):
        assert first["peptide_id"] == second["peptide_id"]
        total = clusters[first["cluster_id"]]
        total[0] += second["top1"] - first["top1"]
        total[1] += 1
    values = np.array(list(clusters.values()))
    indices = np.random.default_rng(42).integers(len(values), size=(10_000, len(values)))
    pooled = values[indices].sum(axis=1)
    return np.quantile(pooled[:, 0] / pooled[:, 1], [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--global-model", type=Path, required=True)
    parser.add_argument("--local-model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.width < 32 or args.limit < 0:
        parser.error("width must be at least 32 and limit cannot be negative")
    scaler_path = args.data_dir / "scaler.json"
    val_path = args.data_dir / "val_scaled.csv"
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    rows = read_table(val_path, "val", scaler)
    if args.limit:
        rows = rows[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = {"base": args.baseline, "global": args.global_model, "local": args.local_model}
    models, scales = {}, {}
    for group, path in paths.items():
        config = torch.load(path, map_location="cpu", weights_only=True)["run_config"]
        if config["source_sha256"]["val_scaled.csv"] != sha256(val_path):
            raise ValueError(f"Checkpoint validation source differs: {path}")
        if config["source_sha256"]["scaler.json"] != sha256(scaler_path):
            raise ValueError(f"Checkpoint scaler differs: {path}")
        models[group] = load_models([f"{group}={path}"], device)
        if group != "base":
            if config.get("extra_descriptors") != group:
                raise ValueError(f"Unexpected descriptor group: {path}")
            scales[group] = config["extra_scaler"]

    records = defaultdict(list)
    started = perf_counter()
    for row in rows:
        original, pid = row["sequence"], row["peptide_id"]
        target = row["raw_descriptors"]
        positions = set(random.Random(f"42:{pid}").sample(range(len(original)), round(0.3 * len(original))))
        template = "".join("X" if i in positions else aa for i, aa in enumerate(original))
        target_extras = {group: extra_features(original, group) for group in FEATURE_GROUPS}
        for group, model in models.items():
            condition = ()
            if group != "base":
                fit = scales[group]
                condition = [(x - m) / s for x, m, s in
                             zip(target_extras[group], fit["mean"], fit["scale"])]
            probs = predict(model, template, target, scaler, device, condition)
            pool = constrained_beam(template, probs, target, args.width)
            base_errors = {seq: distance(describe(seq), target, scaler) for seq in pool}
            greedy_tokens = sum(AMINO_ACIDS[max(range(20), key=p.__getitem__)] == original[i]
                                for i, p in zip(sorted(positions), probs))
            for rank_group in (("base", *FEATURE_GROUPS) if group == "base" else ("base", group)):
                errors = base_errors
                if rank_group != "base":
                    exact = target_extras[rank_group]
                    scales_used = scales[rank_group]["scale"]
                    errors = {seq: 10 * error + sum(abs(a - b) / s for a, b, s in
                              zip(extra_features(seq, rank_group), exact, scales_used))
                              for seq, error in base_errors.items()}
                ranked = sorted(pool, key=errors.__getitem__)[:32]
                records[f"{group}_rank_{rank_group}"].append(dict(
                    peptide_id=pid, cluster_id=row["cluster_id"], sequence=original, template=template,
                    masked=len(positions), greedy_tokens=greedy_tokens, pool_size=len(pool),
                    pool_hit=int(original in pool), final32_hit=int(original in ranked),
                    top1=int(original == ranked[0]), prediction=ranked[0]))

    args.out.mkdir(parents=True, exist_ok=False)
    summary = {"split": "val", "seed": 42, "beam_width": args.width, "output_budget": 32,
               "inputs": {str(p): sha256(p) for p in (val_path, scaler_path, *paths.values())},
               "descriptor_groups": FEATURE_GROUPS,
               "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                               ("evaluate_descriptor_ablation.py", "descriptor_features.py",
                                "decode_comparison.py")},
               "runs": {}}
    with (args.out / "per_template.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["run", *next(iter(records.values()))[0]])
        writer.writeheader()
        for run, results in records.items():
            writer.writerows(dict(run=run, **r) for r in results)
            buckets = {"all": results, "2-4": [r for r in results if r["masked"] <= 4],
                       "5-8": [r for r in results if 5 <= r["masked"] <= 8],
                       "9+": [r for r in results if r["masked"] >= 9]}
            summary["runs"][run] = {label: dict(
                cases=len(bucket), token_accuracy=sum(r["greedy_tokens"] for r in bucket)
                / sum(r["masked"] for r in bucket),
                **{key: sum(r[key] for r in bucket) for key in ("pool_hit", "final32_hit", "top1")})
                for label, bucket in buckets.items() if bucket}
            summary["runs"][run]["top1_diff_ci95"] = cluster_interval(records["base_rank_base"], results)
    summary["elapsed_seconds"] = perf_counter() - started
    report = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
