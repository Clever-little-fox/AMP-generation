"""联合描述符约束搜索与遮盖位点交换。"""

import math
from functools import lru_cache


from runtime import COUNT_FEATURES, describe, distance, remaining_counts
from amp_generation.descriptors import MASSES, TRANSFER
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

from itertools import combinations

def swap_scores(initial, template, target, scaler, breadth, rounds, *, select=None, max_extra=None):
    """保留全部已评分候选以统计候选池覆盖。"""
    errors = initial.copy()
    def frontier_of(candidates):
        if select is not None:
            return select(candidates, breadth)
        return sorted(candidates, key=candidates.__getitem__)[:breadth]

    pairs = list(combinations((i for i, aa in enumerate(template) if aa == "X"), 2))
    frontier = frontier_of(errors)
    for _ in range(rounds):
        neighbors = {}
        for sequence in frontier:
            for i, j in pairs:
                if sequence[i] == sequence[j]:
                    continue
                candidate = sequence[:i] + sequence[j] + sequence[i+1:j] + sequence[i] + sequence[j+1:]
                if candidate not in errors:
                    if max_extra is not None and len(errors) - len(initial) >= max_extra:
                        return errors
                    neighbors[candidate] = distance(describe(candidate), target, scaler)
                    errors[candidate] = neighbors[candidate]
        frontier = frontier_of(neighbors)
        if not frontier:
            break
    return errors
