"""模板采样与基础数据表读取。"""
import csv
import math
import random
from amp_generation.descriptors import AMINO_ACIDS, BASE_FEATURES as FEATURES, describe_base as describe, standardize_base as standardize

def check_template(template):
    if not 8 <= len(template) <= 50 or set(template) - set(AMINO_ACIDS + "X"):
        raise ValueError("模板要求8–50位大写标准氨基酸，用X表示待补全位置")
    if "X" not in template or not set(template) - {"X"}:
        raise ValueError("模板必须同时包含可见残基和X")


def draw_sequences(template, probabilities, samples, seed):
    """固定同一随机种子，可让两个目标条件共享采样随机数。"""
    check_template(template)
    positions = [i for i, a in enumerate(template) if a == "X"]
    if len(probabilities) != len(positions):
        raise ValueError("概率矩阵与遮盖位置数不一致")
    for p in probabilities:
        if len(p) != 20 or any(not math.isfinite(v) or v < 0 for v in p) or sum(p) <= 0:
            raise ValueError("非法残基概率")
    rng, outputs = random.Random(seed), []
    for draw in range(samples + 1):
        sequence = list(template)
        for i, p in zip(positions, probabilities):
            sequence[i] = (AMINO_ACIDS[max(range(20), key=p.__getitem__)] if draw == 0
                           else rng.choices(AMINO_ACIDS, weights=p, k=1)[0])
        outputs.append(("greedy" if draw == 0 else "sample", draw, "".join(sequence)))
    return outputs


def read_table(path, split, scaler):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row["split"] != split:
            raise ValueError(f"{path.name}划分归属不一致")
        raw = describe(row["sequence"])
        actual = standardize(raw, scaler)
        if any(not math.isclose(float(row[f]), v, abs_tol=1e-5, rel_tol=1e-5)
               for f, v in zip(FEATURES, actual)):
            raise ValueError(f"描述符未复现：{row['peptide_id']}，请检查计算定义")
        row["raw_descriptors"] = raw
    if not rows or len({r["peptide_id"] for r in rows}) != len(rows):
        raise ValueError("数据为空或ID重复")
    return rows
