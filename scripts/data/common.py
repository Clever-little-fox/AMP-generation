"""数据工具共用的路径、表格读写和编辑距离。"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields=None, *, extrasaction="raise"):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else ["status"])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)


def edit_distance(a, b):
    """插入、删除、替换各记1次；标准全局Levenshtein动态规划。"""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]
