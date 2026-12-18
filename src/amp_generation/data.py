"""数据加载、遮盖策略与批次整理。"""
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from amp_generation.paths import ROOT, DATA_DIR
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
PAD_ID, MASK_ID, IGNORE_INDEX = 0, 1, -100
TOKEN_TO_ID = {aa: i + 2 for i, aa in enumerate(AMINO_ACIDS)}
VOCAB_SIZE = len(TOKEN_TO_ID) + 2
STRATEGIES = ("random", "contiguous", "motif_preserving")
TRAIN_MASK_STRATEGIES = (*STRATEGIES, "long_mix")
PROTECTED = set("KRWFY")  # 启发式保护残基，不代表已验证的功能motif
DROP_FEATURES = (
    "lysine_fraction", "arginine_fraction", "histidine_fraction",
    "aromatic_fraction", "glycine_fraction", "proline_fraction",
)
CONDITIONS = ("real", "zero", "no_composition")


def make_mask(sequence, strategy="random", rng=None):
    rng = rng or random
    length = len(sequence)
    if length < 2:
        raise ValueError("序列至少需要2个残基")
    if strategy == "mixed":
        strategy = rng.choice(STRATEGIES)
    if strategy == "long_mix":
        strategy = rng.choice(("random", "long_random", "long_contiguous"))
    count = max(1, min(length - 1, round(length * rng.uniform(0.15, 0.40))))
    if strategy in ("long_random", "long_contiguous"):
        minimum = 9 if length >= 18 else 1
        count = min(length - 1, max(minimum, round(length * rng.uniform(0.30, 0.50))))
    if strategy in ("random", "long_random"):
        positions = rng.sample(range(length), count)
    elif strategy in ("contiguous", "long_contiguous"):
        if strategy == "contiguous":
            count = min(rng.randint(3, 8), length - 1)
        start = rng.randint(0, length - count)
        positions = range(start, start + count)
    elif strategy == "motif_preserving":
        available = [i for i, aa in enumerate(sequence) if aa not in PROTECTED]
        positions = rng.sample(available, min(count, len(available)))
    else:
        raise ValueError(f"未知mask策略：{strategy}")
    mask = [False] * length
    for i in positions:
        mask[i] = True
    return mask, strategy


def fixed_mask(sequence, peptide_id, strategy, seed, epoch=None):
    key = (f"{seed}:{peptide_id}:{strategy}" if epoch is None else
           f"{seed}:{epoch}:{peptide_id}:{strategy}")
    value = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return make_mask(sequence, strategy, random.Random(value))


def condition_indices(features, mode):
    """返回需置零的列；按特征名查找，避免依赖固定列号。"""
    if mode not in CONDITIONS:
        raise ValueError(f"未知条件模式：{mode}")
    if len(features) != 11 or len(set(features)) != 11:
        raise ValueError("要求11项且不重复的描述符")
    if set(DROP_FEATURES) - set(features):
        raise ValueError("缺少组成比例特征，请检查scaler.json")
    if mode == "zero":
        return list(range(len(features)))
    return [features.index(f) for f in DROP_FEATURES] if mode == "no_composition" else []


class PeptideDataset(Dataset):
    def __init__(self, split="train", strategy="random", seed=42, data_dir=DATA_DIR):
        if split not in ("train", "val", "test") or strategy not in (*TRAIN_MASK_STRATEGIES, "mixed"):
            raise ValueError("未知数据划分或遮盖策略")
        self.split, self.strategy, self.seed, self.epoch = split, strategy, seed, 0
        data_dir = Path(data_dir)
        scaler = json.loads((data_dir / "scaler.json").read_text(encoding="utf-8"))
        if scaler["fitted_on"] != "train":
            raise ValueError("标准化参数必须来自训练集")
        self.features = scaler["features"]
        condition_indices(self.features, "real")
        with (data_dir / f"{split}_scaled.csv").open(encoding="utf-8-sig", newline="") as file:
            self.rows = list(csv.DictReader(file))
        if not self.rows:
            raise ValueError("数据集为空")
        for row in self.rows:
            sequence = row["sequence"]
            if not 8 <= len(sequence) <= 50 or set(sequence) - set(AMINO_ACIDS):
                raise ValueError(f"序列异常：{row['peptide_id']}")
            if row["split"] != split:
                raise ValueError("数据集归属不一致")
            if not all(math.isfinite(float(row[k])) for k in self.features):
                raise ValueError("描述符包含非有限值")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        sequence = row["sequence"]
        positions, strategy = fixed_mask(
            sequence, row["peptide_id"], self.strategy, self.seed,
            self.epoch if self.split == "train" else None,
        )
        target = torch.tensor([TOKEN_TO_ID[a] for a in sequence], dtype=torch.long)
        mask = torch.tensor(positions, dtype=torch.bool)
        inputs, labels = target.clone(), target.clone()
        inputs[mask], labels[~mask] = MASK_ID, IGNORE_INDEX
        return {
            "peptide_id": row["peptide_id"], "sequence": sequence, "strategy": strategy,
            "input_ids": inputs, "target_ids": target, "labels": labels, "mask": mask,
            "condition": torch.tensor([float(row[k]) for k in self.features], dtype=torch.float32),
        }


def collate_batch(samples):
    batch = {k: [s[k] for s in samples] for k in ("peptide_id", "sequence", "strategy")}
    for key, padding in (("input_ids", PAD_ID), ("target_ids", PAD_ID),
                         ("labels", IGNORE_INDEX), ("mask", False)):
        batch[key] = pad_sequence([s[key] for s in samples], batch_first=True, padding_value=padding)
    batch["condition"] = torch.stack([s["condition"] for s in samples])
    # CSV的length已标准化；实际序列长度必须从字符串取得。
    batch["lengths"] = torch.tensor([len(s["sequence"]) for s in samples])
    batch["attention_mask"] = batch["input_ids"] != PAD_ID
    batch["mask_valid"] = batch["mask"].any(dim=1)
    return batch


def make_loader(data, batch_size=64):
    return DataLoader(
        data, batch_size=batch_size, shuffle=(data.split == "train"),
        collate_fn=collate_batch, num_workers=0,
        generator=torch.Generator().manual_seed(data.seed),
    )
