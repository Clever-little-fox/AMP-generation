"""模型加载与条件预测。"""
import sys
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from amp_generation.paths import DATA_DIR
from amp_generation.data import AMINO_ACIDS, MASK_ID, PROTECTED, TOKEN_TO_ID
from amp_generation.descriptors import describe_base as describe, distance, standardize_base as standardize
from amp_generation.generate import read_table
from amp_generation.descriptors import FEATURES as CONDITION_FEATURES, standardize as standardize_condition
import hashlib
from p1_common import build_any_model

def load_models(specs, device):
    models = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--checkpoint 需要 NAME=PATH，收到 {spec!r}")
        name, path = spec.split("=", 1)
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        model = build_any_model(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        models.append((name, model))
    return models

@torch.inference_mode()
def predict(models, template, target, scaler, device, extra_condition=()):
    inputs = torch.tensor([[MASK_ID if aa == "X" else TOKEN_TO_ID[aa]
                            for aa in template]], device=device)
    positions = inputs[0] == MASK_ID
    values = (standardize_condition(target, scaler) if tuple(scaler['features']) == CONDITION_FEATURES
              else [*standardize(target, scaler), *extra_condition])
    condition = torch.tensor([values], dtype=torch.float32, device=device)
    lengths = torch.tensor([len(template)])
    probabilities = [(model(inputs, lengths, condition)[0, positions, 2:]).softmax(-1)
                     for _, model in models]
    return torch.stack(probabilities).mean(0).cpu().tolist()

COUNT_FEATURES = (
    ("K", "lysine_fraction"), ("R", "arginine_fraction"),
    ("H", "histidine_fraction"), ("G", "glycine_fraction"),
    ("P", "proline_fraction"), ("FWY", "aromatic_fraction"),
)

def remaining_counts(template, target):
    visible = Counter(template)
    counts = tuple(round(target[feature] * len(template)) - sum(visible[aa] for aa in group)
                   for group, feature in COUNT_FEATURES)
    other = visible["X"] - sum(counts)
    if min(*counts, other) < 0:
        raise ValueError("Target counts conflict with visible residues")
    return (*counts, other)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
