"""13 维条件计算与标准化，保留基础表兼容接口。"""
import collections
import math

BASE_FEATURES = ("length", "net_charge", "lysine_fraction", "arginine_fraction",
            "histidine_fraction", "gravy_kd", "hydrophobic_fraction",
            "aromatic_fraction", "hydrophobic_moment", "glycine_fraction", "proline_fraction")
AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
CONFIG_SHA256 = 'ca7282593766c8a5ae1e1c5e7e7ce50ca529acc87910863dad3a30b07e44f64d'
# 两个疏水性量表均按AMINO_ACIDS的顺序排列。
CONFIG = {
    'ph': 7.0,
    'positive_sidechain_pka': {'K': 10.0, 'R': 12.0, 'H': 5.98},
    'negative_sidechain_pka': {'D': 4.05, 'E': 4.45, 'C': 9.0, 'Y': 10.0},
    'n_terminal_default_pka': 7.5,
    'c_terminal_default_pka': 3.55,
    'n_terminal_residue_pka': {'A': 7.59, 'M': 7.0, 'S': 6.93, 'P': 8.36, 'T': 6.82, 'V': 7.44, 'E': 7.7},
    'c_terminal_residue_pka': {'D': 4.55, 'E': 4.75},
    'gravy_scale': dict(zip(AMINO_ACIDS,
        (1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3))),
    'hydrophobic_residues': 'AVILMFWY',
    'aromatic_residues': 'FWY',
    'moment_scale': dict(zip(AMINO_ACIDS,
        (0.62, 0.29, -0.9, -0.74, 1.19, 0.48, -0.4, 1.38, -1.5, 1.06, 0.64, -0.78, 0.12, -0.85, -2.53, -0.18, -0.05, 1.08, 0.81, 0.26))),
    'moment_angle_degrees': 100.0,
    'length_min': 8,
    'length_max': 50,
}


def describe_base(sequence):
    if not 8 <= len(sequence) <= 50 or set(sequence) - set(AMINO_ACIDS):
        raise ValueError("描述符计算要求8–50个大写标准氨基酸")
    cfg, n = CONFIG, len(sequence)
    counts = collections.Counter(sequence)
    ph = cfg["ph"]
    positive = sum(counts[a] / (1 + 10 ** (ph - p)) for a, p in cfg["positive_sidechain_pka"].items())
    negative = sum(counts[a] / (1 + 10 ** (p - ph)) for a, p in cfg["negative_sidechain_pka"].items())
    nt = cfg["n_terminal_residue_pka"].get(sequence[0], cfg["n_terminal_default_pka"])
    ct = cfg["c_terminal_residue_pka"].get(sequence[-1], cfg["c_terminal_default_pka"])
    charge = positive - negative + 1 / (1 + 10 ** (ph - nt)) - 1 / (1 + 10 ** (ct - ph))
    theta = math.radians(cfg["moment_angle_degrees"])
    x = math.fsum(cfg["moment_scale"][a] * math.cos(i * theta) for i, a in enumerate(sequence))
    y = math.fsum(cfg["moment_scale"][a] * math.sin(i * theta) for i, a in enumerate(sequence))
    return dict(
        length=n, net_charge=charge, lysine_fraction=counts["K"] / n,
        arginine_fraction=counts["R"] / n, histidine_fraction=counts["H"] / n,
        gravy_kd=math.fsum(cfg["gravy_scale"][a] for a in sequence) / n,
        hydrophobic_fraction=sum(counts[a] for a in cfg["hydrophobic_residues"]) / n,
        aromatic_fraction=sum(counts[a] for a in cfg["aromatic_residues"]) / n,
        hydrophobic_moment=math.hypot(x, y) / n,
        glycine_fraction=counts["G"] / n, proline_fraction=counts["P"] / n,
    )


def standardize_base(values, scaler):
    if tuple(scaler["features"]) != BASE_FEATURES or scaler["fitted_on"] != "train":
        raise ValueError("特征顺序或标准化参数来源不一致")
    if not (len(scaler["mean"]) == len(scaler["scale"]) == len(BASE_FEATURES)):
        raise ValueError("标准化参数维度错误")
    result = []
    for key, mean, scale in zip(BASE_FEATURES, scaler["mean"], scaler["scale"]):
        value = float(values[key])
        if not all(math.isfinite(v) for v in (value, mean, scale)) or scale <= 0:
            raise ValueError(f"非法描述符或标准化参数：{key}")
        result.append((value - mean) / scale)
    return result


def distance(left, right, scaler):
    """10项非长度特征的平均标准化绝对误差；越低越好，非活性评分。"""
    a, b = standardize_base(left, scaler), standardize_base(right, scaler)
    return math.fsum(abs(x - y) for x, y in zip(a[1:], b[1:])) / (len(BASE_FEATURES) - 1)


EXTRA_FEATURES = ('molecular_weight_da', 'boman_index')
FEATURES = (*BASE_FEATURES, *EXTRA_FEATURES)

MASSES = dict(zip(AMINO_ACIDS, (
    89.093, 121.158, 133.103, 147.129, 165.189, 75.067, 155.155, 131.173,
    146.188, 131.173, 149.211, 132.118, 115.131, 146.145, 174.20, 105.093,
    119.119, 117.146, 204.225, 181.189,
)))
TRANSFER = dict(zip(AMINO_ACIDS, (
    -1.81, -1.28, 8.72, 6.81, -2.98, -0.94, 4.66, -4.92, 5.55, -4.92,
    -2.35, 6.64, 0.0, 5.54, 14.92, 3.40, 2.57, -4.04, -2.33, 0.14,
)))


def describe(sequence):
    """按模型特征顺序计算完整 13 维原始条件。"""
    raw = describe_base(sequence)
    mass = math.fsum(MASSES[aa] for aa in sequence) - 18.015 * (len(sequence) - 1)
    boman = math.fsum(TRANSFER[aa] for aa in sequence) / len(sequence)
    return dict(raw, molecular_weight_da=mass, boman_index=boman)


def merge_scalers(base, extra):
    """将旧的两组标准化参数合并为 13 维。"""
    if tuple(base['features']) != BASE_FEATURES or base.get('fitted_on') != 'train':
        raise ValueError('Invalid legacy base scaler')
    if extra.get('fitted_on') != 'train' or len(extra['mean']) != 2 or len(extra['scale']) != 2:
        raise ValueError('Invalid legacy extra scaler')
    result = dict(features=list(FEATURES), fitted_on='train',
                  mean=[*base['mean'], *extra['mean']], scale=[*base['scale'], *extra['scale']])
    standardize(dict.fromkeys(FEATURES, 0.), result)
    return result


def condition_scaler(base, config):
    """读取统一参数或兼容旧权重的两组参数。"""
    result = config.get('condition_scaler')
    if result is None:
        return merge_scalers(base, config['extra_scaler'])
    standardize(dict.fromkeys(FEATURES, 0.), result)
    return result


def standardize(values, scaler):
    """按固定特征顺序标准化 13 维条件。"""
    if tuple(scaler['features']) != FEATURES or scaler.get('fitted_on') != 'train':
        raise ValueError('Expected a training-fitted 13D scaler in canonical order')
    if len(scaler['mean']) != 13 or len(scaler['scale']) != 13:
        raise ValueError('Expected 13 means and scales')
    result = []
    for key, mean, scale in zip(FEATURES, scaler['mean'], scaler['scale'], strict=True):
        value = float(values[key])
        if not all(math.isfinite(v) for v in (value, mean, scale)) or scale <= 0:
            raise ValueError(f'Invalid condition/scaler: {key}')
        result.append((value - mean) / scale)
    return result
