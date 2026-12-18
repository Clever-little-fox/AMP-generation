"""研究用局部特征与全局条件适配。"""

import math
from collections import Counter

from amp_generation.descriptors import AMINO_ACIDS, CONFIG, MASSES, TRANSFER, describe

FEATURE_GROUPS = {
    "global": ("molecular_weight_da", "boman_index"),
    "local": ("max_kr_fraction_7", "max_hydrophobic_moment_7", "repeat_trigram_fraction"),
}

# https://modlamp.org/_modules/modlamp/core.html
WINDOW = 7
PHASES = tuple(complex(math.cos(i * math.radians(CONFIG["moment_angle_degrees"])),
                       math.sin(i * math.radians(CONFIG["moment_angle_degrees"])))
               for i in range(WINDOW))


def extra_features(sequence, group):
    if group == "global":
        raw = describe(sequence)
        return raw['molecular_weight_da'], raw['boman_index']
    if group != "local":
        raise ValueError(f"Unknown descriptor group: {group}")
    windows = [sequence[i:i + WINDOW] for i in range(len(sequence) - WINDOW + 1)]
    kr = max(w.count("K") + w.count("R") for w in windows) / WINDOW
    moment_scale = CONFIG["moment_scale"]
    moment = max(abs(sum(moment_scale[aa] * phase for aa, phase in zip(w, PHASES)))
                 for w in windows) / WINDOW
    trigrams = Counter(sequence[i:i + 3] for i in range(len(sequence) - 2))
    repeated = sum(count for count in trigrams.values() if count > 1) / (len(sequence) - 2)
    return kr, moment, repeated
