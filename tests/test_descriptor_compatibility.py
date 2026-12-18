"""新旧特征计算与标准化兼容测试。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amp_generation.descriptors import (BASE_FEATURES, FEATURES, describe, describe_base,
    standardize, standardize_base, merge_scalers, condition_scaler)


class DescriptorCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(features=list(BASE_FEATURES), fitted_on="train",
                         mean=[float(i) for i in range(11)], scale=[float(i+1) for i in range(11)])
        self.extra = dict(fitted_on="train", mean=[2429.1801861410636, 1.9055301050512035],
                          scale=[997.596344646237, 2.039529507442793])

    def test_old_and_unified_vectors_are_identical(self):
        for sequence in ("AAAAAAAA", "ACDEFGHIKLMNPQRSTVWY", "KRRWFFGGPPAA"):
            raw = describe(sequence)
            self.assertEqual(tuple(raw), FEATURES)
            self.assertEqual({k: raw[k] for k in BASE_FEATURES}, describe_base(sequence))
            legacy = standardize_base(raw, self.base) + [
                (raw[k]-m)/s for k, m, s in zip(FEATURES[-2:], self.extra["mean"], self.extra["scale"])]
            scaler = condition_scaler(self.base, dict(extra_scaler=self.extra))
            self.assertEqual(standardize(raw, scaler), legacy)
            self.assertEqual(condition_scaler(self.base, dict(condition_scaler=scaler)), scaler)

    def test_analytical_extra_features(self):
        raw = describe("AAAAAAAA")
        self.assertAlmostEqual(raw["molecular_weight_da"], 89.093*8-18.015*7, places=10)
        self.assertAlmostEqual(raw["boman_index"], -1.81, places=12)

    def test_wrong_order_and_invalid_scales_fail(self):
        scaler = merge_scalers(self.base, self.extra)
        raw = describe("AAAAAAAA")
        reordered = dict(scaler, features=list(reversed(FEATURES)))
        with self.assertRaises(ValueError):
            standardize(raw, reordered)
        broken = dict(scaler, scale=[*scaler["scale"][:-1], 0.])
        with self.assertRaises(ValueError):
            standardize(raw, broken)
        with self.assertRaises(ValueError):
            standardize(raw, self.base)


if __name__ == "__main__":
    unittest.main()
