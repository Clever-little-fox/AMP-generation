"""合成样本的数据构建测试。"""
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/data")]
from build_dataset import prepare, assign_splits
from rebuild_reconstruction_split import cluster_training
from amp_generation.descriptors import BASE_FEATURES as FEATURES


class DatasetBuildTests(unittest.TestCase):
    def test_transitive_similarity_stays_in_one_component(self):
        rows = [dict(peptide_id=str(i), sequence=s) for i, s in enumerate(
            ("AAAAAAAAAA", "AAAAAAAACC", "AAAAAACCCC"), 1)]
        cluster_training(rows, Fraction(4, 5), prefix="test")
        self.assertEqual(len({r["cluster_id"] for r in rows}), 1)

        with self.assertRaises(ValueError):
            assign_splits(rows, (.8, .1, .1), 42)

    def test_raw_only_dedup_train_scaler_and_determinism(self):
        with tempfile.TemporaryDirectory() as temporary:
            raw = Path(temporary)
            for i, sequence in enumerate([aa * 10 for aa in "ACDEKR"] + ["A" * 10], 1):
                (raw / f"peptide_{i}.json").write_text(json.dumps(dict(
                    id=i, sequence=sequence, sequenceLength=len(sequence),
                    complexity=dict(name="Monomer"))), encoding="utf-8")
            result = prepare(raw, Fraction(4, 5), (.5, .25, .25), 42)
            tables, scaler, manifest, audit, report = result
            self.assertEqual(len(manifest), 6)
            self.assertEqual(report["decisions"]["duplicate_sequence"], 1)
            self.assertEqual(next(r for r in audit if r["peptide_id"] == "7")["representative_id"], "1")
            self.assertTrue(all(tables.values()))
            matrix = np.array([[r[f] for f in FEATURES] for r in tables["train"]])
            np.testing.assert_allclose(scaler["mean"], matrix.mean(axis=0))
            np.testing.assert_allclose(scaler["std"], matrix.std(axis=0))
            self.assertTrue(all(v > 0 for v in scaler["scale"]))
            self.assertEqual(scaler["training_rows"], len(tables["train"]))
            self.assertEqual(manifest, prepare(raw, Fraction(4, 5), (.5, .25, .25), 42)[2])
            cluster_splits = {}
            for row in manifest:
                self.assertEqual(cluster_splits.setdefault(row["cluster_id"], row["split"]), row["split"])

    def test_empty_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                prepare(Path(temporary), Fraction(4, 5), (.8, .1, .1), 42)


if __name__ == "__main__":
    unittest.main()
