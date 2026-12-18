"""重训步骤与参数传递测试。"""
import sys
import unittest
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from retrain import plan_steps


def options(**overrides):
    values = dict(out=Path("unused_run"), data_dir=Path("unused_dataset"), raw=None,
                  seed=42, epochs=40, patience=40, batch_size=64, lr=.001,
                  weight_decay=.01, nearest=False, evaluate_test=False)
    return Namespace(**(values | overrides))


class RetrainPlanTests(unittest.TestCase):
    def test_default_never_builds_or_evaluates_test(self):
        _, steps = plan_steps(options())
        self.assertEqual([name for name, _ in steps], ["check", "verify", "train"])
        self.assertTrue(all(command[0] == sys.executable for _, command in steps))

    def test_raw_is_explicit_and_uses_new_dataset(self):
        data, steps = plan_steps(options(raw=Path("unused_raw"), data_dir=None))
        self.assertEqual(steps[0][0], "build")
        self.assertEqual(data, Path("unused_run").resolve() / "dataset")
        self.assertIn(str(data), steps[-1][1])

    def test_test_evaluation_uses_new_model_only(self):
        _, steps = plan_steps(options(evaluate_test=True))
        self.assertEqual([name for name, _ in steps][-2:], ["test", "test_summary"])
        test = steps[-2][1]
        self.assertEqual(test[test.index("--checkpoint") + 1],
                         str(Path("unused_run").resolve() / "model/best.pt"))


if __name__ == "__main__":
    unittest.main()
