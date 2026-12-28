"""Exercise the bundled CPU demo without local experiment data."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


DEMO = Path(__file__).resolve().parents[1] / "demo"
sys.path.insert(0, str(DEMO.parent / "src"))
from rcf import reasoning_conflict


class ReasoningConflictTest(unittest.TestCase):
    def test_signed_selection_magnitude_weights_and_neutral_evidence(self):
        # The largest signed score in the first group is -2, even though |-9| is larger.
        scores = pd.DataFrame([[-9., -2., 3., 5.]] * 2, index=["a", "b"], columns=list("wxyz"))
        pred = pd.Series({"b": 0, "a": 1})  # Predictions must align by case ID.
        groups = {"g1": ["w", "x"], "g2": ["y"], "g3": ["z"]}
        tendencies = {"w": 1, "x": -1, "y": 1, "z": 0}
        summary, evidence = reasoning_conflict(scores, pred, groups, tendencies)
        self.assertEqual(evidence.concept.tolist(), ["x", "y", "z"] * 2)
        np.testing.assert_allclose(summary.rcf, [2 / 10, 3 / 10])
        np.testing.assert_allclose(evidence.normalized_abs_weight, [0.2, 0.3, 0.5] * 2)
        np.testing.assert_allclose(evidence.rcf_contribution, [0.2, 0, 0, 0, 0.3, 0])

    def test_ties_zero_evidence_and_full_conflict(self):
        scores = pd.DataFrame({"a": [0., 1.], "b": [0., 1.]})
        summary, detail = reasoning_conflict(scores, pd.Series([0, 0]),
                                             {"g": ["b", "a"]}, {"a": -1, "b": 1})
        self.assertEqual(detail.concept.tolist(), ["b", "b"])
        np.testing.assert_array_equal(summary.rcf, [0., 1.])
        np.testing.assert_array_equal(detail.normalized_abs_weight, [0., 1.])

    def test_reject_invalid_inputs(self):
        scores = pd.DataFrame({"a": [1.]})
        for values, pred, groups, tendencies in [
            (scores, [2], {"g": ["a"]}, {"a": 1}),
            (scores, [0], {"g": ["a"]}, {}),
            (scores, [0], {"g": ["a", "a"]}, {"a": 1}),
            (scores * np.nan, [0], {"g": ["a"]}, {"a": 1}),
        ]:
            with self.subTest(pred=pred, groups=groups, tendencies=tendencies), self.assertRaises(ValueError):
                reasoning_conflict(values, pd.Series(pred), groups, tendencies)


class DemoTest(unittest.TestCase):
    def test_recreate_inputs(self):
        with tempfile.TemporaryDirectory() as work:
            subprocess.run([sys.executable, str(DEMO / "generate_example.py"), "--output", work],
                           cwd=work, check=True)
            source = DEMO / "example_data"
            pd.testing.assert_frame_equal(pd.read_csv(source / "concepts.csv"),
                                          pd.read_csv(Path(work) / "concepts.csv"))
            for name in ("activations.npy", "relevance.npy"):
                np.testing.assert_allclose(np.load(source / name), np.load(Path(work) / name),
                                           rtol=1e-6, atol=1e-6)

    def test_run_from_another_directory(self):
        with tempfile.TemporaryDirectory() as work:
            subprocess.run([sys.executable, str(DEMO / "run_demo.py"), "--check", "--output", work],
                           cwd=work, check=True)
            for filename in ("explanation.png", "rcf.png"):
                self.assertTrue((Path(work) / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            summary = pd.read_csv(Path(work) / "rcf_scores.csv", index_col="case_id")
            detail = pd.read_csv(Path(work) / "rcf_evidence.csv")
            self.assertEqual(len(pd.read_csv(Path(work) / "concept_scores.csv")), 4)
            self.assertEqual(summary.y_pred.tolist(), [1, 0, 1, 1, 1])
            np.testing.assert_allclose(summary.rcf, [0, 0, 0, 0, 0.382548], atol=1e-4)
            self.assertEqual(detail.loc[detail.conflict, "concept"].tolist(), ["round shape"])
            np.testing.assert_allclose(detail.groupby("case_id").rcf_contribution.sum().loc[summary.index],
                                       summary.rcf)


if __name__ == "__main__":
    unittest.main()
