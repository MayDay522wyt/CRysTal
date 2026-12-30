"""Exercise the bundled CPU demo without local experiment data."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch


DEMO = Path(__file__).resolve().parents[1] / "demo"
sys.path[:0] = [str(DEMO.parent / "src"), str(DEMO)]
import run_demo
from explain_neuron_hier import explain_group_then_greedy, parse_arguments
from rcf import RCF_EPSILON, reasoning_conflict


STRICT = dict(atol=1e-15, rtol=1e-13)


class GreedySelectionTest(unittest.TestCase):
    def test_tied_predictors_use_unscaled_strength(self):
        # Column 1 is stronger. Both columns have the same validation correlation.
        x = torch.tensor([[0., 0.], [1., 1.], [0., 0.], [1., 1.]]).repeat(2, 1)
        y = 2 * x[:, :1] + 3
        opts = parse_arguments(["--device", "cpu"])
        self.assertEqual((opts.preselect_topk, opts.preselect_threshold), (2, 0.))
        for alpha in ([0.05, 0.95], [0.95, 0.05]):
            for threshold in (0., 0.6):
                with self.subTest(alpha=alpha, threshold=threshold):
                    opts.preselect_threshold = threshold
                    internals = dict(group_names=["strong", "weak"], alpha=alpha,
                                     Wg={"strong": torch.tensor([.8]), "weak": torch.tensor([.5])})
                    result = explain_group_then_greedy(
                        0, 0, x, y, torch.arange(4), torch.arange(4, 8),
                        ["weak", "strong"], {"strong": [1], "weak": [0]}, opts, internals)
                    self.assertIsNotNone(result)
                    self.assertEqual(result["concepts"], [1])
                    self.assertAlmostEqual(result["bias"], 3.)
                    self.assertAlmostEqual(result["val_corr"], 1.)


class ReasoningConflictTest(unittest.TestCase):
    def test_signed_selection_magnitude_weights_and_neutral_evidence(self):
        # The largest signed score in the first group is -2, even though |-9| is larger.
        scores = pd.DataFrame([[-9., -2., 3., 5.]] * 2, index=["a", "b"], columns=list("wxyz"))
        pred = pd.Series({"b": 0, "a": 1})  # Predictions must align by case ID.
        groups = {"g1": ["w", "x"], "g2": ["y"], "g3": ["z"]}
        tendencies = {"w": 1, "x": -1, "y": 1, "z": 0}
        summary, evidence = reasoning_conflict(scores, pred, groups, tendencies)
        self.assertEqual(evidence.concept.tolist(), ["x", "y", "z"] * 2)
        den = 10 + RCF_EPSILON
        np.testing.assert_array_equal(summary.total_weight, [10., 10.])
        np.testing.assert_array_equal(summary.conflict_weight, [2., 3.])
        np.testing.assert_allclose(summary.rcf, np.array([2., 3.]) / den, **STRICT)
        np.testing.assert_allclose(evidence.normalized_abs_weight, np.array([2, 3, 5] * 2) / den, **STRICT)
        np.testing.assert_allclose(evidence.rcf_contribution, np.array([2, 0, 0, 0, 3, 0]) / den, **STRICT)

    def test_ties_zero_evidence_and_full_conflict(self):
        self.assertEqual(RCF_EPSILON, 1e-6)
        amounts = [0., 1., RCF_EPSILON]
        scores = pd.DataFrame({"a": amounts, "b": amounts})
        summary, detail = reasoning_conflict(scores, pd.Series([0, 0, 0]),
                                             {"g": ["b", "a"]}, {"a": -1, "b": 1})
        self.assertEqual(detail.concept.tolist(), ["b"] * 3)
        expected = [0., 1. / (1. + RCF_EPSILON), .5]
        np.testing.assert_array_equal(summary.total_weight, amounts)
        np.testing.assert_array_equal(summary.conflict_weight, amounts)
        np.testing.assert_allclose(summary.rcf, expected, **STRICT)
        np.testing.assert_allclose(detail.normalized_abs_weight, expected, **STRICT)
        np.testing.assert_allclose(detail.rcf_contribution, expected, **STRICT)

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
    def test_demo_uses_default_limit_and_full_vectors(self):
        self.assertEqual(parse_arguments(["--device", "cpu"]).max_length, 10)
        with tempfile.TemporaryDirectory() as work, patch.object(
                sys, "argv", ["run_demo.py", "--output", work]), patch.object(
                run_demo, "explain_group_then_greedy", wraps=run_demo.explain_group_then_greedy) as select:
            run_demo.main()
            self.assertEqual([call.args[8].max_length for call in select.call_args_list], [10] * 3)
            reports = json.loads((Path(work) / run_demo.MAPPING).read_text())
            self.assertEqual(len(reports), 3)
            for report in reports:
                self.assertEqual(len(report["concept_names"]), 11)
                self.assertEqual(len(report["concept_vector"]), 11)
                self.assertEqual(len(report["within_group_vector"]), 11)
                self.assertAlmostEqual(report["diversity"], 1.)
                for group, cols in select.call_args_list[report["neuron"]].args[7].items():
                    raw = np.array(report["within_group_vector"])[cols]
                    fused = np.array(report["concept_vector"])[cols]
                    np.testing.assert_allclose(fused, raw * report["group_alpha"][group], **STRICT)
            greedy = pd.read_csv(Path(work) / run_demo.GREEDY)
            self.assertEqual(greedy.groupby("neuron").size().tolist(), [4, 4, 3])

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
            np.testing.assert_array_equal(summary.rcf.iloc[:4], np.zeros(4))
            self.assertAlmostEqual(summary.rcf.iloc[4], .3825, places=4)
            self.assertEqual(detail.loc[detail.conflict, "concept"].tolist(), ["round shape"])
            for case_id, row in summary.iterrows():
                group = detail[detail.case_id == case_id]
                total = group.signed_score.abs().sum()
                conflict = group.loc[group.conflict, "signed_score"].abs().sum()
                np.testing.assert_allclose([row.total_weight, row.conflict_weight],
                                           [total, conflict], **STRICT)
                expected = conflict / (total + RCF_EPSILON)
                np.testing.assert_allclose([group.rcf_contribution.sum(), row.rcf],
                                           [expected, expected], **STRICT)


if __name__ == "__main__":
    unittest.main()
