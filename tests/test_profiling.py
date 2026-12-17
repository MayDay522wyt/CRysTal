"""CPU checks using synthetic coefficients and signal caches, without project adapters."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
adapters = {k: ModuleType(k) for k in ("data_utils", "linear_explanation", "utils", "stat_collect_util")}
adapters["stat_collect_util"].CustomFeatureVisualization = Mock()
with patch.dict(sys.modules, adapters):
    import explain_neuron_hier as fit
    import CRysTal_profiling as profile


class FusionTest(unittest.TestCase):
    def test_l1_shrinks_only_within_group_coefficients(self):
        # For a centered unit-variance predictor, the stage-one optimum is
        # w = 1 - l1/2. Unpenalized fusion recovers the inverse scale.
        x = torch.tensor([[-1.], [1.]]).repeat(8, 1)
        for penalty in (0., 1.):
            with self.subTest(l1=penalty):
                result = fit.fit_groups_and_meta(
                    0, x, x, torch.arange(8), torch.arange(8, 16),
                    {"group": [0]}, "cpu", l1=penalty,
                )
                w = result[1]["group"].item()
                alpha = result[4][0]
                self.assertAlmostEqual(w, 1. - penalty / 2, delta=0.002)
                self.assertAlmostEqual(alpha * w, 1., delta=0.002)

    def test_signed_group_still_has_nonnegative_fusion(self):
        # Opposite slopes on the two splits would favor a negative alpha.
        x = torch.tensor([[-1.], [1.]]).repeat(8, 1)
        y = x.clone()
        y[:8] *= -1
        result = fit.fit_groups_and_meta(
            0, x, y, torch.arange(8), torch.arange(8, 16),
            {"group": [0]}, "cpu", allow_negative=True,
        )
        self.assertLess(result[1]["group"].item(), 0.)
        self.assertGreaterEqual(result[4][0], 0.)


class ProfileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "group_reports_all.json"

    def test_full_mapping_round_trip(self):
        # Interleaved columns, one group wider than five, and a signed tail.
        names = ["z", "other", "c", "d", "e", "f", "g", "pair.sum"]
        groups = {"a": [0, 2, 3, 4, 5, 6, 7], "b": [1]}
        raw = {"a": torch.tensor([1., 2., 3., 4., 5., -0.25, 0.]), "b": torch.tensor([6.])}
        response = (list(groups), raw, {}, [], np.array([2., -1.]), 7., 0., {"a": 0., "b": 0.})
        opts = SimpleNamespace(device="cpu", l1=0.001, steps=1, allow_negative=True,
                               disable_meta=False, max_length=2, run_both=False)
        with patch.object(fit, "fit_groups_and_meta", return_value=response):
            result = fit.explain_group_only(0, 42, None, None, None, None, names, groups, opts)
        self.assertEqual(result["concepts"], [5, 4])
        self.assertEqual(len(result["report"]["per_group_top"]["a"]), 5)
        fit._flush_buffers([], [], [result["report"]], None, None, self.path, opts)
        table = profile.extract_posterior_description(self.path)
        self.assertEqual(table.description.tolist(), names)
        self.assertEqual(table.unit.unique().tolist(), [42])
        self.assertEqual(table.posterior.tolist(), [2., -6., 4., 6., 8., 10., -0.5, 0.])
        absolute = profile.extract_posterior_description(self.path, json_rule="absprod")
        np.testing.assert_allclose(absolute.posterior, table.posterior.abs())
        self.assertEqual(len(profile.extract_posterior_description(self.path, top_n=2)), 2)

    def test_csv_defaults_preserve_every_coefficient(self):
        csv_path = self.path.with_suffix(".csv")
        values = [1., -2., 0., 3., 5., 0.125]
        pd.DataFrame({"unit": 0, "description": list("abcdef"), "similarity": values}).to_csv(
            csv_path, index=False
        )
        table = profile.extract_posterior_description(csv_path)
        self.assertEqual(table.posterior.tolist(), values)

    def test_legacy_and_invalid_vectors(self):
        old = {"neuron": 0, "group_alpha": {"g": 3.},
               "per_group_top": {"g": [{"concept": "c", "w_in_group": -2.}]}}
        self.path.write_text(json.dumps([old]))
        with self.assertWarnsRegex(UserWarning, "Legacy"):
            self.assertEqual(profile.extract_posterior_description(self.path).posterior.tolist(), [-6.])
        old.update(concept_names=["c"], concept_vector=[])
        self.path.write_text(json.dumps([old]))
        with self.assertRaisesRegex(ValueError, "neuron 0"):
            profile.extract_posterior_description(self.path)

    def test_case_signal_and_order(self):
        # Values are stored in reverse sample order. The two modes must differ.
        def cache(values):
            return {"data": torch.tensor([[1, 1], [0, 0]]),
                    "relevance": torch.tensor(values, dtype=torch.float32),
                    "receptive_field": torch.zeros(2, 2)}
        mapping = [{"neuron": i, "concept_names": ["x", "y"], "concept_vector": vector}
                   for i, vector in enumerate([[2., 1.], [3., 0.]])]
        self.path.write_text(json.dumps(mapping))
        fv = Mock()
        fv.RelMax.load_processed_data.return_value = cache([[1, -2], [-1, 2]])
        fv.ActMax.load_processed_data.return_value = cache([[1, 1], [2, 2]])
        data = Mock()
        data.get_target_model.return_value = (torch.nn.Linear(1, 2), None, None)
        data.get_data.return_value = [(torch.zeros(1), 0)] * 2
        for mode, expected in [(None, [[4, -1], [-4, 1]]), ("activation", [[10, 2], [5, 1]])]:
            out = self.path.parent / str(mode)
            argv = ["profile", "--device", "cpu", "--label-path", str(self.path), "--out_dir", str(out)]
            if mode:
                argv.extend(["--mode", mode])
            with patch.object(sys, "argv", argv), patch.object(profile, "data_utils", data), \
                    patch.object(profile, "CustomFeatureVisualization", return_value=fv), \
                    patch.object(profile, "get_predicted_targets", return_value=[0, 1]):
                args = profile.parse_args()
                profile.main(args)
            self.assertEqual(json.loads((out / "args.json").read_text())["mode"], mode or "relevance")
            scores = pd.read_csv(out / "profile.csv")
            np.testing.assert_allclose(scores[["x", "y"]], expected)
        fv.RelMax.load_processed_data.assert_called_once()
        fv.ActMax.load_processed_data.assert_called_once()


if __name__ == "__main__":
    unittest.main()
