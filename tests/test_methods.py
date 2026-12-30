"""Analytic checks independent of the demo's numeric snapshots."""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]
from clinical import breast_vocabulary, canonical_names
from evaluation import auc, evaluate_profiles
from greedy import forward_selection
from lrp import linear_lrp, layer_signals
from CRysTal_profiling import aggregate_concept_scores, collect_layer_signals, resolve_module
from generate_example import toy_provider
from explain_neuron_hier import load_alignment_arrays, parse_arguments


class ClinicalTest(unittest.TestCase):
    def test_full_table_and_legacy_spelling(self):
        groups, signs = breast_vocabulary()
        self.assertEqual({g: len(v) for g, v in groups.items()},
                         dict(margin=8, orientation=2, shape=4, echo=6, calcification=4, posterior=3))
        self.assertEqual({k for k, v in signs.items() if v == 0},
                         {"calcification (unspecified)", "anechoic appearance", "hypoechoic appearance",
                          "hyperechoic appearance", "isoechoic appearance"})
        self.assertEqual({k for k, v in signs.items() if v == -1},
                         {"well-defined margin", "smooth margin", "wider than tall shape", "oval shape",
                          "round shape", "regular shape", "homogeneous echo pattern", "no calcification",
                          "no posterior features", "posterior enhancement"})
        self.assertEqual(list(signs.values()).count(1), 12)
        self.assertEqual(canonical_names(["Calcification "]), ["calcification (unspecified)"])
        with self.assertRaises(ValueError):
            breast_vocabulary(["calcification", "Calcification (unspecified)"])

    def test_reference_eligibility_and_signed_winners(self):
        names = list("abn")
        labels = pd.DataFrame([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 0, 0]],
                              columns=names)
        scores = pd.DataFrame([[-2, -8, -3], [0, 1, 2], [1, 0, 2], [2, 2, 0], [1, 0, 0]],
                              columns=names)
        m, d = evaluate_profiles(scores, labels.iloc[::-1], {"g": names}, {"a": -1, "b": 1, "n": 0})
        self.assertEqual(d.concept.tolist(), ["a", "n", "n", "a", "a"])
        self.assertEqual(m.loc["micro", "feature_n"], 4)
        self.assertEqual(m.loc["micro", "tendency_n"], 2)
        self.assertAlmostEqual(m.loc["micro", "feature_agreement"], .75)
        self.assertAlmostEqual(m.loc["micro", "tendency_agreement"], .5)
        self.assertTrue(np.isnan(m.loc["micro", "mcc"]))
        self.assertEqual(m.loc["micro", "f1"], 0)
        self.assertEqual(m.loc["micro", "tendency_auc"], 1)

    def test_pooled_and_group_averages_and_fixed_reference(self):
        labels = pd.DataFrame({"a": [1, 0, 1], "b": [0, 1, 0], "c": [0, 1, 0], "d": [0, 0, 0]})
        scores = labels[["a", "b", "d"]]
        m, _ = evaluate_profiles(scores, labels, {"one": ["a", "b"], "two": ["c", "d"]},
                                 {"a": -1, "b": 1, "c": -1, "d": 1})
        self.assertEqual(m.loc["micro", "feature_agreement"], .75)
        self.assertEqual(m.loc["macro", "feature_agreement"], .5)
        self.assertAlmostEqual(m.loc["micro", "mcc"], 2 / np.sqrt(12))
        self.assertAlmostEqual(m.loc["micro", "f1"], 2 / 3)
        self.assertAlmostEqual(auc([0, 1], [1, 1]), .5)
        self.assertTrue(np.isnan(auc([1, 1], [1, 2])))

    def test_alignment_does_not_use_test_rows(self):
        path = ROOT / "demo/example_data"
        args = parse_arguments(["--concepts-csv", str(path / "concepts.csv"),
                                "--activations-npy", str(path / "activations.npy")])
        z, names, a, tr, va = load_alignment_arrays(args)
        self.assertEqual((z.shape, a.shape), ((108, 11), (108, 3)))
        self.assertFalse(set(tr.tolist()) & set(va.tolist()))
        self.assertEqual(len(names), 11)


class ForwardSelectionTest(unittest.TestCase):
    def test_signed_refit_and_tolerance(self):
        x = np.array([[1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0]], float)
        y = 3 - 2 * x[:, 0] + x[:, 1]
        result = forward_selection(x, y, x, y, [2, 1, 0])
        self.assertEqual(result["concepts"], [0, 1])
        np.testing.assert_allclose(result["weights"], [-2, 1])
        self.assertAlmostEqual(result["bias"], 3)
        self.assertAlmostEqual(result["val_corr"], 1)
        stopped = forward_selection(x, y, x, y, [0, 1], tolerance=.2)
        self.assertEqual(stopped["concepts"], [0])
        self.assertEqual(forward_selection(x, y, x, y, [2])["concepts"], [])


class RelevanceTest(unittest.TestCase):
    def test_binary_and_multiclass_signed_conservation(self):
        x = torch.tensor([[2., 1.], [1., 3.]])
        for num_classes in [1, 2]:
            head = nn.Linear(2, num_classes, bias=False)
            with torch.no_grad():
                head.weight.copy_(torch.tensor([[-1., 1.], [1., -1.]])[-num_classes:])
            pred, rel = linear_lrp(x, head)
            self.assertEqual(pred.tolist(), [1, 0])
            torch.testing.assert_close(rel, torch.tensor([[2., -1.], [-1., 3.]]))
            torch.testing.assert_close(rel.sum(1), torch.tensor([1., 2.]))

    def test_invalid_layer_or_neuron_indices(self):
        model = nn.Sequential(nn.Identity())
        self.assertIs(resolve_module(model, "0"), model[0])
        with self.assertRaises(ValueError):
            layer_signals(model, nn.Identity(), torch.ones(2, 3), mode="activation")
        self.assertTrue(model.training)
        with self.assertRaises(ValueError):
            aggregate_concept_scores(torch.ones(2, 1), pd.DataFrame(
                {"unit": [-1], "description": ["x"], "posterior": [1.]}))

    @unittest.skipUnless(importlib.util.find_spec("zennit"), "Install full requirements for network LRP")
    def test_network_lrp_both_classes_and_last_short_batch(self):
        model, data, _ = toy_provider()
        predicted, relevance = collect_layer_signals(model, data, model.neurons, batch_size=3)
        exact_pred, expected = linear_lrp(data.tensors[0], model.head)
        torch.testing.assert_close(predicted, exact_pred)
        torch.testing.assert_close(relevance, expected, rtol=1e-4, atol=1e-5)
        self.assertFalse(model.neurons._forward_hooks)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    @unittest.skipUnless(importlib.util.find_spec("zennit"), "Install full requirements for network LRP")
    def test_conv_channel_sum_and_class_target(self):
        model = nn.Sequential(nn.Conv2d(2, 2, 1, bias=False), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                              nn.Flatten(), nn.Linear(2, 2, bias=False))
        with torch.no_grad():
            model[0].weight.copy_(torch.eye(2)[:, :, None, None])
            model[-1].weight.copy_(torch.tensor([[1., -1.], [-1., 1.]]))
        x = torch.tensor([[3., 1.], [1., 3.]])[:, :, None, None].expand(-1, -1, 2, 2)
        pred, rel = layer_signals(model, model[1], x)
        self.assertEqual(pred.tolist(), [0, 1])
        torch.testing.assert_close(rel, torch.tensor([[3., -1.], [-1., 3.]]), atol=1e-5, rtol=1e-5)
        self.assertTrue(model.training)


class NeuronQualityTest(unittest.TestCase):
    def test_quality_and_masking(self):
        from neuron_metrics import neuron_quality
        labels = pd.DataFrame({"a": [0, 1, 0], "b": [1, 0, 1], "c": [0, 0, 0]})
        w = pd.DataFrame([[1., 0., 0.], [0., 0., 0.]], index=[2, 3], columns=list("abc"))
        response = pd.DataFrame({2: [1., 0., 1.], 3: [0., 0., 0.]})
        out = neuron_quality(labels, response, w, {"x": ["a", "b"], "y": ["c"]},
                             {"a": 1, "b": -1, "c": 0}, within_group_weights=w)
        np.testing.assert_allclose(out.loc[2], [1, 1, .5, .5, 1])
        self.assertTrue(np.isnan(out.loc[3, "alignment"]))
        self.assertEqual(out.loc[3, "sparsity"], 0)

    def test_diversity_uses_full_prefusion_weights_including_tail_only_groups(self):
        from neuron_metrics import neuron_quality
        names = list("abcdefghijk")
        groups = {i: names[i*2:i*2+2] for i in range(6)}
        signs = dict.fromkeys(names, 0)
        labels = pd.DataFrame(np.eye(11), columns=names)
        responses = pd.DataFrame({0: np.arange(11)})
        fused = pd.DataFrame([[1.] + [0.] * 10], columns=names)
        raw = pd.DataFrame([[1.] * 10 + [.2]], columns=names)
        params = (labels, responses, fused, groups, signs)
        self.assertTrue(np.isnan(neuron_quality(*params).loc[0, "diversity"]))
        scores = neuron_quality(*params, within_group_weights=raw[sorted(names, reverse=True)])
        self.assertAlmostEqual(scores.loc[0, "coverage"], 1 / 6)
        self.assertAlmostEqual(scores.loc[0, "diversity"], .7 * 5 / 6 + .3)
        # A large negative term counts toward Top-10, but contributes no positive mass.
        raw.loc[0, "k"] = -3.
        scores = neuron_quality(*params, within_group_weights=raw)
        self.assertAlmostEqual(scores.loc[0, "diversity"], .7 + .3 * 5 / 6)

    def test_diversity_survives_zero_fusion_and_display_truncation(self):
        from unittest.mock import patch
        from explain_neuron_hier import explain_group_only
        names = list("abcdefg")
        groups = {"x": list(range(6)), "y": [6]}
        wg = {"x": torch.tensor([-6., -5., -4., -3., -2., .2]), "y": torch.tensor([1.])}
        fit = (list(groups), wg, {}, [], np.array([0., 1.]), 0., 0., dict.fromkeys(groups, 0.))
        with patch("explain_neuron_hier.fit_groups_and_meta", return_value=fit):
            result = explain_group_only(0, 0, None, None, None, None, names, groups, parse_arguments([]))
        report = result["report"]
        self.assertEqual(len(report["per_group_top"]["x"]), 5)
        self.assertAlmostEqual(report["within_group_vector"][5], .2)
        self.assertEqual(report["concept_vector"], [0.] * 6 + [1.])
        self.assertAlmostEqual(report["diversity"], 1.)

    def test_reliability_and_negative_weight_ranking(self):
        from neuron_metrics import topk_reliability
        runs = [pd.DataFrame([row], columns=list("abc")) for row in ((-2, 1, 0), (2, 0, 1))]
        result = topk_reliability(runs, {"x": ["a", "b"], "y": ["c"]}, [("a", "b")], k=2)
        np.testing.assert_allclose(result.iloc[0], [1 / 3, .25, .5])
