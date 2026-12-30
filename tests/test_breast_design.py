"""Regression checks for the design used by the label CLI and the demo."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from explain_neuron_hier import load_concepts_and_targets, parse_arguments, prepare_concept_design
from hier_utils import apply_pair_sum_diff_transform


class BreastDesignTest(unittest.TestCase):
    def test_adapter_support_threshold_uses_training_rows(self):
        x = torch.ones(14, 2)
        x[:2, 0] = 0
        x[:3, 1] = 0  # Nine positives on train, eleven with fusion included.
        adapter = Mock()
        adapter.get_onehot_labels.return_value = (x, ["oval shape", "round shape"])
        adapter.get_target_acts.return_value = torch.zeros(14, 1)
        with patch.dict(sys.modules, linear_explanation=adapter):
            z, names, _ = load_concepts_and_targets(parse_arguments(["--device", "cpu"]),
                                                    torch.arange(12))
        self.assertEqual(names, ["oval shape"])
        torch.testing.assert_close(z, x[:, :1])

    def test_label_support_boundary_uses_only_training_rows(self):
        x = torch.ones(16, 2)
        x[:2, 0] = 0
        x[:3, 1] = 0
        names = ["oval shape", "round shape"]
        with self.assertWarnsRegex(UserWarning, "round shape"):
            result, labels, groups = prepare_concept_design(x, names, parse_arguments([]), torch.arange(12))
        self.assertEqual(labels, ["oval shape"])
        self.assertEqual(groups, {"shape": [0]})
        torch.testing.assert_close(result, x[:, :1])
        with self.assertRaisesRegex(ValueError, "at least 10 positives"):
            prepare_concept_design(x[:, 1:], names[1:], parse_arguments([]), torch.arange(12))

    def test_only_training_variation_determines_the_design(self):
        names = ["hypoechoic appearance", "oval shape", "no calcification", "round shape"]
        # The fusion rows vary in the two columns that are constant on train.
        x = torch.tensor([[1., 0., 0., 0.], [0., 0., 1., 1.],
                          [0., 0., 1., 0.], [0., 1., 1., 0.]])
        x = x.repeat(10, 1)
        train = torch.arange(1, len(x), 2)
        with self.assertWarnsRegex(UserWarning, "hypoechoic appearance, no calcification"):
            result, labels, groups = prepare_concept_design(x, names, parse_arguments([]), train)
        self.assertEqual(labels, ["oval shape", "round shape"])
        self.assertEqual(groups, {"shape": [0, 1]})
        torch.testing.assert_close(result, x[:, [1, 3]])

    def test_no_training_signal_fails_before_fitting(self):
        x = torch.tensor([[0., 1.], [0., 1.], [1., 0.]])
        with self.assertRaisesRegex(ValueError, "No concepts vary on the training split"):
            prepare_concept_design(x, ["oval shape", "round shape"], parse_arguments([]),
                                   torch.tensor([0, 1]))

    def test_pair_eligibility_uses_training_rows_only(self):
        args = parse_arguments(["--exclusive_pairs", str(ROOT / "configs/exclusive_pairs/breast.json")])
        names = ["taller than wide shape", "wider than tall shape"]
        # Only the held-out row distinguishes sum from absolute difference.
        x = torch.cat([torch.eye(2).repeat(10, 1), torch.zeros(1, 2), torch.ones(1, 2)])
        with self.assertWarnsRegex(UserWarning, "Skipping pair"):
            result, labels, groups = prepare_concept_design(x, names, args, torch.arange(21))
        self.assertEqual(groups, {"orientation": [0, 1]})
        self.assertEqual(labels, names)
        torch.testing.assert_close(result, x)

    def test_labels_use_six_groups_without_pair_features(self):
        args = parse_arguments([])
        self.assertIsNone(args.exclusive_pairs)
        mapping = json.loads(Path(args.group_mapping).read_text())
        names = list(mapping)
        x = torch.eye(len(names)).repeat(10, 1)
        design, labels, groups = prepare_concept_design(x, names, args)
        self.assertIs(design, x)
        self.assertEqual(labels, names)
        self.assertEqual(set(groups), {"shape", "margin", "orientation", "echo",
                                      "posterior", "calcification"})
        self.assertEqual({names[i] for i in groups["echo"]}, {
            "anechoic appearance", "hypoechoic appearance", "hyperechoic appearance",
            "isoechoic appearance", "heterogeneous echo pattern", "homogeneous echo pattern",
        })

    def test_unknown_breast_label_cannot_create_a_seventh_group(self):
        for label in ["cystic component", "echo:unknown"]:
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, label):
                prepare_concept_design(torch.ones(2, 1), [label], parse_arguments([]))

    def test_pair_configuration_uses_distinct_members_of_one_group(self):
        mapping = json.loads(Path(parse_arguments([]).group_mapping).read_text())
        pairs = json.loads((ROOT / "configs/exclusive_pairs/breast.json").read_text())
        for group, entries in pairs.items():
            for a, b in entries:
                self.assertNotEqual(a, b)
                self.assertEqual(mapping[a], group)
                self.assertEqual(mapping[b], group)

    def test_reject_self_pairs_even_if_filtered_out(self):
        x = torch.tensor([[0.], [1.]])
        for name in ["heterogeneous echo pattern", "absent"]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Self-pair"):
                apply_pair_sum_diff_transform(x, ["heterogeneous echo pattern"],
                                              {"echo": [[name, name]]})
        with self.assertRaisesRegex(ValueError, "column"):
            apply_pair_sum_diff_transform(x, ["a"], {"g": [["a", "b"]]}, {"a": 0, "b": 0})

    def test_skip_degenerate_pair_outputs(self):
        for x in [torch.eye(2), torch.tensor([[1., 0.], [0., 0.], [0., 1.]])]:
            with self.assertWarnsRegex(UserWarning, "Skipping pair"):
                result, names, meta = apply_pair_sum_diff_transform(
                    x, ["a", "b"], {"g": [["a", "b"]]})
            self.assertIs(result, x)
            self.assertEqual(names, ["a", "b"])
            self.assertEqual(meta, {})

    def test_explicit_pairs_and_filtered_members(self):
        args = parse_arguments(["--mode", "siglip", "--exclusive_pairs",
                                str(ROOT / "configs/exclusive_pairs/breast.json")])
        names = ["taller than wide shape", "wider than tall shape"]
        x = torch.tensor([[.25, .50], [.75, .25], [.25, .25]])
        result, labels, groups = prepare_concept_design(x, names, args)
        self.assertEqual(groups, {"orientation": [0, 1, 2, 3]})
        self.assertEqual(labels[:2], names)
        torch.testing.assert_close(result[:, 2:], torch.tensor([[.75, .25], [1., .5], [.5, 0.]]))
        result, labels, groups = prepare_concept_design(x[:, :1], names[:1], args)
        self.assertEqual(groups, {"orientation": [0]})
        self.assertEqual(labels, names[:1])
        torch.testing.assert_close(result, x[:, :1])


if __name__ == "__main__":
    unittest.main()
