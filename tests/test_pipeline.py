"""Exercise the public CLI without external data or private modules."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
sys.path.insert(0, str(ROOT / "src"))
from clinical import breast_vocabulary
from CRysTal_profiling import aggregate_concept_scores, extract_posterior_description
from evaluation import evaluate_profiles
from rcf import reasoning_conflict


class PublicPipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def command(self, script, *args):
        env = dict(os.environ, PYTHONPATH=str(DEMO), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        result = subprocess.run([sys.executable, str(ROOT / "src" / script), *map(str, args)],
                                cwd=self.work, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_constant_and_rare_labels_are_never_prediction_candidates(self):
        table = pd.read_csv(DEMO / "example_data/concepts.csv")
        names = table.columns[2:].tolist()
        absent, fixed = "hypoechoic appearance", "anechoic appearance"
        table[absent] = 0
        table[fixed] = (table.split == "train").astype(int)
        rare = "isoechoic appearance"
        table[rare] = (table.split != "train").astype(int)
        table.loc[table.index[table.split == "train"][:9], rare] = 1
        # Keep one descriptor exactly at the training threshold.
        at_limit = "smooth margin"
        positive = table.index[(table.split == "train") & (table[at_limit] == 1)]
        table.loc[positive[10:], at_limit] = 0
        self.assertEqual(table.loc[table.split == "train", at_limit].sum(), 10)
        table.to_csv(self.work / "labels.csv", index=False)
        result = self.command("explain_neuron_hier.py", "--device", "cpu", "--run_both",
                              "--concepts-csv", "labels.csv", "--save-dir", "fit",
                              "--activations-npy", DEMO / "example_data/activations.npy")
        for name in (absent, fixed, rare):
            self.assertIn(name, result.stderr)
        path = self.work / "fit/group_reports_all.json"
        for report in json.loads(path.read_text()):
            self.assertEqual(report["concept_names"], names)
            self.assertEqual(len(report["concept_vector"]), len(names))
            self.assertEqual(len(report["within_group_vector"]), len(names))
            self.assertFalse({absent, fixed, rare} & set(report["forward_selection"]["concepts"]))
        for file in (self.work / "fit").glob("*.csv"):
            for name in (absent, fixed, rare):
                self.assertNotIn(name, file.read_text())

        # A zero placeholder would outrank every supported concept here.
        mapping = extract_posterior_description(path)
        scores = aggregate_concept_scores(-torch.ones(1, 3), mapping)
        self.assertEqual(scores.columns.tolist(), names)
        self.assertTrue((scores < 0).all().all())
        active, signs = breast_vocabulary(names)
        _, evidence = reasoning_conflict(scores, pd.Series([0]), active, signs)
        self.assertTrue(set(evidence.concept) <= set(names))

        # A filtered concept remains eligible as a positive reference label.
        labels = pd.DataFrame(0, index=[0], columns=names + [absent, fixed])
        labels[absent] = 1
        groups, signs = breast_vocabulary(labels.columns)
        metrics, decisions = evaluate_profiles(scores, labels, groups, signs)
        self.assertTrue(set(decisions.concept) <= set(names))
        self.assertEqual(metrics.loc["echo", "feature_n"], 1)
        self.assertEqual(metrics.loc["echo", "feature_agreement"], 0)

    def test_activation_extraction_before_fitting(self):
        self.command("CRysTal_profiling.py", "--provider", "generate_example:toy_provider",
                     "--mode", "activation", "--save-signals", "--sample-size", 2,
                     "--device", "cpu", "--target-layer", "neurons", "--out_dir", "signals")
        signals = np.load(self.work / "signals/activation.npy")
        np.testing.assert_array_equal(signals, np.load(DEMO / "example_data/activations.npy")[-4:-2])
        cases = pd.read_csv(self.work / "signals/cases.csv")
        self.assertEqual(cases.case_id.tolist(), ["example-01", "example-02"])

    @unittest.skipUnless(importlib.util.find_spec("zennit"), "Install full requirements for network LRP")
    def test_fitting_through_lrp_and_evaluation(self):
        labels = DEMO / "example_data/concepts.csv"
        self.command("explain_neuron_hier.py", "--device", "cpu", "--run_both",
                     "--concepts-csv", labels, "--activations-npy", DEMO / "example_data/activations.npy",
                     "--target-model", "toy", "--target-layer", "neurons", "--save-dir", "fit")
        path = self.work / "fit/group_reports_all.json"
        reports = json.loads(path.read_text())
        self.assertEqual([len(r["forward_selection"]["concepts"]) for r in reports], [4, 4, 3])
        self.assertTrue(all(len(r["concept_vector"]) == 11 for r in reports))
        self.command("CRysTal_profiling.py", "--provider", "generate_example:toy_provider",
                     "--label-path", path, "--device", "cpu", "--target-layer", "neurons",
                     "--batch-size", 3, "--out_dir", "profile")
        table = pd.read_csv(self.work / "profile/profile.csv").rename(columns={"image": "case_id"})
        pd.testing.assert_frame_equal(table, pd.read_csv(DEMO / "expected_results/concept_scores.csv"),
                                      check_exact=False, rtol=1e-4, atol=1e-4)
        self.command("evaluation.py", "--scores", "profile/profile.csv", "--labels", labels,
                     "--predictions", "profile/predictions.csv", "--output", "evaluation")
        pd.testing.assert_frame_equal(pd.read_csv(self.work / "evaluation/metrics.csv"),
                                      pd.read_csv(DEMO / "expected_results/metrics.csv"))
        rcf = pd.read_csv(self.work / "evaluation/rcf_scores.csv")
        np.testing.assert_array_equal(rcf.rcf, np.zeros(4))
        self.assertFalse((self.work / "evaluation/risk.csv").exists())
