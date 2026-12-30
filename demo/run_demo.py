"""Fit CRysTal, profile four synthetic cases and demonstrate Reasoning Conflict on CPU."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(HERE)]
from explain_neuron_hier import (explain_group_only, explain_group_then_greedy,
                                 parse_arguments, prepare_concept_design)
from clinical import breast_vocabulary
from evaluation import evaluate_profiles
from lrp import linear_lrp
from CRysTal_profiling import aggregate_concept_scores, extract_posterior_description
from generate_example import toy_classifier, toy_head
from plot_rcf import rcf_figure
from rcf import RCF_EPSILON, reasoning_conflict

INPUTS = HERE / "example_data"
EXPECTED = HERE / "expected_results"
MAPPING = "neuron_concept_mapping.json"
SCORES = "concept_scores.csv"
PLOT = "explanation.png"
RCF_SCORES = "rcf_scores.csv"
RCF_EVIDENCE = "rcf_evidence.csv"
RCF_PLOT = "rcf.png"
GREEDY = "greedy.csv"
METRICS = "metrics.csv"


def load_inputs():
    table = pd.read_csv(INPUTS / "concepts.csv")
    activations = np.load(INPUTS / "activations.npy", allow_pickle=False)
    relevance = np.load(INPUTS / "relevance.npy", allow_pickle=False)
    features = table.drop(columns=["case_id", "split"])
    if activations.shape != relevance.shape or activations.shape != (len(table), 3):
        raise ValueError("Expected matching samples by three neurons in both arrays.")
    if not np.isfinite(activations).all() or not np.isfinite(relevance).all():
        raise ValueError("Non-finite neuron signals.")
    if not table.case_id.is_unique or table.split.value_counts().to_dict() != {
        "train": 72, "fusion": 36, "test": 4
    }:
        raise ValueError("Unexpected case IDs or split sizes.")
    references, _ = breast_vocabulary(features.columns)
    if not features.isin([0, 1]).all().all() or any(
        not features[cols].sum(axis=1).eq(1).all() for cols in references.values()
    ):
        raise ValueError("Expected one active concept per group.")
    x = torch.tensor(features.to_numpy(), dtype=torch.float32)
    train = torch.from_numpy(np.flatnonzero(table.split == "train"))
    x, names, groups = prepare_concept_design(x, features.columns.tolist(), parse_arguments([]), train)
    return table, x, torch.from_numpy(activations), relevance, names, groups, train


def plot_case(case_id, scores, path):
    ordered = scores.sort_values(ascending=False)
    values = ordered.to_numpy()
    span = max(abs(values))
    colors = ["#08796F" if v >= 0 else "#B84B29" for v in values]
    fig, ax = plt.subplots(figsize=(9.0, 6.25))
    fig.subplots_adjust(left=0.34, right=0.96, bottom=0.12, top=0.80)
    fig.text(0.05, 0.92, "Signed concept scores", fontsize=19, weight="bold", color="#182F43")
    fig.text(0.05, 0.858, f"CRysTal   /   Synthetic {case_id}   /   3 neurons, 11 concepts",
             fontsize=11, color="#516577")
    ax.barh(ordered.index, values, height=0.57, color=colors)
    ax.invert_yaxis()
    ax.axvline(0, color="#667887", lw=0.9)
    ax.set_xlim(min(0, values.min()) - span * 0.18, span * 1.18)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E3E9EB", linewidth=0.8)
    ax.tick_params(length=0, labelsize=10, colors="#263E51")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, value in enumerate(values):
        sign = 1 if value >= 0 else -1
        ax.text(value + sign * 0.023 * span, i, f"{value:+.3f}", va="center",
                ha="left" if sign > 0 else "right", fontsize=10, color=colors[i])
    ax.set_xlabel("Relevance-weighted score", labelpad=9, color="#516577")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def run_rcf(output, scores, activations, relevance, groups, mapping):
    # Keep the four original profiles intact. Add one paired demonstration
    # after fitting, with neuron 0 silenced only in a copy of example-03.
    original = "example-03"
    modified = original + "-n0-off"
    predictions, expected_relevance = toy_classifier(activations)
    np.testing.assert_allclose(relevance, expected_relevance, atol=1e-6, rtol=1e-6)
    changed = activations[[scores.index.get_loc(original)]].copy()
    changed[0, 0] = 0
    changed_pred, changed_relevance = linear_lrp(torch.from_numpy(changed), toy_head())
    extra = aggregate_concept_scores(changed_relevance, mapping)
    extra.index = pd.Index([modified], name="case_id")
    profiles = pd.concat([scores, extra])
    pred = pd.Series(np.concatenate([predictions, changed_pred]), index=profiles.index)
    _, tendencies = breast_vocabulary(scores.columns)
    if tendencies != json.loads((INPUTS / "tendencies.json").read_text()):
        raise ValueError("Demo tendencies differ from the breast vocabulary.")
    summary, evidence = reasoning_conflict(profiles, pred, groups, tendencies)
    summary.to_csv(output / RCF_SCORES)
    evidence.to_csv(output / RCF_EVIDENCE, index=False)
    fig = rcf_figure(summary, evidence, original, modified)
    fig.savefig(output / RCF_PLOT, dpi=150, facecolor="white")
    plt.close(fig)
    print("Reasoning Conflict | synthetic predictions | n0-off is a paired intervention")
    for case_id, row in summary.iterrows():
        opposed = evidence.loc[(evidence.case_id == case_id) & evidence.conflict, "concept"]
        print(f"{case_id:<20} {row.prediction:<10} RCF {row.rcf:.2%}   "
              f"opposing concepts: {', '.join(opposed) or 'none'}")


def check_results(output):
    actual = json.loads((output / MAPPING).read_text())
    expected = json.loads((EXPECTED / MAPPING).read_text())
    if len(actual) != len(expected):
        raise ValueError("Neuron count changed.")
    tolerance = dict(atol=1e-4, rtol=1e-4)
    for row, ref in zip(actual, expected):
        if row["neuron"] != ref["neuron"] or row["concept_names"] != ref["concept_names"]:
            raise ValueError("Neuron or concept order changed.")
        for field in ("concept_vector", "within_group_vector"):
            np.testing.assert_allclose(row[field], ref[field], **tolerance)
        np.testing.assert_allclose(row["diversity"], ref["diversity"], rtol=0, atol=1e-12)
        for group, weight in ref["group_alpha"].items():
            np.testing.assert_allclose(row["group_alpha"][group], weight, **tolerance)
        for field in ("response_intercept", "fusion_bias", "validation_correlation"):
            np.testing.assert_allclose(row[field], ref[field], **tolerance)
    for filename in (SCORES, RCF_SCORES, RCF_EVIDENCE, GREEDY, METRICS):
        pd.testing.assert_frame_equal(pd.read_csv(output / filename), pd.read_csv(EXPECTED / filename),
                                      check_exact=False, **tolerance)
    # Cross-environment fit tolerances are too large to detect a missing epsilon.
    # Check each set of CSVs against its own signed scores at float64 precision.
    for folder in (output, EXPECTED):
        summary = pd.read_csv(folder / RCF_SCORES, index_col="case_id", float_precision="round_trip")
        detail = pd.read_csv(folder / RCF_EVIDENCE, float_precision="round_trip")
        denominator = summary.total_weight + RCF_EPSILON
        weights = detail.signed_score.abs() / detail.case_id.map(denominator)
        contributions = weights.where(detail.conflict, 0.)
        strict = dict(atol=1e-15, rtol=1e-13)
        np.testing.assert_allclose(detail.normalized_abs_weight, weights, **strict)
        np.testing.assert_allclose(detail.rcf_contribution, contributions, **strict)
        np.testing.assert_allclose(summary.rcf, summary.conflict_weight / denominator, **strict)
        np.testing.assert_allclose(summary.rcf, contributions.groupby(detail.case_id).sum().loc[summary.index],
                                   **strict)
    print("PASS: full mappings, Diversity, greedy selection, scores, metrics and RCF match the reference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--check", action="store_true", help="Compare against the bundled numeric results.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output in (EXPECTED.resolve(), INPUTS.resolve()):
        parser.error("Choose a separate directory for generated results.")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    table, x, activations, relevance, names, groups, train = load_inputs()
    fusion = torch.from_numpy(np.flatnonzero(table.split == "fusion"))
    test = np.flatnonzero(table.split == "test")
    opts = parse_arguments(["--device", "cpu"])
    print(f"CPU | {len(train)} train | {len(fusion)} fusion | {len(test)} test")
    reports, greedy_rows = [], []
    for i in range(activations.shape[1]):
        inputs = (i, i, x, activations, train, fusion, names, groups, opts)
        full = explain_group_only(*inputs)
        reports.append(full["report"])
        print(f"Neuron {i} | Diversity {full['report']['diversity']:.3f}")
        greedy = explain_group_then_greedy(*inputs, full["internals"])
        if greedy:
            for rank, (col, weight, corr) in enumerate(zip(
                    greedy["concepts"], greedy["weights"], greedy["path"]), start=1):
                greedy_rows.append(dict(neuron=i, step=rank, concept=names[col],
                                        final_weight=weight, step_validation_r=corr))
    pd.DataFrame(greedy_rows).to_csv(output / GREEDY, index=False)
    mapping_path = output / MAPPING
    mapping_path.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    mapping = extract_posterior_description(mapping_path)
    # Compute the signed contributions, then independently check the frozen fixture.
    _, computed = linear_lrp(activations[test], toy_head())
    np.testing.assert_allclose(computed.numpy(), relevance[test], rtol=1e-6, atol=1e-6)
    scores = aggregate_concept_scores(computed, mapping)
    # Independently verify the JSON round trip, including the sixth margin concept.
    weights = np.array([row["concept_vector"] for row in reports])
    np.testing.assert_allclose(scores[names], relevance[test] @ weights, atol=1e-6, rtol=1e-6)
    ids = table.case_id.to_numpy()[test]
    scores.index = pd.Index(ids, name="case_id")
    scores.to_csv(output / SCORES)
    plot_case("example-04", scores.loc["example-04"], output / PLOT)
    print("Highest scoring concept per case")
    for case_id, row in scores.iterrows():
        print(f"{case_id}   {row.idxmax():<30} {row.max():+.3f}")
    group_names = {g: [names[i] for i in cols] for g, cols in groups.items()}
    references = table.set_index("case_id").loc[ids].drop(columns="split")
    reference_groups, tendencies = breast_vocabulary(references.columns)
    metrics, _ = evaluate_profiles(scores, references, reference_groups, tendencies)
    metrics.to_csv(output / METRICS)
    print(metrics.loc[["micro", "macro"]].to_string())
    run_rcf(output, scores, activations.numpy()[test], computed.numpy(), group_names, mapping)
    print(f"Saved {MAPPING}, {GREEDY}, {METRICS}, {SCORES}, {PLOT}, {RCF_SCORES}, {RCF_EVIDENCE} and {RCF_PLOT} to {output}")
    if args.check:
        check_results(output)


if __name__ == "__main__":
    main()
