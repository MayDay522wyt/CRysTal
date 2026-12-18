"""Fit CRysTal on synthetic activations and profile four held-out cases on CPU."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from explain_neuron_hier import build_groups_after_transform, explain_group_only
from CRysTal_profiling import aggregate_concept_scores, extract_posterior_description

INPUTS = HERE / "example_data"
EXPECTED = HERE / "expected_results"
MAPPING = "neuron_concept_mapping.json"
SCORES = "concept_scores.csv"
PLOT = "explanation.png"


def load_inputs():
    table = pd.read_csv(INPUTS / "concepts.csv")
    activations = np.load(INPUTS / "activations.npy", allow_pickle=False)
    relevance = np.load(INPUTS / "relevance.npy", allow_pickle=False)
    features = table.drop(columns=["case_id", "split"])
    names = features.columns.tolist()
    groups = build_groups_after_transform(names, ROOT / "configs/concept2group/breast.json")
    if activations.shape != relevance.shape or activations.shape != (len(table), 3):
        raise ValueError("Expected matching samples by three neurons in both arrays.")
    if not np.isfinite(activations).all() or not np.isfinite(relevance).all():
        raise ValueError("Non-finite neuron signals.")
    if not table.case_id.is_unique or table.split.value_counts().to_dict() != {
        "train": 72, "fusion": 36, "test": 4
    }:
        raise ValueError("Unexpected case IDs or split sizes.")
    if not features.isin([0, 1]).all().all() or any(
        not features.iloc[:, cols].sum(axis=1).eq(1).all() for cols in groups.values()
    ):
        raise ValueError("Expected one active concept per group.")
    x = torch.tensor(features.to_numpy(), dtype=torch.float32)
    return table, x, torch.from_numpy(activations), relevance, names, groups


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


def check_results(output):
    actual = json.loads((output / MAPPING).read_text())
    expected = json.loads((EXPECTED / MAPPING).read_text())
    if len(actual) != len(expected):
        raise ValueError("Neuron count changed.")
    tolerance = dict(atol=1e-4, rtol=1e-4)
    for row, ref in zip(actual, expected):
        if row["neuron"] != ref["neuron"] or row["concept_names"] != ref["concept_names"]:
            raise ValueError("Neuron or concept order changed.")
        np.testing.assert_allclose(row["concept_vector"], ref["concept_vector"], **tolerance)
        for group, weight in ref["group_alpha"].items():
            np.testing.assert_allclose(row["group_alpha"][group], weight, **tolerance)
    pd.testing.assert_frame_equal(pd.read_csv(output / SCORES), pd.read_csv(EXPECTED / SCORES),
                                  check_exact=False, **tolerance)
    print("PASS: fusion coefficients, complete concept vectors and case scores match the reference.")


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
    table, x, activations, relevance, names, groups = load_inputs()
    train = torch.from_numpy(np.flatnonzero(table.split == "train"))
    fusion = torch.from_numpy(np.flatnonzero(table.split == "fusion"))
    test = np.flatnonzero(table.split == "test")
    opts = SimpleNamespace(device="cpu", l1=0.001, steps=400, allow_negative=False,
                           disable_meta=False, max_length=len(names))
    print(f"CPU | {len(train)} train | {len(fusion)} fusion | {len(test)} test")
    reports = [
        explain_group_only(i, i, x, activations, train, fusion, names, groups, opts)["report"]
        for i in range(activations.shape[1])
    ]
    mapping_path = output / MAPPING
    mapping_path.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    mapping = extract_posterior_description(mapping_path)
    scores = aggregate_concept_scores(torch.from_numpy(relevance[test]), mapping)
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
    print(f"Saved {MAPPING}, {SCORES} and {PLOT} to {output}")
    if args.check:
        check_results(output)


if __name__ == "__main__":
    main()
