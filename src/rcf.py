"""Reasoning Conflict for binary predictions and grouped concept scores."""
import numpy as np
import pandas as pd

# Positive denominator offset for the demo, in the same units as the scores.
RCF_EPSILON = 1e-6


def reasoning_conflict(scores, predictions, groups, tendencies):
    """Return a per-case summary and the dominant evidence from each group.

    scores is a case-by-concept DataFrame. predictions is a Series with matching
    case IDs (0 benign, 1 malignant). groups maps each group to its concept
    names in tie-breaking order. tendencies maps concepts to -1, 0 or +1
    (benign, neutral or malignant). Neutral evidence counts in the denominator.
    """
    if scores.empty or scores.index.hasnans or not scores.index.is_unique or not scores.columns.is_unique:
        raise ValueError("Expected nonempty scores with unique case IDs and concepts.")
    scores = scores.astype(float)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Concept scores must be finite.")
    if (not predictions.index.is_unique or len(predictions) != len(scores)
            or not predictions.reindex(scores.index).isin([0, 1]).all()):
        raise ValueError("Provide one binary prediction for each case ID.")
    names = [name for group in groups.values() for name in group]
    if (any(len(group) == 0 for group in groups.values())
            or len(names) != len(set(names)) or set(names) != set(scores.columns)):
        raise ValueError("Nonempty groups must cover each scored concept exactly once.")
    if any(tendencies.get(name) not in (-1, 0, 1) for name in names):
        raise ValueError("Specify a tendency of -1, 0 or 1 for every scored concept.")

    summaries, evidence = [], []
    for case_id, row in scores.iterrows():
        pred = int(predictions.loc[case_id])
        selected = []
        for group, concepts in groups.items():
            # Select by signed score first. Only the selected score is weighted by magnitude.
            concept = max(concepts, key=lambda name: row[name])
            sign = tendencies[concept]
            selected.append(dict(case_id=case_id, group=group, concept=concept,
                                 signed_score=float(row[concept]), tendency=sign,
                                 conflict=sign == -(2 * pred - 1)))
        total = sum(abs(item["signed_score"]) for item in selected)
        denominator = total + RCF_EPSILON
        for item in selected:
            weight = abs(item["signed_score"]) / denominator
            item["normalized_abs_weight"] = weight
            item["rcf_contribution"] = weight if item["conflict"] else 0.0
        evidence.extend(selected)
        summaries.append(dict(case_id=case_id, y_pred=pred,
                              prediction="malignant" if pred else "benign",
                              conflict_weight=sum(abs(x["signed_score"]) for x in selected if x["conflict"]),
                              total_weight=total,
                              rcf=sum(item["rcf_contribution"] for item in selected)))
    return pd.DataFrame(summaries).set_index("case_id"), pd.DataFrame(evidence)
