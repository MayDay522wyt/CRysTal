"""Evaluate signed concept profiles against a fixed clinical reference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clinical import breast_vocabulary, canonical_names
from rcf import reasoning_conflict


def auc(truth, values):
    """Mann–Whitney AUROC with average ranks for ties."""
    y = np.asarray(truth, dtype=bool)
    n = int(y.sum())
    if n == 0 or n == len(y):
        return np.nan
    ranks = pd.Series(values).rank(method="average").to_numpy()
    return (ranks[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def _summarize(rows):
    valid = rows.dropna(subset=["y_true"])
    y = valid.y_true.to_numpy(bool)
    p = valid.y_pred.to_numpy(bool)
    tn, fp, fn, tp = np.bincount(2 * y + p, minlength=4).astype(float)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    f1_den = 2 * tp + fp + fn
    return dict(feature_n=int(rows.hit.count()), tendency_n=len(valid),
                feature_agreement=rows.hit.mean(),
                tendency_agreement=(tp + tn) / len(y) if len(y) else np.nan,
                mcc=(tp * tn - fp * fn) / mcc_den if mcc_den else np.nan,
                f1=2 * tp / f1_den if f1_den else np.nan,
                balanced_accuracy=(tp / (tp + fn) + tn / (tn + fp)) / 2
                if y.any() and not y.all() else np.nan,
                tendency_auc=auc(y, valid.tendency_score))


def evaluate_profiles(scores, labels, groups, tendencies):
    """Return pooled, category-mean and per-category metrics plus the decisions.

    Group membership defines the fixed reference vocabulary. A filtered-out
    concept may remain positive in labels. It cannot win the score ranking.
    """
    names = [name for members in groups.values() for name in members]
    if (scores.empty or not scores.index.is_unique or not labels.index.is_unique
            or scores.index.hasnans or not scores.columns.is_unique or not labels.columns.is_unique
            or len(labels) != len(scores) or not scores.index.isin(labels.index).all()):
        raise ValueError("Provide unique, matching case IDs and concept columns.")
    if (len(names) != len(set(names)) or set(labels.columns) != set(names)
            or not set(scores.columns) <= set(names)
            or any(tendencies.get(c) not in (-1, 0, 1) for c in names)):
        raise ValueError("Check reference vocabulary, groups and tendencies.")
    labels = labels.loc[scores.index, names]
    scores = scores.astype(float)
    if not labels.isin([0, 1]).all().all() or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Expected binary reference labels and finite scores.")
    blocks = []
    for group, members in groups.items():
        cols = [c for c in members if c in scores]
        if not cols:
            raise ValueError(f"No scored concepts in reference group {group!r}.")
        data = scores[cols].to_numpy()
        winner = np.asarray(cols)[data.argmax(1)]
        ref = labels[members]
        hit = labels.to_numpy()[np.arange(len(scores)), labels.columns.get_indexer(winner)]
        neg = ref[[c for c in members if tendencies[c] == -1]].any(axis=1).to_numpy()
        pos = ref[[c for c in members if tendencies[c] == 1]].any(axis=1).to_numpy()

        def maximum(sign):
            subset = [c for c in cols if tendencies[c] == sign]
            return scores[subset].max(axis=1).to_numpy() if subset else np.zeros(len(scores))

        blocks.append(pd.DataFrame(dict(
            case_id=scores.index, group=group, concept=winner,
            hit=np.where(ref.any(axis=1), hit, np.nan),
            y_true=np.where(pos ^ neg, pos.astype(int), np.nan),
            y_pred=[int(tendencies[c] == 1) for c in winner],
            tendency_score=maximum(1) - maximum(-1))))
    decisions = pd.concat(blocks, ignore_index=True)
    by_group = pd.DataFrame.from_dict(
        {g: _summarize(rows) for g, rows in decisions.groupby("group", sort=False)}, orient="index")
    macro = by_group.mean()
    macro[["feature_n", "tendency_n"]] = by_group[["feature_n", "tendency_n"]].sum()
    summary = pd.concat([pd.DataFrame([_summarize(decisions), macro.to_dict()],
                                      index=["micro", "macro"]), by_group])
    summary.index.name = "scope"
    return summary, decisions


def _table(path):
    frame = pd.read_csv(path, dtype={"case_id": str, "image": str})
    if "case_id" not in frame and "image" in frame:
        frame = frame.rename(columns={"image": "case_id"})
    frame = frame.set_index("case_id")
    frame.columns = canonical_names(frame.columns)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="CSV with case_id, y_pred and optional y_true.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scores, labels = _table(args.scores), _table(args.labels)
    if "split" in labels:
        labels = labels.loc[labels.split == "test"].drop(columns=["split"])
    groups, tendencies = breast_vocabulary(labels.columns)
    summary, decisions = evaluate_profiles(scores, labels, groups, tendencies)
    args.output.mkdir(exist_ok=True, parents=True)
    summary.to_csv(args.output / "metrics.csv")
    decisions.to_csv(args.output / "decisions.csv", index=False)
    print(summary.to_string())
    if args.predictions:
        pred = _table(args.predictions)
        active, _ = breast_vocabulary([c for c in labels if c in scores])
        conflict, evidence = reasoning_conflict(scores, pred.y_pred, active, tendencies)
        if "y_true" in pred:
            if not pred.y_true.isin([0, 1]).all():
                raise ValueError("Diagnosis labels must be binary.")
            error = pred.y_pred.ne(pred.y_true).loc[conflict.index]
            pd.DataFrame([dict(n=len(error), errors=int(error.sum()),
                               rcf_error_auc=auc(error, conflict.rcf))]).to_csv(
                                   args.output / "risk.csv", index=False)
        conflict.to_csv(args.output / "rcf_scores.csv")
        evidence.to_csv(args.output / "rcf_evidence.csv", index=False)


if __name__ == "__main__":
    main()
