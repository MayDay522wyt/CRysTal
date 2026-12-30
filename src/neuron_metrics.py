"""Neuron quality and repeated-run agreement for named concept weight matrices."""
from itertools import combinations
import numpy as np
import pandas as pd

from evaluation import auc


def _align(frame, index, columns):
    if (not frame.index.is_unique or not frame.columns.is_unique
            or set(frame.index) != set(index) or set(frame.columns) != set(columns)):
        raise ValueError("Expected matching IDs and concept names.")
    data = frame.loc[list(index), list(columns)].to_numpy(float)
    if not np.isfinite(data).all():
        raise ValueError("Expected finite matrix entries.")
    return data


def _membership(groups):
    owner = {c: g for g, members in groups.items() for c in members}
    if not owner or any(not members for members in groups.values()) or len(owner) != sum(map(len, groups.values())):
        raise ValueError("Groups must be nonempty and disjoint.")
    return owner


def _ranked(weights, names, k):
    order = np.argsort(-np.abs(weights), kind="stable")
    return [names[j] for j in order if weights[j] != 0][:k]


def _coverage(weights, blocks):
    mass = np.array([np.maximum(weights[idx], 0).sum() for idx in blocks])
    return float((mass / (mass.max() + 1e-12) >= .05).mean())


def within_group_diversity(coefficients, blocks):
    """Score one complete pre-fusion vector. Blocks contain the column indices per group."""
    raw = np.asarray(coefficients, dtype=float)
    top = set(_ranked(raw, range(len(raw)), 10))
    breadth = sum(not top.isdisjoint(cols) for cols in blocks) / len(blocks)
    return .7 * breadth + .3 * _coverage(raw, blocks)


def neuron_quality(labels, responses, weights, groups, tendencies, *, within_group_weights=None):
    """Inputs are case x concept, case x unit and unit x concept DataFrames.

    Use the fused coefficients for weights. For Diversity, supply the complete
    first-stage coefficients before fusion as within_group_weights, with the
    same neuron and concept IDs. Omitting them leaves Diversity undefined.
    """
    owner = _membership(groups)
    names = list(weights.columns)
    if (set(owner) != set(names) or any(tendencies.get(c) not in (-1, 0, 1) for c in names)
            or weights.empty or len(labels) < 2):
        raise ValueError("Check concept vocabulary, tendencies and matrix sizes.")
    w = _align(weights, weights.index, names)
    x = _align(labels, labels.index, names)
    if not np.isin(x, [0, 1]).all():
        raise ValueError("Concept labels must be binary.")
    y = _align(responses, labels.index, weights.index)
    raw = None if within_group_weights is None else _align(within_group_weights, weights.index, names)
    blocks = [[names.index(c) for c in members] for members in groups.values()]
    malignant = [[i for i in block if tendencies[names[i]] == 1] for block in blocks]
    truth = [x[:, idx].any(axis=1) for idx in malignant]
    rows = []
    for i, coef in enumerate(w):
        abilities = [2 * abs(auc(t, x[:, idx] @ coef[idx]) - .5)
                     for idx, t in zip(blocks, truth) if t.any() and not t.all()]
        reconstructed = x @ coef
        alignment = (abs(np.corrcoef(reconstructed, y[:, i])[0, 1])
                     if np.ptp(reconstructed) and np.ptp(y[:, i]) else np.nan)
        diversity = np.nan if raw is None else within_group_diversity(raw[i], blocks)
        v = np.abs(coef[np.abs(coef) >= .01])
        sparsity = (float(len(v)) if len(v) < 2 else
                    (np.sqrt(len(v)) - v.sum() / np.linalg.norm(v)) / (np.sqrt(len(v)) - 1))
        rows.append(dict(ability=np.mean(abilities) if abilities else np.nan,
                         alignment=alignment, coverage=_coverage(coef, blocks),
                         diversity=diversity, sparsity=sparsity))
    return pd.DataFrame(rows, index=weights.index)


def topk_reliability(runs, groups, exclusive_pairs, k=3):
    """Return mean pairwise Jaccard and within-run group redundancy and conflict.

    Each run is a unit x concept DataFrame. Only shared neuron IDs are compared.
    Supply the evaluation pairs explicitly, independently of feature augmentation.
    """
    owner = _membership(groups)
    if len(runs) < 2 or k < 1:
        raise ValueError("Provide at least two runs and a positive k.")
    pairs = [frozenset(pair) for pair in exclusive_pairs]
    if any(len(pair) != 2 or not pair <= owner.keys() for pair in pairs):
        raise ValueError("Each exclusive pair must contain two different known concepts.")
    names = list(owner)
    common = runs[0].index
    for frame in runs:
        common = common.intersection(frame.index, sort=False)
    if common.empty:
        raise ValueError("The runs have no shared neuron IDs.")
    arrays = [_align(frame, frame.index, names)[frame.index.get_indexer(common)] for frame in runs]
    rows = []
    for i in range(len(common)):
        sets = [set(_ranked(a[i], names, k)) for a in arrays]
        overlaps = [len(a & b) / len(a | b) for a, b in combinations(sets, 2) if a | b]
        rows.append(dict(consistency=np.mean(overlaps) if overlaps else np.nan,
                         redundancy=np.mean([(len(s) - len({owner[c] for c in s})) / k for s in sets]),
                         conflict=np.mean([any(pair <= s for pair in pairs) for s in sets])))
    return pd.DataFrame(rows, index=common)
