from __future__ import annotations
import json
import warnings
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch

# --------------------
# 1) Group mapping & name index
# --------------------
def load_group_mapping_from_json(concept_text: List[str], mapping_path: str) -> Tuple[Dict[str, List[int]], List[str]]:
    with open(mapping_path, "r", encoding="utf-8") as f:
        concept2group = json.load(f)

    groups: Dict[str, List[int]] = {}
    for idx, name in enumerate(concept_text):
        g = concept2group.get(name, "other")
        groups.setdefault(g, []).append(idx)

    group_names = list(groups.keys())
    return groups, group_names


def build_name_to_index(concept_text: List[str]) -> Dict[str, int]:
    return {name: i for i, name in enumerate(concept_text)}


# --------------------
# 2) Exclusive pair transforms (sum/diff)
# --------------------
def apply_pair_sum_diff_transform(
    X: torch.Tensor,
    concept_text: List[str],
    pairs_by_group: Dict[str, List[Tuple[str, str]]],
    name_to_idx: Optional[Dict[str, int]] = None,
    suffix_sum: str = ".sum",
    suffix_diff: str = ".diff",
    train_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, List[str], Dict[int, Tuple[int, int, str]]]:
    if name_to_idx is None:
        name_to_idx = build_name_to_index(concept_text)

    sum_cols, diff_cols = [], []
    sum_names, diff_names = [], []
    newcol_meta: Dict[int, Tuple[int, int, str]] = {}

    for g, pairs in pairs_by_group.items():
        for pair in pairs:
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                    or not all(isinstance(name, str) and name.strip() for name in pair)):
                raise ValueError(f"Expected two concept names in group {g!r}, got {pair!r}")
            a, b = pair
            if a.strip().casefold() == b.strip().casefold():
                raise ValueError(f"Self-pair in group {g!r}: {a!r}")
            if a not in name_to_idx or b not in name_to_idx:
                continue
            ia, ib = name_to_idx[a], name_to_idx[b]
            if ia == ib:
                raise ValueError(f"Both concepts in group {g!r} refer to column {ia}")
            s = X[:, ia] + X[:, ib]
            d = torch.abs(X[:, ia] - X[:, ib])
            s_train = s if train_ids is None else s[train_ids]
            d_train = d if train_ids is None else d[train_ids]
            if (torch.equal(s_train, d_train) or s_train.min() == s_train.max()
                    or d_train.min() == d_train.max()):
                warnings.warn(f"Skipping pair {a!r}, {b!r} with identical or constant "
                              "sum and absolute difference features on training rows.", stacklevel=2)
                continue
            sum_cols.append(s.unsqueeze(1))
            diff_cols.append(d.unsqueeze(1))
            sum_names.append(f"{g}:{a}+{b}{suffix_sum}")
            diff_names.append(f"{g}:|{a}-{b}|{suffix_diff}")

    if not sum_cols:
        return X, concept_text, {}

    S = torch.cat(sum_cols, dim=1)
    D = torch.cat(diff_cols, dim=1)
    X_new = torch.cat([X, S, D], dim=1)
    names_new = concept_text + sum_names + diff_names

    base = X.shape[1]
    k = len(sum_cols)
    for i in range(k):
        newcol_meta[base + i] = (-1, -1, "sum")
    for i in range(k):
        newcol_meta[base + k + i] = (-1, -1, "diff")

    return X_new, names_new, newcol_meta


# --------------------
# 3) Whitening within groups
# --------------------
def whiten_within_groups(X: torch.Tensor, groups: Dict[str, List[int]], eps: float = 1e-6) -> torch.Tensor:
    X = X.clone()
    with torch.no_grad():
        for idxs in groups.values():
            if not idxs:
                continue
            cols = X[:, idxs]
            mean = cols.mean(dim=0, keepdim=True)
            std = cols.std(dim=0, keepdim=True)
            X[:, idxs] = (cols - mean) / (std + eps)
    return X


# --------------------
# 4) Order-free group attribution: Shapley-R²
# --------------------
def r2_score(y: torch.Tensor, yhat: torch.Tensor) -> float:
    y_np = y.detach().cpu().numpy().reshape(-1)
    yhat_np = yhat.detach().cpu().numpy().reshape(-1)
    ybar = y_np.mean()
    tss = np.sum((y_np - ybar) ** 2)
    rss = np.sum((y_np - yhat_np) ** 2)
    if tss <= 1e-12:
        return 0.0
    return max(0.0, 1.0 - rss / tss)


def shapley_r2_groups(
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    w: torch.Tensor,
    b: float,
    group_to_localcols: Dict[str, List[int]],
    n_perm: int = 128,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, float]:
    device = X_val.device
    y_val = y_val.to(device).float().reshape(-1, 1)
    w = w.to(device).float().reshape(-1, 1)
    b_t = torch.tensor(float(b), device=device)

    group_names = list(group_to_localcols.keys())
    G = len(group_names)
    if rng is None:
        rng = np.random.default_rng(0)

    Xg = {g: X_val[:, cols] if len(cols) > 0 else X_val[:, :0] for g, cols in group_to_localcols.items()}
    wg = {g: w[cols] if len(cols) > 0 else w[:0] for g, cols in group_to_localcols.items()}

    contrib = {g: 0.0 for g in group_names}
    yhat0 = b_t + torch.zeros_like(y_val)

    for _ in range(n_perm):
        order = list(range(G))
        rng.shuffle(order)

        yhat = yhat0.clone()
        prev_r2 = r2_score(y_val, yhat)

        for idx in order:
            gname = group_names[idx]
            if len(group_to_localcols[gname]) == 0:
                continue
            yhat = yhat + Xg[gname] @ wg[gname]
            new_r2 = r2_score(y_val, yhat)
            contrib[gname] += max(0.0, new_r2 - prev_r2)
            prev_r2 = new_r2

    for g in contrib:
        contrib[g] /= float(n_perm)

    return contrib


def normalize_to_percent(d: Dict[str, float], floor_zero: bool = True) -> Dict[str, float]:
    vals = np.array([max(0.0, v) if floor_zero else v for v in d.values()], dtype=float)
    s = float(vals.sum()) if vals.sum() > 0 else 1.0
    out = {}
    for k, v in d.items():
        v2 = max(0.0, v) if floor_zero else v
        out[k] = float(v2 / s)
    return out


# --------------------
# 5) Sample-level group scores
# --------------------
def sample_level_group_scores(
    C: torch.Tensor,
    selected_cols_by_neuron: List[List[int]],
    weights_by_neuron: List[torch.Tensor],
    groups: Dict[str, List[int]],
    alpha: Optional[np.ndarray] = None,
) -> np.ndarray:
    N = C.shape[0]
    G_names = list(groups.keys())
    G = len(G_names)
    L = np.zeros((N, G), dtype=float)

    if alpha is None:
        alpha = np.ones(len(selected_cols_by_neuron), dtype=float)
    else:
        alpha = np.array(alpha, dtype=float)

    group_sets = {g: set(cols) for g, cols in groups.items()}

    for n, (sel_cols, w_n) in enumerate(zip(selected_cols_by_neuron, weights_by_neuron)):
        if len(sel_cols) == 0:
            continue
        a = float(alpha[n]) if n < len(alpha) else 1.0
        if a == 0.0:
            continue

        w_np = w_n.detach().cpu().numpy().reshape(-1)
        local_pos = {col: k for k, col in enumerate(sel_cols)}

        for gi, gname in enumerate(G_names):
            inter = [col for col in sel_cols if col in group_sets[gname]]
            if not inter:
                continue
            w_slice = np.array([w_np[local_pos[col]] for col in inter], dtype=float)
            C_slice = C[:, inter].detach().cpu().numpy()
            contrib = C_slice @ w_slice.reshape(-1, 1)
            L[:, gi] += a * contrib[:, 0]

    return L


# --------------------
# 6) Hierarchical report & export
# --------------------
def render_hier_report_for_neuron(
    neuron_id: int,
    sel_cols: List[int],
    weights: torch.Tensor,
    bias: float,
    concept_text: List[str],
    groups: Dict[str, List[int]],
    group_shapley_r2: Dict[str, float],
    top_k_each: int = 5,
) -> Dict:
    from math import isfinite
    def _safe(v: float) -> float:
        return float(v) if (v is not None and isfinite(v)) else 0.0

    total_percent = normalize_to_percent(group_shapley_r2, floor_zero=True)

    w_np = weights.detach().cpu().numpy().reshape(-1)
    items = list(zip(sel_cols, w_np))
    group_top: Dict[str, List[Tuple[int, float]]] = {g: [] for g in groups.keys()}
    for j, wj in items:
        for g, cols in groups.items():
            if j in cols:
                group_top[g].append((j, float(wj)))

    for g in group_top:
        group_top[g].sort(key=lambda x: x[1], reverse=True)
        group_top[g] = group_top[g][:top_k_each]

    report = {
        "neuron": int(neuron_id),
        "bias": float(bias),
        "r2_group": {g: _safe(group_shapley_r2.get(g, 0.0)) for g in groups.keys()},
        "groups": {},
    }
    for g in groups.keys():
        report["groups"][g] = {
            "percent": _safe(total_percent.get(g, 0.0)),
            "top": [
                {
                    "name": concept_text[j] if 0 <= j < len(concept_text) else str(j),
                    "weight": float(w)
                }
                for (j, w) in group_top[g]
            ]
        }
    return report


def export_reports_json(reports: List[Dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)
