"""Optional forward selection for compact neuron readouts."""
import numpy as np


def forward_selection(x_train, y_train, x_validation, y_validation, candidates, *,
                      max_length=10, tolerance=0.02):
    """Refit signed least squares on train and select by validation Pearson r.

    Candidate order breaks ties. A constant predictor cannot improve the fit.
    This readout never replaces the full two-stage mapping.
    """
    train, valid = (np.asarray(x, dtype=float) for x in (x_train, x_validation))
    y, target = (np.asarray(v, dtype=float).reshape(-1) for v in (y_train, y_validation))
    if (train.ndim != 2 or valid.ndim != 2 or train.shape[1] != valid.shape[1]
            or len(y) != len(train) or len(target) != len(valid) or min(len(y), len(target)) < 2
            or not all(np.isfinite(a).all() for a in (train, valid, y, target))):
        raise ValueError("Expected finite training and validation data with matching shapes.")
    remaining = list(candidates)
    if (len(set(remaining)) != len(remaining)
            or any(not isinstance(c, (int, np.integer)) or not 0 <= c < train.shape[1] for c in remaining)
            or max_length < 1 or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Invalid candidates, maximum length or tolerance.")
    mean = train.mean(axis=0)
    train = train - mean
    valid = valid - mean
    centered = y - y.mean()
    target = target - target.mean()
    selected, weights, bias, corr = [], np.empty(0), float(y.mean()), 0.
    path = []
    while remaining and len(selected) < max_length:
        best = None
        for col in remaining:
            cols = selected + [col]
            coef = np.linalg.lstsq(train[:, cols], centered, rcond=None)[0]
            pred = valid[:, cols] @ coef
            pred -= pred.mean()
            norm = np.linalg.norm(pred) * np.linalg.norm(target)
            value = float(np.clip(pred @ target / norm, -1., 1.)) if norm > 1e-12 else 0.
            if value > corr + 1e-12 and (best is None or value > best[0] + 1e-12):
                best = (value, col, coef)
        if best is None or (selected and best[0] - corr < tolerance):
            break
        corr, col, weights = best
        selected.append(col)
        remaining.remove(col)
        bias = float(y.mean() - mean[selected] @ weights)
        path.append(corr)
    return dict(concepts=selected, weights=weights, bias=bias, val_corr=corr, path=path)
