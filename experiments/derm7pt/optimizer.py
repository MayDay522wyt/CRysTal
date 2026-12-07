"""Bounded optimization of the feature-ranking fusion objective."""

import numpy as np
import torch
from scipy.optimize import minimize


def fit_fusion(stats, reference, features, pair_weights, penalty, anchor, tolerance, device):
    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float64, device=device)

    gram = tensor(stats['gram'])
    cross = tensor(stats['cross'].T)
    center = tensor(reference)
    features = tensor(features)
    pair_weights = tensor(pair_weights)
    groups, neurons = reference.shape
    scale = neurons / (1 + penalty)

    def evaluate(flat):
        fusion = tensor(flat.reshape(reference.shape))
        product = torch.einsum('kgh,hk->gk', gram, fusion)
        delta = fusion - center
        response = (0.5 * (fusion * product).sum() - (fusion * cross).sum()) / neurons
        regularizer = anchor * (delta ** 2).sum() / (2 * groups * neurons)

        margin = torch.einsum('gpk,gk->gp', features, fusion)
        ranking = (pair_weights * torch.nn.functional.softplus(1 - margin)).sum()
        factor = -penalty * pair_weights * torch.sigmoid(1 - margin)
        gradient = (product - cross) / neurons + anchor * delta / (groups * neurons)
        gradient += torch.einsum('gp,gpk->gk', factor, features)
        value = response + regularizer + penalty * ranking
        return float(value.cpu()) * scale, gradient.cpu().numpy().ravel() * scale

    def minimize_from(initial, options):
        result = minimize(evaluate, initial, jac=True, method='L-BFGS-B',
                          bounds=[(0.0, 2.0)] * initial.size, options=options)
        _, gradient = evaluate(result.x)
        projected = np.clip(result.x - gradient * (1 + penalty), 0.0, 2.0)
        error = float(np.max(np.abs(result.x - projected)))
        return result.x, error

    initial = np.clip(reference.ravel(), 0.0, 2.0)
    fusion, error = minimize_from(
        initial, dict(maxiter=1500, gtol=1e-6, ftol=1e-14, maxls=50, maxcor=10),
    )
    if error > tolerance:
        fusion, error = minimize_from(
            fusion, dict(maxiter=3000, gtol=1e-7, ftol=0.0, maxls=100, maxcor=20),
        )
    if not np.isfinite(error) or error > tolerance:
        raise RuntimeError('Fusion optimization did not meet the projected gradient tolerance.')
    return fusion.reshape(reference.shape)
