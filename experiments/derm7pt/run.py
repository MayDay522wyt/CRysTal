"""Fit and evaluate one Derm7pt CRysTal run."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import (
    case_statistics,
    fusion_regression,
    fusion_statistics,
    concept_weights,
    patient_draw,
    prepare_categories,
    feature_ranking_design,
    solve_regression,
)
from optimizer import fit_fusion

HERE = Path(__file__).resolve().parent
METRICS = ('Feature agreement', 'Tendency agreement', 'MCC', 'F1')


def load_inputs(args, config):
    vocabulary = pd.read_csv(HERE / 'concepts.csv')
    groups = vocabulary.groupby('fit_group', sort=False).indices
    tendencies = vocabulary.tendency.to_numpy(int)

    manifest = pd.read_csv(args.manifest, dtype={'image_id': str, 'patient_id': str})
    manifest = manifest.loc[manifest.split.isin(config['split_sizes'])].copy()
    if manifest.image_id.isna().any() or manifest.image_id.duplicated().any():
        raise ValueError('Manifest image IDs must be present and unique.')
    if manifest.patient_id.isna().any() or manifest.groupby('patient_id').split.nunique().max() != 1:
        raise ValueError('Each patient must belong to one partition.')
    if manifest.split.value_counts().to_dict() != config['split_sizes']:
        raise ValueError('Expected 413 training images and 395 test images.')

    annotations = pd.read_csv(args.annotations, dtype={'image_id': str}).set_index('image_id')
    labels = annotations.reindex(manifest.image_id)[vocabulary.concept.tolist()].to_numpy(float)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError('Annotations must contain binary labels for every image and concept.')
    if any(np.any(labels[:, members].sum(axis=1) != 1) for members in groups.values()):
        raise ValueError('Expected one annotated concept per category and image.')

    with np.load(args.features, allow_pickle=False) as cache:
        order = pd.Index(cache['image_id'].astype(str)).get_indexer(manifest.image_id)
        if np.any(order < 0):
            raise ValueError('Frozen features are missing one or more manifest images.')
        activations = cache['activations'][order].astype(float)
        relevance = cache['relevance'][order].astype(float)
    expected_shape = (len(manifest), config['feature_width'])
    if activations.shape != expected_shape or relevance.shape != expected_shape:
        raise ValueError(f'Expected activation and relevance arrays of shape {expected_shape}.')
    if not np.isfinite(activations).all() or not np.isfinite(relevance).all():
        raise ValueError('Activation and relevance arrays must be finite.')
    return manifest, labels, activations, relevance, groups, tendencies


def fit_mapping(labels, activations, relevance, groups, weights, folds, config, device):
    plan = prepare_categories(labels, activations, weights, folds, groups)
    n_concepts = labels.shape[1]
    n_neurons = activations.shape[1]
    category_weights = np.zeros((len(groups), n_concepts, n_neurons))
    fold_weights = np.zeros((5, len(groups), n_concepts, n_neurons))
    out_of_fold = np.zeros((len(plan['x']), len(groups), n_neurons))
    penalty = config['category_penalty']

    for j, (name, members) in enumerate(groups.items()):
        category = plan['category_plans'][name]
        mapping, _, _ = solve_regression(category['full'], penalty)
        category_weights[j, members] = mapping
        for fold, (held_out, fold_plan) in enumerate(category['folds']):
            mapping, bias, _ = solve_regression(fold_plan, penalty)
            fold_weights[fold, j, members] = mapping
            out_of_fold[held_out, j] = plan['x'][held_out][:, members] @ mapping + bias

    alpha_reference, _, _ = fusion_regression(out_of_fold, plan['y'], plan['weights'], 0.0)
    stats = fusion_statistics(out_of_fold, plan['y'], plan['weights'])
    active = weights > 0
    ranking_features, pair_weights = feature_ranking_design(
        labels[active], relevance[active], weights[active], folds[active], fold_weights,
        alpha_reference, groups,
    )
    fusion = fit_fusion(
        stats, alpha_reference, ranking_features, pair_weights,
        config['ranking_penalty'], config['fusion_anchor'], config['fusion_kkt_tolerance'], device,
    )
    return concept_weights(category_weights, fusion, stats['response_sd'])


def pooled_metrics(stats):
    truth = stats['truth'] == 1
    predicted = stats['pred'] == 1
    hits = stats['feature'].sum()
    tp = float(np.count_nonzero(truth & predicted))
    tn = float(np.count_nonzero(~truth & ~predicted))
    fp = float(np.count_nonzero(~truth & predicted))
    fn = float(np.count_nonzero(truth & ~predicted))
    n = tp + tn + fp + fn
    f1_denominator = 2 * tp + fp + fn
    mcc_denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(zip(METRICS, (
        hits / n, (tp + tn) / n,
        (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else 0.0,
        2 * tp / f1_denominator if f1_denominator else 0.0,
    )))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Pass --device cpu to use the CPU.')
    torch.set_num_threads(4)

    config = json.loads((HERE / 'config.json').read_text())
    manifest, labels, activations, relevance, groups, tendencies = load_inputs(args, config)
    train = manifest.split.eq('train').to_numpy()
    test = manifest.split.eq('test').to_numpy()
    seed = config['seed']
    weights, folds, _, _ = patient_draw(manifest.loc[train, 'patient_id'], seed)
    mapping = fit_mapping(
        labels[train], activations[train], relevance[train],
        groups, weights, folds, config, args.device,
    )
    stats = case_statistics(relevance[test] @ mapping.T, labels[test], groups, tendencies)
    metrics = pooled_metrics(stats)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(seed=seed, **metrics)]).to_csv(args.output / 'metrics.csv', index=False)
    for metric, value in metrics.items():
        print(f'{metric}: {value:.6f}')


if __name__ == '__main__':
    main()
