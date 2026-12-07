"""Independent checks of archived post-primary pruning; never fit or select."""
import json
import numpy as np
import pandas as pd
from prepare import HERE, dump, sha
from run import require_inputs, fitting_mask, cache, read_mapping
from verify_final import clinical, reconstruct


def main():
    p, m, z = require_inputs()
    dest = HERE / 'sensitivity_exact_support'
    plan = json.loads((HERE / 'exact_sparsity_sensitivity_plan.json').read_text())
    for name, digest in json.loads((HERE / 'fit_lock.json').read_text())['hashes'].items():
        assert sha(name) == digest, name
    selected = pd.read_csv(HERE / 'selections.csv')
    selected = selected[selected.setting == 'primary']
    rows = pd.read_csv(dest / 'per_repeat_metrics.csv')
    assert len(rows) == len(p['architectures'])*len(plan['caps'])*10*3
    assert not rows.duplicated(['architecture', 'cap', 'repeat', 'method']).any()
    train, test = fitting_mask(m), m.split.to_numpy() == 'test'
    tm = m[test].reset_index(drop=True)
    units = tm.patient_id.astype(str).to_numpy()
    unique = np.unique(units)
    draws = np.random.default_rng(p['bootstrap_seed']).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=2000
    )[:, np.searchsorted(unique, units)]
    metrics = ['macro_feature', 'macro_tendency', 'macro_F1', 'macro_MCC', 'MSE', 'R2']
    checked = 0
    max_weight = max_intercept = max_metric = max_score = max_boot = 0.
    for arch in p['architectures']:
        response, relevance = cache(arch, p, m)
        cap30 = {}
        for repeat in range(10):
            frame = selected[(selected.architecture == arch) & (selected.repeat == repeat)].set_index('method')
            originals = {method: read_mapping(frame.loc[method, 'weights_path']) for method in ['A', 'B', 'C']}
            counts = np.minimum.reduce([np.count_nonzero(v['weights'], axis=0) for v in originals.values()])
            draw = pd.read_csv(HERE / 'fitting' / ('draw_' + str(repeat) + '.csv')).set_index('patient_id')
            multiplicity = draw.multiplicity.reindex(m.loc[train, 'patient_id']).to_numpy(float)
            xm = np.average(z[train], axis=0, weights=multiplicity)
            ym = np.average(response[train], axis=0, weights=multiplicity)
            for cap in plan['caps']:
                q = np.minimum(cap, counts)
                for method in ['A', 'B', 'C']:
                    stem = method + '_repeat' + str(repeat) + '_cap' + str(cap)
                    archive = np.load(dest / arch / (stem + '_mapping.npz'))
                    w, b = archive['weights'], archive['intercept']
                    expected = np.zeros_like(w)
                    original = originals[method]['weights']
                    for neuron in range(w.shape[1]):
                        keep = np.lexsort((np.arange(len(w)), -original[:, neuron]))[:q[neuron]]
                        expected[keep, neuron] = original[keep, neuron]
                    np.testing.assert_array_equal(w, expected)
                    np.testing.assert_array_equal(np.count_nonzero(w, axis=0), q)
                    np.testing.assert_array_equal(archive['nnz_per_neuron'], q)
                    np.testing.assert_allclose(b, ym - xm @ w, rtol=1e-12, atol=1e-12)
                    max_weight = max(max_weight, float(np.max(np.abs(w - expected))))
                    max_intercept = max(max_intercept, float(np.max(np.abs(b - (ym - xm @ w)))))
                    score = relevance[test] @ w.T
                    saved = pd.read_csv(dest / arch / (stem + '_scores.csv.gz'), index_col=0)
                    saved = saved.loc[tm.image_id, p['vocabulary_names']].to_numpy(float)
                    np.testing.assert_allclose(score, saved, atol=1e-9, rtol=1e-10)
                    max_score = max(max_score, float(np.max(np.abs(score - saved))))
                    value = np.r_[clinical(score, z[test], p['evaluation_groups'], p['tendencies']),
                                  reconstruct(z[test], response[test], w, b)]
                    row = rows[(rows.architecture == arch) & (rows.repeat == repeat) &
                               (rows.cap == cap) & (rows.method == method)].iloc[0]
                    np.testing.assert_allclose(value, row[metrics].to_numpy(float), rtol=1e-9, atol=1e-9)
                    assert row.nnz_total == q.sum()
                    max_metric = max(max_metric, float(np.max(np.abs(value - row[metrics].to_numpy(float)))))
                    if cap == 30:
                        cap30[(method, repeat)] = (score, w, b)
                    checked += 1
        for left, right in [('C', 'A'), ('C', 'B'), ('B', 'A')]:
            saved = np.load(dest / arch / ('cap30_' + left + 'minus' + right + '_bootstrap_mean.npz'))['paired_mean_differences']
            for draw in [0, 1999]:
                index = np.repeat(np.arange(len(tm)), draws[draw])
                differences = []
                for repeat in range(10):
                    values = []
                    for method in [left, right]:
                        score, w, b = cap30[(method, repeat)]
                        values.append(np.r_[clinical(score, z[test], p['evaluation_groups'], p['tendencies'], index),
                                            reconstruct(z[test], response[test], w, b, index)])
                    differences.append(values[0] - values[1])
                expected = np.mean(differences, axis=0)
                np.testing.assert_allclose(expected, saved[draw], atol=1e-8, rtol=1e-7)
                max_boot = max(max_boot, float(np.max(np.abs(expected - saved[draw]))))
        print('verified exact support:', arch, flush=True)
    dump(HERE / 'verification/independent_supplement_verification.json', dict(
        state='PASS', maps_and_case_score_files_checked=checked, all_per_neuron_counts_equal=True,
        coefficient_selection='independent lexsort on original training coefficients, vocabulary-order ties',
        intercept_rule='weighted original training-pool mean recentering only',
        independent_metric_checks=checked, independent_cap30_bootstrap_draws=[0,1999],
        contrasts_checked=['C-A','C-B','B-A'], primary_fit_lock_intact=True,
        weight_max_abs_error=max_weight, intercept_max_abs_error=max_intercept,
        metrics_max_abs_error=max_metric, score_serialization_max_abs_error=max_score,
        bootstrap_max_abs_error=max_boot, no_selection_or_fitting_performed=True))


if __name__ == '__main__':
    main()
