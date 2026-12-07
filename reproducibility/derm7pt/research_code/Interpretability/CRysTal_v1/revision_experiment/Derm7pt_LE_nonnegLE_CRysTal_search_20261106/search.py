"""Training/tuning-only search, then locked evaluation of three mapping methods."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from shared_core import (ContractError, validate_partition, patient_draw, moments,
    positive_gram, prepare_three, solve_three, case_statistics, performance, reconstruction)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'X6_Derm7pt_20261106_v2'
METHODS = ['LE_L1', 'nonnegative_LE', 'CRysTal']
CLINICAL = ['macro_feature', 'macro_tendency', 'macro_F1', 'macro_MCC', 'pooled_F1', 'pooled_MCC']
METRICS = CLINICAL + ['MSE', 'R2']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=True))


def check_hashes(path):
    for name, digest in json.loads(Path(path).read_text()).items():
        if sha(name) != digest:
            raise ContractError('Locked source changed: ' + name)


def signed_gram(gram, cross, alpha, **solver):
    """Signed L1 via the equivalent beta=beta_plus-beta_minus positive QP."""
    p = len(gram)
    if alpha == 0:
        beta = np.linalg.lstsq(gram, cross, rcond=1e-13)[0]
        qa = {'converged': True, 'algorithm': 'minimum-norm least squares at lambda zero'}
    else:
        expanded = np.block([[gram, -gram], [-gram, gram]])
        fitted, qa = positive_gram(expanded, np.vstack([cross, -cross]), alpha, **solver)
        beta = fitted[:p] - fitted[p:]
        qa['algorithm'] = 'signed L1 via exact positive/negative split; ' + qa.get('algorithm', 'coordinate descent')
    gradient = gram @ beta - cross
    violation = np.where(np.abs(beta) > 1e-12,
                         np.abs(gradient + alpha * np.sign(beta)),
                         np.maximum(np.abs(gradient) - alpha, 0))
    relative = float(np.max(violation / np.maximum(1, np.abs(cross).max(0))))
    if relative > solver.get('tol', 1e-7) * 1.01:
        raise ContractError('Signed L1 KKT failure: ' + str(relative))
    return beta, {**qa, 'signed_max_relative_KKT': relative}


def signed_mapping(plan, alpha, zero_tolerance, **solver):
    joint = plan['joint']
    beta, qa = signed_gram(joint['gram'], joint['cross'], alpha, **solver)
    beta[np.abs(beta) <= zero_tolerance] = 0
    weights = beta * joint['ys'][None, :]
    return {'weights': weights, 'intercept': joint['ym'] - joint['xm'] @ weights,
            'fusion': np.empty((0, weights.shape[1])),
            'nnz_per_neuron': np.count_nonzero(weights, axis=0)}, qa


def clinical_metrics(stats, weights=None):
    result = performance(stats, weights)
    w = np.ones(len(stats['truth'])) if weights is None else np.asarray(weights)
    truth, pred = stats['truth'], stats['pred']
    valid = np.isfinite(truth)
    y = np.nan_to_num(truth)
    w = w[:, None] * valid
    tp, tn = (w*y*pred).sum(), (w*(1-y)*(1-pred)).sum()
    fp, fn = (w*(1-y)*pred).sum(), (w*y*(1-pred)).sum()
    fd, md = 2*tp+fp+fn, np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    result.update(pooled_F1=float(2*tp/fd) if fd > 0 else 0.,
                  pooled_MCC=float((tp*tn-fp*fn)/md) if md > 0 else 0.)
    return result


def prepare():
    if (HERE/'protocol.json').exists():
        raise ContractError('Protocol already exists; do not overwrite')
    source_protocol = json.loads((SOURCE/'protocol.json').read_text())
    metadata = json.loads((HERE/'inputs/source_feature_metadata.json').read_text())
    feature = HERE/'inputs/frozen_resnet50_features.npz'
    if sha(feature) != metadata['feature_sha256']:
        raise ContractError('Copied feature cache checksum mismatch')
    if sha(source_protocol['models']['resnet50']['weight']) != metadata['model_sha256']:
        raise ContractError('Frozen diagnostic checkpoint mismatch')
    p = {
        'version': 'Derm7pt-three-mapping-equal-budget-search-20261106',
        'created_UTC': datetime.now(timezone.utc).isoformat(),
        'dataset': 'Derm7pt', 'architecture': 'RN50',
        'model': source_protocol['models']['resnet50'],
        'vocabulary_names': source_protocol['vocabulary_names'],
        'fit_groups': source_protocol['fit_groups'],
        'evaluation_groups': source_protocol['evaluation_groups'],
        'tendencies': source_protocol['tendencies'],
        'methods': {'LE_L1': 'all 23 concepts jointly, signed L1; controlled variant, not legacy greedy LE',
                    'nonnegative_LE': 'all 23 concepts jointly, nonnegative L1',
                    'CRysTal': 'per-category nonnegative L1, nonnegative five-fold OOF learned fusion, refit base models on all fitting rows'},
        'lambda_grid': source_protocol['lambda_grid'], 'trials_per_method_per_fit': 14,
        'CRysTal_regularization': 'one lambda shared by all category regressions and the fusion regression',
        'objective': 'weighted MSE/(2 sum fitting weights) + lambda * L1 coefficients',
        'preprocessing': 'fixed 23 binary concepts; no prevalence filtering, pair transform, whitening or neuron selection; response mean/SD fit within fitting rows/folds only',
        'intercept': 'unpenalized; omitted from concept evidence aggregation',
        'fusion_preprocessing': 'OOF predictor columns standardized on training pool only',
        'primary_readout': 'signed LRP, same frozen cache and original predicted-logit target for all three methods',
        'secondary_readout': 'direct activation, same selected mappings; never used to select hyperparameters',
        'primary_selection': 'highest tuning macro_feature; ties lowest tuning standardized reconstruction MSE, then largest lambda',
        'primary_metric': 'macro feature-level agreement over all seven fixed categories',
        'report_metrics': METRICS + ['micro_feature'],
        'MCC_definitions': 'primary macro_MCC averages seven category-specific binary MCCs; secondary pooled_MCC pools all valid case-category records; zero confusion denominator gives MCC=0',
        'training_resample_seeds': source_protocol['training_resample_seeds'],
        'full_pool_fit': 'additional fit on all 413 training images, five fixed patient folds, selected on tuning only; never choose the best bootstrap run',
        'full_pool_fold_seed': 20261106,
        'bootstrap_draws': 2000, 'bootstrap_seed': 20261106,
        'zero_tolerance': 1e-8, 'solver': source_protocol['solver'],
        'fixed_lambda_sensitivity': 0.001,
        'patient_identity_verified': False,
        'author_assumption_one_image_per_patient': True,
        'split': 'original project case_num lookup; 413 train, 203 tune, 395 fixed test; no cross-split identical bytes',
        'prior_test_results_seen': True,
        'interpretation': 'exploratory rerun after earlier test review; cannot claim an untouched confirmatory test set',
        'outcome_rule': 'no required winning method; preserve every trial and repeated fit; no test-driven parameter/seed/layer/case selection',
        'uncertainty': '2000 shared image-as-patient test bootstrap draws, conditional on the ten fixed training-resample fits; mean and sample SD across fits separately; CIs marginal and unadjusted',
        'classifier_training': False,
        'source_protocol_sha256': sha(SOURCE/'protocol.json'),
        'source_feature_sha256': sha(feature),
    }
    dump(HERE/'protocol.json', p)
    files = list((HERE/'inputs').glob('*')) + list(HERE.glob('*.py')) + [HERE/'protocol.json', SOURCE/'protocol.json', SOURCE/'core.py', Path(p['model']['weight'])]
    dump(HERE/'input_lock.json', {str(f.resolve()): sha(f) for f in files if f.is_file()})
    load_inputs()
    dump(HERE/'status.json', {'state': 'inputs_and_protocol_locked', 'model_training': False})


def load_inputs():
    check_hashes(HERE/'input_lock.json')
    p = json.loads((HERE/'protocol.json').read_text())
    m = pd.read_csv(HERE/'inputs/manifest.csv')
    validate_partition(m)
    ann = pd.read_csv(HERE/'inputs/concept_annotations_aligned.csv').set_index('image_id')
    z = ann.reindex(m.image_id)[p['vocabulary_names']].to_numpy(float)
    data = np.load(HERE/'inputs/frozen_resnet50_features.npz', allow_pickle=False)
    order = pd.Index(data['image_id']).get_indexer(m.image_id)
    if (order < 0).any():
        raise ContractError('Missing feature IDs')
    a, relevance = data['activations'][order].astype(float), data['relevance'][order].astype(float)
    if not np.isfinite(z).all() or not np.isin(z, [0, 1]).all() or not np.isfinite(a).all() or not np.isfinite(relevance).all():
        raise ContractError('Nonfinite or nonbinary inputs')
    if m.groupby('split').size().to_dict() != {'test': 395, 'train': 413, 'tune': 203}:
        raise ContractError('Original split sizes changed')
    return p, m, z, a, relevance


def select(frame):
    return frame.sort_values(['tune_macro_feature', 'tune_normalized_MSE', 'lambda'],
                             ascending=[False, True, False], kind='stable').iloc[0]


def fit():
    p, m, z, a, r = load_inputs()
    if (HERE/'fit_lock.json').exists():
        raise ContractError('Fitting already locked')
    out = HERE/'fitting'
    out.mkdir(exist_ok=False)
    tr, tune = m.split.eq('train').to_numpy(), m.split.eq('tune').to_numpy()
    draws = []
    for repeat, seed in enumerate(p['training_resample_seeds']):
        w, folds, counts, patient_folds = patient_draw(m.loc[tr, 'patient_id'], seed)
        draws.append((repeat, w, folds, counts, patient_folds))
    unique = np.unique(m.loc[tr, 'patient_id'])
    order = np.random.default_rng(p['full_pool_fold_seed']).permutation(len(unique))
    fold = np.empty(len(unique), dtype=int)
    fold[order] = np.arange(len(unique)) % 5
    ix = np.searchsorted(unique, m.loc[tr, 'patient_id'])
    draws.append((-1, np.ones(tr.sum()), fold[ix], dict.fromkeys(unique, 1), dict(zip(unique, fold.tolist()))))
    choices, all_candidates, reproduction = [], [], []
    started = time.time()
    dump(HERE/'status.json', {'state': 'fitting_and_tuning_only', 'test_scored_in_this_rerun': False})
    for repeat, w, folds, counts, pf in draws:
        dest = out/('full_pool' if repeat == -1 else 'repeat_'+str(repeat))
        dest.mkdir()
        pd.DataFrame({'patient_id': list(counts), 'multiplicity': list(counts.values()),
                      'fold': [pf[x] for x in counts]}).to_csv(dest/'draw.csv', index=False)
        plan = prepare_three(z[tr], a[tr], w, folds, p['fit_groups'])
        _, scale = moments(a[tr], w)
        candidates = []
        for trial, alpha in enumerate(sorted(p['lambda_grid'], reverse=True)):
            fitted = solve_three(plan, alpha, zero_tolerance=p['zero_tolerance'], **p['solver'])
            signed, qa = signed_mapping(plan, alpha, p['zero_tolerance'], **p['solver'])
            maps = {'LE_L1': signed, 'nonnegative_LE': fitted['A'], 'CRysTal': fitted['C']}
            dump(dest/('solver_trial_'+str(trial)+'.json'), {'signed_LE': qa, 'positive_and_fusion': fitted['C']['diagnostics']})
            for method, mapping in maps.items():
                path = dest/(method+'_trial_'+str(trial)+'.npz')
                np.savez_compressed(path, **{k: v for k, v in mapping.items() if k != 'diagnostics'})
                stats = case_statistics(r[tune] @ mapping['weights'].T, z[tune], p['evaluation_groups'], p['tendencies'])
                score = clinical_metrics(stats)
                rc = reconstruction(z[tune], a[tune], mapping)
                row = {'repeat': repeat, 'method': method, 'trial': trial, 'lambda': alpha,
                       'weights_path': str(path), 'nnz_mean': float(mapping['nnz_per_neuron'].mean()),
                       'nnz_total': int(mapping['nnz_per_neuron'].sum()),
                       'tune_normalized_MSE': float(np.mean(rc['MSE_by_neuron']/scale**2)),
                       **{'tune_'+k: v for k, v in score.items()}}
                candidates.append(row)
                if repeat >= 0 and method != 'LE_L1':
                    old_name = 'A' if method == 'nonnegative_LE' else 'C'
                    old_path = SOURCE/'fitting/resnet50'/('repeat_'+str(repeat))/(old_name+'_trial_'+str(trial)+'.npz')
                    old = np.load(old_path, allow_pickle=False)
                    reproduction.append({'repeat': repeat, 'method': method, 'trial': trial,
                                         'weights_bit_identical_to_prior_independent_fit': bool(np.array_equal(old['weights'], mapping['weights'])),
                                         'max_abs_weight_difference': float(np.max(np.abs(old['weights']-mapping['weights'])))})
            dump(out/'progress.json', {'repeat': repeat, 'trial': trial, 'lambda': alpha,
                                      'wall_seconds': time.time()-started})
            print('fit', repeat, trial, alpha, 'elapsed', round(time.time()-started, 1), flush=True)
        frame = pd.DataFrame(candidates)
        frame.to_csv(dest/'tuning_candidates.csv', index=False)
        all_candidates.extend(candidates)
        for method in METHODS:
            winner = select(frame[frame.method.eq(method)])
            choices.append(winner.to_dict())
    pd.DataFrame(choices).to_csv(HERE/'selections.csv', index=False)
    pd.DataFrame(all_candidates).to_csv(HERE/'tuning_candidates.csv', index=False)
    pd.DataFrame(reproduction).to_csv(HERE/'prior_fit_reproduction.csv', index=False)
    files = [HERE/'protocol.json', HERE/'input_lock.json', HERE/'selections.csv', HERE/'tuning_candidates.csv',
             *HERE.glob('*.py'), *out.rglob('*.npz'), *out.rglob('draw.csv')]
    dump(HERE/'fit_lock.json', {str(f.resolve()): sha(f) for f in files})
    dump(HERE/'status.json', {'state': 'all_search_and_selections_locked_before_rerun_test_scoring',
                             'trial_count': len(all_candidates), 'selected_fits': len(choices),
                             'prior_test_aware': True})


def mapping_at(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def evaluate():
    check_hashes(HERE/'fit_lock.json')
    p, m, z, a, relevance = load_inputs()
    te = m.split.eq('test').to_numpy()
    tm = m.loc[te].reset_index(drop=True)
    dest = HERE/'results'
    dest.mkdir(exist_ok=False)
    chosen = pd.read_csv(HERE/'selections.csv')
    candidates = pd.read_csv(HERE/'tuning_candidates.csv')
    runs, curves, selected_stats, full_stats = [], [], {method: [] for method in METHODS}, {}
    masks, denominators = [], []
    for _, row in candidates.iterrows():
        repeat, method = int(row['repeat']), row['method']
        mapping = mapping_at(row.weights_path)
        scores = relevance[te] @ mapping['weights'].T
        stats = case_statistics(scores, z[te], p['evaluation_groups'], p['tendencies'])
        perf, rc = clinical_metrics(stats), reconstruction(z[te], a[te], mapping)
        curve = {'repeat': repeat, 'method': method, 'trial': int(row.trial), 'lambda': float(row['lambda']),
                 'nnz_mean': row.nnz_mean, **perf, 'MSE': rc['MSE'], 'R2': rc['R2']}
        curves.append(curve)
        selected = chosen[(chosen['repeat'] == repeat) & chosen.method.eq(method)].iloc[0]
        if int(selected.trial) != int(row.trial):
            continue
        runs.append({**curve, 'readout': 'LRP'})
        label = 'full_pool' if repeat == -1 else 'repeat_'+str(repeat)
        target = dest/method/label
        target.mkdir(parents=True)
        pd.DataFrame(scores, index=tm.image_id, columns=p['vocabulary_names']).to_csv(target/'test_concept_scores.csv.gz', index_label='image_id')
        prediction = []
        for g, name in enumerate(p['evaluation_groups']):
            prediction.extend({'image_id': tm.image_id.iloc[i], 'patient_id': tm.patient_id.iloc[i],
                               'category': name, 'top_concept': p['vocabulary_names'][stats['top'][i,g]],
                               'feature_hit': stats['feature'][i,g], 'truth_malignant': stats['truth'][i,g],
                               'predicted_malignant': stats['pred'][i,g]} for i in range(len(tm)))
        pd.DataFrame(prediction).to_csv(target/'test_case_category_predictions.csv.gz', index=False)
        np.savez_compressed(target/'neuron_mapping.npz', **mapping)
        pd.DataFrame(mapping['weights'], index=p['vocabulary_names'],
                     columns=['neuron_'+str(i) for i in range(a.shape[1])]).to_csv(target/'neuron_weights.csv.gz', index_label='concept')
        for g, name in enumerate(p['evaluation_groups']):
            denominators.append({'method': method, 'repeat': repeat, 'category': name,
                                 'feature_cases': int(np.isfinite(stats['feature'][:,g]).sum()),
                                 'tendency_cases': int(np.isfinite(stats['truth'][:,g]).sum())})
        masks.append((np.isfinite(stats['feature']), np.isfinite(stats['truth'])))
        error = (z[te] @ mapping['weights'] + mapping['intercept'] - a[te])**2
        stats.update(response=a[te], reconstruction_mask=np.ones(te.sum(), dtype=bool), squared_error=error)
        if repeat >= 0:
            selected_stats[method].append((repeat, stats))
        else:
            full_stats[method] = stats
        activation_scores = a[te] @ mapping['weights'].T
        activation_stats = case_statistics(activation_scores, z[te], p['evaluation_groups'], p['tendencies'])
        runs.append({**curve, **clinical_metrics(activation_stats), 'readout': 'activation_secondary'})
    if not all(np.array_equal(masks[0][j], mask[j]) for mask in masks for j in [0,1]):
        raise ContractError('Method-dependent evaluation denominators')
    runframe = pd.DataFrame(runs)
    runframe.to_csv(dest/'selected_runs.csv', index=False)
    pd.DataFrame(curves).to_csv(dest/'all_lambda_test_curves.csv', index=False)
    pd.DataFrame(denominators).to_csv(dest/'fixed_evaluation_denominators.csv', index=False)
    repeated = runframe[runframe['repeat'].ge(0)]
    repeated.groupby(['readout','method'])[METRICS+['nnz_mean']].agg(['mean','std','count']).to_csv(dest/'method_mean_SD.csv')
    runframe[runframe['repeat'].eq(-1)].to_csv(dest/'full_pool_selected_test_results.csv', index=False)
    fixed = pd.DataFrame(curves)
    fixed[fixed['lambda'].eq(p['fixed_lambda_sensitivity']) & fixed['repeat'].ge(0)].groupby('method')[METRICS+['nnz_mean']].agg(['mean','std','count']).to_csv(dest/'fixed_lambda_0.001_mean_SD.csv')
    bootstrap(selected_stats, tm.patient_id.to_numpy(), p, dest)
    for method in METHODS:
        subset = chosen[chosen.method.eq(method)]
        print('Selected lambdas', method, subset[['repeat','lambda','tune_macro_feature']].to_dict('records'), flush=True)
    check_hashes(HERE/'fit_lock.json')
    dump(HERE/'status.json', {'state': 'evaluation_complete', 'test_images': int(te.sum()),
                             'identical_evaluation_masks': True, 'selected_runs': len(runframe),
                             'all_test_curve_rows': len(curves), 'prior_test_aware': True})


def boot_clinical(stats, weights):
    feature = stats['feature']
    den = weights @ np.isfinite(feature).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        fa = ((weights @ np.nan_to_num(feature))/den).mean(1)
    y, pred = np.nan_to_num(stats['truth']), stats['pred']
    valid = np.isfinite(stats['truth'])
    tp = weights @ (valid*y*pred)
    tn = weights @ (valid*(1-y)*(1-pred))
    fp = weights @ (valid*(1-y)*pred)
    fn = weights @ (valid*y*(1-pred))
    n = tp+tn+fp+fn
    with np.errstate(divide='ignore', invalid='ignore'):
        acc = ((tp+tn)/n).mean(1)
        fd = 2*tp+fp+fn
        f1 = np.divide(2*tp,fd,out=np.zeros_like(tp),where=fd>0)
        md = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        mcc = np.divide(tp*tn-fp*fn,md,out=np.zeros_like(tp),where=md>0)
        f1[n==0], mcc[n==0] = np.nan, np.nan
        stp, stn, sfp, sfn = (x.sum(1) for x in [tp,tn,fp,fn])
        pfd = 2*stp+sfp+sfn
        pf1 = np.divide(2*stp,pfd,out=np.zeros_like(stp),where=pfd>0)
        pmd = np.sqrt((stp+sfp)*(stp+sfn)*(stn+sfp)*(stn+sfn))
        pmcc = np.divide(stp*stn-sfp*sfn,pmd,out=np.zeros_like(stp),where=pmd>0)
    return np.column_stack([fa,acc,f1.mean(1),mcc.mean(1),pf1,pmcc])


def bootstrap(stats, patient_ids, p, dest):
    unique = np.unique(patient_ids)
    weights = np.random.default_rng(p['bootstrap_seed']).multinomial(len(unique), np.full(len(unique),1/len(unique)), size=p['bootstrap_draws'])[:,np.searchsorted(unique,patient_ids)]
    ordered = {m: [s for _,s in sorted(stats[m])] for m in METHODS}
    wn = weights/weights.sum(1)[:,None]
    centered = ordered['CRysTal'][0]['response'] - ordered['CRysTal'][0]['response'].mean(0)
    variance = wn @ centered**2 - (wn @ centered)**2
    defined = variance > 1e-12
    contrasts, differences = [], []
    for comparator in ['LE_L1','nonnegative_LE']:
        left, right = ordered['CRysTal'], ordered[comparator]
        boot = np.mean([boot_clinical(a,weights)-boot_clinical(b,weights) for a,b in zip(left,right)],axis=0)
        error = np.mean([a['squared_error']-b['squared_error'] for a,b in zip(left,right)],axis=0)
        mse_by_neuron = wn @ error
        mse = mse_by_neuron.mean(1)
        rr = np.divide(-mse_by_neuron,variance,out=np.zeros_like(variance),where=defined)
        r2 = np.divide(rr.sum(1),defined.sum(1),out=np.full(len(weights),np.nan),where=defined.sum(1)>0)
        boot = np.column_stack([boot,mse,r2])
        points = []
        for repeat,(a,b) in enumerate(zip(left,right)):
            ma,mb = clinical_metrics(a),clinical_metrics(b)
            err = a['squared_error']-b['squared_error']
            v = a['response'].var(0)
            row = [ma[k]-mb[k] for k in CLINICAL]+[err.mean(),(-err.mean(0)[v>1e-12]/v[v>1e-12]).mean()]
            points.append(row)
            differences.append({'contrast': 'CRysTal-minus-'+comparator,'repeat':repeat,**dict(zip(METRICS,row))})
        points = np.asarray(points)
        for j,metric in enumerate(METRICS):
            finite = np.isfinite(boot[:,j])
            ci = np.quantile(boot[finite,j],[.025,.975]) if finite.mean() >= .95 else [np.nan,np.nan]
            contrasts.append({'contrast':'CRysTal-minus-'+comparator,'metric':metric,
                              'paired_mean':float(points[:,j].mean()),'paired_SD':float(points[:,j].std(ddof=1)),
                              'ci95_low':float(ci[0]),'ci95_high':float(ci[1]),
                              'bootstrap_draws':len(weights),'finite_bootstrap_fraction':float(finite.mean()),
                              'positive_repeats':int((points[:,j]>1e-12).sum()),
                              'negative_repeats':int((points[:,j]<-1e-12).sum())})
        np.savez_compressed(dest/('CRysTal-minus-'+comparator+'_bootstrap.npz'),mean_paired_differences=boot,metrics=np.asarray(METRICS))
    pd.DataFrame(contrasts).to_csv(dest/'paired_contrasts_CI.csv',index=False)
    pd.DataFrame(differences).to_csv(dest/'paired_repeat_differences.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare','fit','evaluate'])
    args = parser.parse_args()
    {'prepare':prepare,'fit':fit,'evaluate':evaluate}[args.phase]()
