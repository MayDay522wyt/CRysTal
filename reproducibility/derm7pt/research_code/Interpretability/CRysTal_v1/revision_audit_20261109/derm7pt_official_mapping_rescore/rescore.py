"""Sensitivity re-scoring only: official vascular grouping, frozen predictions."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / 'revision_experiment/Derm7pt_Rank_Rare_20261109/results'
INPUT = ROOT / 'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/inputs'
DATA = Path('/export/home/wuyueting/skin_data/Derm7pt')
CORE = ROOT / 'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/shared_core.py'
AUDIT = HERE.parent / 'derm7pt_feature_tendency_explanation/audit.py'
METRICS = ['macro_feature', 'macro_tendency', 'macro_F1', 'macro_MCC']
VARIANTS = ['LE_same_vocab__fixed_control', 'CR_response_only__fixed_control', 'all_rank__balanced']


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boot(states, counts):
    # Every bootstrap draw resamples the same images in every method and repeat.
    r, n, g = np.stack([s['feature'] for s in states]).shape
    def aggregate(value):
        return (counts @ value.transpose(1, 0, 2).reshape(n, r * g)).reshape(len(counts), r, g)
    hit = np.stack([s['feature'] for s in states])
    truth = np.stack([s['truth'] for s in states])
    pred = np.stack([s['pred'] for s in states])
    assert np.isfinite(hit).all() and np.isfinite(truth).all()
    den = aggregate(np.ones_like(hit))
    tp = aggregate(truth * pred)
    tn = aggregate((1 - truth) * (1 - pred))
    fp = aggregate((1 - truth) * pred)
    fn = aggregate(truth * (1 - pred))
    fden = 2 * tp + fp + fn
    mden = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    f1 = np.divide(2 * tp, fden, out=np.zeros_like(tp), where=fden > 0)
    mcc = np.divide(tp * tn - fp * fn, mden, out=np.zeros_like(tp), where=mden > 0)
    return dict(macro_feature=(aggregate(hit) / den).mean((1, 2)),
                macro_tendency=((tp + tn) / den).mean((1, 2)),
                macro_F1=f1.mean((1, 2)), macro_MCC=mcc.mean((1, 2)))


def main():
    sources = [CORE, AUDIT, INPUT / 'vocabulary.csv', INPUT / 'manifest.csv',
               INPUT / 'concept_annotations_aligned.csv', DATA / 'meta/meta.csv',
               RESULTS / 'view_0_all_selected_predictions.npz', RESULTS / 'bootstrap_draws.npz',
               RESULTS / 'per_repeat_metrics.csv']
    hashes = {str(p): sha(p) for p in sources}
    plan = dict(
        analysis='Exploratory reference-label sensitivity analysis; NO re-fitting or re-selection',
        dataset='Derm7pt', backbone='ResNet-50', original_split='413/203/395, unchanged',
        prediction_vocabulary='Full 23 concepts, unchanged; not the reduced 3-class pigmentation/2-class regression task',
        only_conversion_change='vascular_structures: within regression -> regular vessels (tendency -1), '
                               'instead of atypical vessels (+1)',
        official_reference='https://github.com/jeremykawahara/derm7pt/blob/master/derm7pt/dataset.py',
        official_rule='Derm7PtDatasetGroupInfrequent.vascular_structures REG: includes within regression; score=0',
        variants=VARIANTS, repeats=list(range(10)), full_pool_repeat_reported_separately=-1,
        metrics=METRICS, comparisons=['CR_response_only - LE', 'all_rank__balanced - LE'],
        bootstrap_draws=2000, bootstrap_unit='Image treated as one patient, as previously instructed',
        bootstrap_rule='Reuse the existing paired draws across all methods and repeats; conditional on fixed fitted models',
        selection='Use previously locked all_rank__balanced; do not choose a new family/seed/threshold/readout',
        limitations='Training concepts and tune selections used the old mapping; '
                    'this is not a fully corrected-label training/tuning/evaluation experiment. '
                    'The existing split is retained, not replaced with the official index interpretation.',
        source_sha256=hashes,
    )
    (HERE / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    c = module('official_rescore_stable_core', CORE)
    a = module('official_mapping_rules', AUDIT)
    v = pd.read_csv(INPUT / 'vocabulary.csv')
    concepts = v.concept.tolist()
    groups = {g: np.flatnonzero(v.fit_group.eq(g).to_numpy()) for g in v.fit_group.unique()}
    tendencies = v.tendency.to_numpy(int)
    meta = pd.read_csv(DATA / 'meta/meta.csv')
    meta['key'] = meta.derm.map(a.stem)
    assert not meta.key.duplicated().any()
    manifest = pd.read_csv(INPUT / 'manifest.csv')
    labels_old = pd.read_csv(INPUT / 'concept_annotations_aligned.csv').set_index('image_id')
    bank = np.load(RESULTS / 'view_0_all_selected_predictions.npz', allow_pickle=False)
    ids = bank['image_id']
    assert bank['concepts'].tolist() == concepts
    assert bank['categories'].tolist() == list(groups)
    assert set(ids) == set(manifest.loc[manifest.split.eq('test'), 'image_id'])
    assert bank['repeats'].tolist() == [-1, *range(10)]
    official = np.zeros((len(meta), len(concepts)), dtype=float)
    for group, ix in groups.items():
        column, rule = a.NATIVE[group]
        chosen = meta[column].map(rule)
        assert chosen.notna().all()
        ci = np.array([concepts.index(name) for name in chosen])
        assert np.isin(ci, ix).all()
        official[np.arange(len(meta)), ci] = 1.
    official_df = pd.DataFrame(official, index=meta.key, columns=concepts)
    official_aligned = official_df.loc[manifest.image_id.map(a.stem)].to_numpy()
    previous_aligned = labels_old.loc[manifest.image_id, concepts].to_numpy(float)
    changed_groups = np.stack([(official_aligned[:, ix] != previous_aligned[:, ix]).any(1)
                               for ix in groups.values()], 1)
    assert int(changed_groups.sum()) == 46
    affected = []
    for i, j in zip(*np.where(changed_groups)):
        ix = list(groups.values())[j]
        oi = ix[previous_aligned[i, ix].argmax()]
        ni = ix[official_aligned[i, ix].argmax()]
        affected.append(dict(image_id=manifest.image_id.iloc[i], split=manifest.split.iloc[i],
            category=list(groups)[j], old_concept=concepts[oi], official_concept=concepts[ni],
            old_tendency=int(tendencies[oi]), official_tendency=int(tendencies[ni])))
    official_test = official_df.loc[[a.stem(i) for i in ids]].to_numpy()
    old_test = labels_old.loc[ids, concepts].to_numpy(float)
    labels_by_scope = {'previous_mapping': old_test, 'official_vascular_mapping': official_test}
    pd.DataFrame(official_test, columns=concepts).assign(image_id=ids).to_csv(HERE / 'official_test_reference_copy.csv', index=False)
    countfile = np.load(RESULTS / 'bootstrap_draws.npz', allow_pickle=False)
    np.testing.assert_array_equal(countfile['case_ids'], ids)
    counts = countfile['counts']
    assert counts.shape == (2000, 395) and (counts.sum(1) == 395).all()
    original_runs = pd.read_csv(RESULTS / 'per_repeat_metrics.csv')
    points, per_category, cases, states = [], [], [], {}
    source_index = bank['variants'].tolist()
    for mapping, target in labels_by_scope.items():
        expected_top = np.stack([ix[np.argmax(target[:, ix], axis=1)] for ix in groups.values()], 1)
        for name in VARIANTS:
            for ri, repeat in enumerate(bank['repeats']):
                score = bank['ranking_scores'][ri, source_index.index(name)]
                st = c.case_statistics(score, target, groups, tendencies)
                np.testing.assert_array_equal(st['top'], bank['top_concept_index'][ri, source_index.index(name)])
                np.testing.assert_array_equal(st['feature'], st['top'] == expected_top)
                np.testing.assert_array_equal(st['truth'], tendencies[expected_top] == 1)
                assert not ((st['feature'] == 1) & (st['truth'] != st['pred'])).any()
                states[mapping, name, int(repeat)] = st
                value = c.performance(st)
                original = original_runs.loc[(original_runs['view'] == 0) &
                    (original_runs.scope == 'full_reference') & (original_runs.variant == name) &
                    (original_runs['repeat'] == repeat)].iloc[0]
                if mapping == 'previous_mapping':
                    for metric in METRICS:
                        np.testing.assert_allclose(value[metric], original[metric], atol=1e-12, rtol=0)
                points.append(dict(mapping=mapping, variant=name, repeat=int(repeat),
                    test_images=len(ids), category_case_rows=target.shape[0] * len(groups),
                    frozen_model_R2_original_inputs=original.encoder_R2,
                    frozen_model_MSE_original_inputs=original.encoder_MSE,
                    **{metric: value[metric] for metric in METRICS}))
                for j, category in enumerate(groups):
                    truth, pred = st['truth'][:, j], st['pred'][:, j]
                    tp, tn = int((truth * pred).sum()), int(((1 - truth) * (1 - pred)).sum())
                    fp, fn = int(((1 - truth) * pred).sum()), int((truth * (1 - pred)).sum())
                    md = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                    per_category.append(dict(mapping=mapping, variant=name, repeat=int(repeat), category=category,
                        feature=float(st['feature'][:, j].mean()), tendency=float((truth == pred).mean()),
                        F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                        MCC=(tp * tn - fp * fn) / md if md else 0., TP=tp, TN=tn, FP=fp, FN=fn))
                    cases.append(pd.DataFrame(dict(mapping=mapping, variant=name, repeat=int(repeat),
                        image_id=ids, category=category, predicted_concept=np.asarray(concepts)[st['top'][:, j]],
                        reference_concept=np.asarray(concepts)[expected_top[:, j]],
                        feature_hit=st['feature'][:, j], reference_tendency=truth,
                        predicted_tendency=pred, tendency_hit=truth == pred)))
    points = pd.DataFrame(points)
    point_lookup = points.set_index(['mapping', 'variant', 'repeat'])
    summary = []
    for (mapping, name), rows in points[points['repeat'] >= 0].groupby(['mapping', 'variant']):
        record = dict(mapping=mapping, variant=name, repeats=len(rows))
        for metric in METRICS:
            record[metric + '_mean'] = float(rows[metric].mean())
            record[metric + '_SD'] = float(rows[metric].std(ddof=1))
        summary.append(record)
    boots, bootstrap_rows = {}, {}
    pairs = []
    for mapping in labels_by_scope:
        for name in VARIANTS:
            boots[mapping, name] = boot([states[mapping, name, i] for i in range(10)], counts)
            for metric in METRICS:
                bootstrap_rows[mapping + '::' + name + '::' + metric] = boots[mapping, name][metric]
        for name in VARIANTS[1:]:
            for metric in METRICS:
                delta = np.array([point_lookup.loc[(mapping, name, i), metric] -
                                  point_lookup.loc[(mapping, VARIANTS[0], i), metric] for i in range(10)])
                draws = boots[mapping, name][metric] - boots[mapping, VARIANTS[0]][metric]
                q = np.quantile(draws, [.025, .975, .00625, .99375])
                pairs.append(dict(mapping=mapping, variant=name, baseline=VARIANTS[0], metric=metric,
                    paired_mean=float(delta.mean()), paired_SD=float(delta.std(ddof=1)),
                    positive_repeats=int((delta > 1e-12).sum()), negative_repeats=int((delta < -1e-12).sum()),
                    CI95_low=float(q[0]), CI95_high=float(q[1]),
                    simultaneous4_low=float(q[2]), simultaneous4_high=float(q[3]), bootstrap_draws=2000))
    pd.DataFrame(bootstrap_rows).to_csv(HERE / 'bootstrap_metric_distributions.csv.gz', index=False)
    tables = dict(
        notes=pd.DataFrame([dict(item=k, description=json.dumps(val, ensure_ascii=False) if isinstance(val, (list, dict)) else str(val))
                            for k, val in plan.items()]),
        mean_SD=pd.DataFrame(summary), paired_differences_CI=pd.DataFrame(pairs),
        per_repeat_metrics=points[points['repeat'] >= 0], full_training_pool=points[points['repeat'] == -1],
        per_category_metrics=pd.DataFrame(per_category), affected_references=pd.DataFrame(affected))
    with pd.ExcelWriter(HERE / 'Derm7pt_官方血管归并_冻结预测重评分.xlsx', engine='openpyxl') as writer:
        for name, table in tables.items():
            table.to_csv(HERE / (name + '.csv'), index=False)
            table.to_excel(writer, sheet_name=name, index=False)
            writer.sheets[name].freeze_panes = 'A2'
    pd.concat(cases, ignore_index=True).to_csv(HERE / 'case_decisions.csv.gz', index=False)
    # Independently verify several shared paired draws by the point-metric routine.
    checked = 0
    for mapping in labels_by_scope:
        for name in VARIANTS:
            for b in [0, 1, 19, 1999]:
                manual = {m: [] for m in METRICS}
                for i in range(10):
                    point = c.performance(states[mapping, name, i], counts[b])
                    for metric in METRICS:
                        manual[metric].append(point[metric])
                for metric in METRICS:
                    np.testing.assert_allclose(np.mean(manual[metric]), boots[mapping, name][metric][b], atol=1e-12, rtol=0)
                    checked += 1
    for path, expected in hashes.items():
        assert sha(Path(path)) == expected, path
    report = dict(status='PASS', original_metric_rows_reproduced=33,
        original_reference_cases=1011, all_reference_conversion_changes=len(affected),
        affected_by_split=pd.DataFrame(affected).split.value_counts().to_dict(),
        frozen_test_images=len(ids), repeated_runs=10, shared_paired_bootstrap_draws=2000,
        independent_bootstrap_values_checked=checked, source_hashes_unchanged=True,
        no_fitting_or_retuning=True, caveat=plan['limitations'])
    (HERE / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (HERE / '说明.txt').write_text(
        '本分析只将within regression按照作者代码归入regular vessels，保留原23概念与既有划分。\n'
        '固定395张测试图，10次原配对重采样，使用已锁定原CRysTal、排序辅助主策略与固定lambda=0.001的有符号LE。\n'
        '2000次原共享图像单位配对bootstrap；每张图作为一个患者，条件于这些固定模型。\n'
        '仅重评参考标签，未修改原始数据或预测，未重新训练或调参。训练与调参用过旧标签，因此不能当作统一官方标签后完整重跑。\n'
        '这不是作者缩减Pigmentation/Regression类别数后的任务，也未换成作者官方索引解释的数据划分。\n'
        '原输入下的神经元重建指标只保留为来源说明，不解释成修正概念输入后的重建指标。\n')
    print('OFFICIAL VASCULAR MAPPING: TEN-REPEAT MEAN AND SD')
    print(tables['mean_SD'][tables['mean_SD'].mapping.eq('official_vascular_mapping')].to_string(index=False))
    print('OFFICIAL VASCULAR MAPPING: PAIRED DIFFERENCES VS FIXED LE')
    print(tables['paired_differences_CI'][tables['paired_differences_CI'].mapping.eq('official_vascular_mapping')].to_string(index=False))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
