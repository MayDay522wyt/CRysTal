"""Read-only source/decision audit. Never fits models or changes source labels."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
INPUT = ROOT / 'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/inputs'
RESULTS = ROOT / 'revision_experiment/Derm7pt_Rank_Rare_20261109/results'
DATA = Path('/export/home/wuyueting/skin_data/Derm7pt')

NATIVE = {
    'pigment network': ('pigment_network', {
        'absent': 'no pigment network', 'typical': 'typical pigment network',
        'atypical': 'atypical pigment network'}),
    'streaks': ('streaks', {
        'absent': 'no streaks', 'regular': 'regular streaks', 'irregular': 'irregular streaks'}),
    'pigmentation': ('pigmentation', {
        'absent': 'no pigmentation', 'diffuse regular': 'diffuse regular pigmentation',
        'localized regular': 'focal regular pigmentation',
        'diffuse irregular': 'diffuse irregular pigmentation',
        'localized irregular': 'focal irregular pigmentation'}),
    'regression structures': ('regression_structures', {
        'absent': 'no regression', 'blue areas': 'blue regression areas',
        'white areas': 'white regression areas', 'combinations': 'mixed regression areas'}),
    'dots and globules': ('dots_and_globules', {
        'absent': 'no dots/globules', 'regular': 'regular dots/globules',
        'irregular': 'irregular dots/globules'}),
    'blue-whitish veil': ('blue_whitish_veil', {
        'absent': 'no blue-white veil', 'present': 'blue-white veil'}),
    'vascular structures': ('vascular_structures', {
        'absent': 'no vessels', 'arborizing': 'regular vessels', 'comma': 'regular vessels',
        'hairpin': 'regular vessels', 'within regression': 'regular vessels', 'wreath': 'regular vessels',
        'dotted': 'atypical vessels', 'linear irregular': 'atypical vessels'}),
}


def stem(value):
    return Path(str(value)).stem.lower()


def main():
    vocab = pd.read_csv(INPUT / 'vocabulary.csv')
    concepts = vocab.concept.tolist()
    tendency = vocab.tendency.to_numpy(int)
    groups = {g: np.flatnonzero(vocab.fit_group.eq(g).to_numpy())
              for g in vocab.fit_group.unique()}
    categories = list(groups)
    manifest = pd.read_csv(INPUT / 'manifest.csv')
    aligned = pd.read_csv(INPUT / 'concept_annotations_aligned.csv').set_index('image_id')
    meta = pd.read_csv(DATA / 'meta/meta.csv')
    one = pd.read_csv(DATA / 'derm7pt_v2_onehot.7cat.csv')
    meta['key'] = meta.derm.map(stem)
    one['key'] = one.pic.map(stem)
    assert not meta.key.duplicated().any() and not one.key.duplicated().any()
    assert set(meta.key) == set(one.key)
    one = one.set_index('key').loc[meta.key].reset_index()
    a = aligned.loc[manifest.image_id, concepts].to_numpy(float)
    raw = one[concepts].to_numpy(float)
    raw_by_key = pd.DataFrame(raw, index=meta.key, columns=concepts)
    aligned_matches_raw = np.array_equal(a, raw_by_key.loc[manifest.image_id.map(stem)].to_numpy())
    config = json.loads((DATA / 'derm7pt_v2_bm_feature.json').read_text())
    encoded = {c: sign for sign, name in [(1, 'Malignant'), (-1, 'Benign'), (0, 'Neutral')]
               for c in config['feature_classification'][name]}
    all_config_concepts = [c for v in config['feature_classification'].values() for c in v]
    assert len(set(all_config_concepts)) == len(all_config_concepts)
    assert set(encoded) == set(concepts)
    assert all(encoded[c] == t for c, t in zip(concepts, tendency))
    assert set(NATIVE) == set(groups)
    mapping_rows = []
    mismatch_rows = []
    onehot_bad = 0
    expected_positive = []
    for group, ix in groups.items():
        native_column, conversion = NATIVE[group]
        assert set(meta[native_column]) == set(conversion)
        expected = meta[native_column].map(conversion).to_numpy()
        block = raw[:, ix]
        valid = np.isin(block, [0., 1.]).all(1) & (block.sum(1) == 1)
        onehot_bad += int((~valid).sum())
        observed = np.asarray(concepts)[ix[np.argmax(block, axis=1)]]
        for j in np.flatnonzero((observed != expected) | ~valid):
            mismatch_rows.append(dict(image_id=stem(meta.derm.iloc[j]), case_num=int(meta.case_num.iloc[j]),
                category=group, native_value=meta[native_column].iloc[j],
                official_grouped_concept=expected[j], observed_concept=observed[j],
                official_grouped_tendency=encoded[expected[j]], observed_tendency=encoded[observed[j]],
                onehot_valid=bool(valid[j])))
        expected_positive.append(np.array([encoded[c] == 1 for c in expected]))
        for native_state, concept in conversion.items():
            mask = meta[native_column].eq(native_state)
            mapping_rows.append(dict(category=group, native_column=native_column, native_state=native_state,
                concept=concept, tendency=encoded[concept], source_cases=int(mask.sum())))

    # Source seven-point scores: PN/BWV/VS have weight 2; the other four have weight 1.
    weights = np.array([2 if g in {'pigment network', 'blue-whitish veil', 'vascular structures'} else 1
                        for g in categories])
    recomputed_score = np.stack(expected_positive, 1) @ weights
    score_diff = recomputed_score != meta.seven_point_score.to_numpy()
    score_rows = meta.loc[score_diff, ['case_num', 'derm', 'seven_point_score']].copy()
    score_rows['recomputed_checklist_score'] = recomputed_score[score_diff]
    current_positive = np.stack([(raw[:, ix] @ (tendency[ix] == 1)) > 0 for ix in groups.values()], 1)
    current_score = current_positive @ weights
    current_score_diff = current_score != meta.seven_point_score.to_numpy()
    current_score_rows = meta.loc[current_score_diff, ['case_num', 'derm', 'seven_point_score']].copy()
    current_score_rows['score_implied_by_current_mapping'] = current_score[current_score_diff]
    split_lookup = manifest.assign(key=manifest.image_id.map(stem)).set_index('key').split.to_dict()
    for row in mismatch_rows:
        row['split'] = split_lookup[row['image_id']]
    discrepancy_splits = pd.Series([r['split'] for r in mismatch_rows]).value_counts().to_dict()

    zpath = RESULTS / 'view_0_all_selected_predictions.npz'
    z = np.load(zpath, allow_pickle=False)
    assert z['concepts'].tolist() == concepts and z['categories'].tolist() == categories
    assert z['keep_concepts'].all() and not z['removed_reference'].any()
    ids = z['image_id'].tolist()
    assert set(ids) == set(manifest.loc[manifest.split.eq('test'), 'image_id'])
    labels = aligned.loc[ids, concepts].to_numpy(float)
    truth = np.stack([ix[np.argmax(labels[:, ix], 1)] for ix in groups.values()], 1)
    truth_tendency = tendency[truth]
    selected = z['repeats'] >= 0
    assert z['repeats'][selected].tolist() == list(range(10))
    variants = z['variants'].tolist()
    names = ['CR_response_only__fixed_control', 'LE_same_vocab__fixed_control', 'all_rank__balanced']
    tops = {v: z['top_concept_index'][selected, variants.index(v)] for v in names}
    states = {}
    invalid = {}
    for name, top in tops.items():
        feature = top == truth[None]
        tend = tendency[top] == truth_tendency[None]
        invalid[name] = int((feature & ~tend).sum())
        states[name] = np.where(feature, 0, np.where(tend, 1, 2))
    labels3 = ['exact_feature_correct', 'feature_wrong_same_tendency', 'opposite_tendency_wrong']
    transitions = []
    per_category = []
    summaries = []
    newname = 'all_rank__balanced'
    for oldname in names[:2]:
        old = states[oldname]
        new = states[newname]
        for g in range(len(categories) + 1):
            group = categories[g] if g < len(categories) else 'ALL'
            oldg = old[:, :, g] if g < len(categories) else old
            newg = new[:, :, g] if g < len(categories) else new
            for i in range(3):
                for j in range(3):
                    transitions.append(dict(baseline=oldname, variant=newname, category=group,
                        old_state=labels3[i], new_state=labels3[j],
                        count=int(((oldg == i) & (newg == j)).sum()), repeated_category_case_rows=oldg.size))
            row = dict(baseline=oldname, variant=newname, category=group,
                repeated_category_case_rows=oldg.size,
                feature_before=float((oldg == 0).mean()), feature_after=float((newg == 0).mean()),
                tendency_before=float((oldg != 2).mean()), tendency_after=float((newg != 2).mean()),
                feature_gain_count=int(((oldg != 0) & (newg == 0)).sum()),
                feature_loss_count=int(((oldg == 0) & (newg != 0)).sum()),
                tendency_gain_count=int(((oldg == 2) & (newg != 2)).sum()),
                tendency_loss_count=int(((oldg != 2) & (newg == 2)).sum()),
                same_tendency_feature_repair_count=int(((oldg == 1) & (newg == 0)).sum()),
                same_tendency_feature_regression_count=int(((oldg == 0) & (newg == 1)).sum()))
            row['feature_change_pp'] = 100 * (row['feature_after'] - row['feature_before'])
            row['tendency_change_pp'] = 100 * (row['tendency_after'] - row['tendency_before'])
            (per_category if g < len(categories) else summaries).append(row)

    counts = []
    train_ids = manifest.loc[manifest.split.eq('train'), 'image_id']
    train_labels = aligned.loc[train_ids, concepts]
    for i, c in enumerate(concepts):
        counts.append(dict(concept=c, category=vocab.fit_group.iloc[i], tendency=int(tendency[i]),
            training_positive_cases=int(train_labels[c].sum()), test_positive_cases=int(labels[:, i].sum())))
    prevalence = pd.DataFrame([dict(category=g, test_cases=len(ids),
        tendency_positive_cases=int((truth_tendency[:, j] == 1).sum()),
        tendency_negative_cases=int((truth_tendency[:, j] == -1).sum()),
        constant_majority_accuracy=float(max((truth_tendency[:, j] == 1).mean(),
                                            (truth_tendency[:, j] == -1).mean())))
        for j, g in enumerate(categories)])
    summary = dict(
        status='DISCREPANCIES_FOUND' if mismatch_rows else 'NO_CONVERSION_DISCREPANCY_FOUND',
        scope='Full 23 concepts; locked balanced auxiliary strategy; all 10 paired repeats; fixed 395 test images',
        source_cases=len(meta), source_category_case_rows=len(meta) * len(groups),
        metadata_onehot_conversion_mismatches=len(mismatch_rows), invalid_onehot_group_rows=onehot_bad,
        aligned_annotation_matches_v2_onehot=bool(aligned_matches_raw),
        vocabulary_tendency_matches_v2_json=True, explicit_neutral_concepts=int((tendency == 0).sum()),
        source_checklist_score_disagreements=int(score_diff.sum()),
        current_mapping_implied_checklist_score_disagreements=int(current_score_diff.sum()),
        conversion_discrepancy_split_counts=discrepancy_splits,
        official_reference='https://github.com/jeremykawahara/derm7pt/blob/master/derm7pt/dataset.py',
        official_reference_rule='Derm7PtDatasetGroupInfrequent.vascular_structures: within regression is REG, score 0',
        local_conversion_source=str(DATA / 'data_process.ipynb'),
        local_conversion_rule='Cell 3: vascular_map[within regression] = atypical vessels',
        interpretation='A grouping definition differs from the dataset author implementation. '
            'This is not evidence that the native expert observation is wrong. '
            'The reason for departing from the official grouping must be confirmed by the authors. '
            'Original labels, models and predictions were not changed or re-evaluated under corrected labels.',
        feature_correct_but_tendency_wrong=invalid, aggregate_comparisons=summaries,
        warning='Repeated category-case rows are paired repeated decisions, not independent patients. '
                'The audit establishes conversion consistency, not clinical truth. '
                'Tendency is derived from the same concept label; it is not independent reader annotation. '
                'Zero checklist contribution must not be equated with benign diagnosis.',
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in [
            DATA / 'meta/meta.csv', DATA / 'derm7pt_v2_onehot.7cat.csv',
            DATA / 'derm7pt_v2_bm_feature.json', DATA / 'data_process.ipynb', INPUT / 'vocabulary.csv',
            INPUT / 'concept_annotations_aligned.csv', INPUT / 'manifest.csv', zpath]},
    )
    frames = {
        'native_to_concept': pd.DataFrame(mapping_rows),
        'conversion_mismatches': pd.DataFrame(mismatch_rows, columns=[
            'image_id', 'case_num', 'split', 'category', 'native_value', 'official_grouped_concept',
            'observed_concept', 'official_grouped_tendency', 'observed_tendency', 'onehot_valid']),
        'score_disagreements': score_rows,
        'current_implied_score_diff': current_score_rows,
        'decision_transitions': pd.DataFrame(transitions),
        'category_changes': pd.DataFrame(per_category),
        'aggregate_changes': pd.DataFrame(summaries),
        'concept_counts': pd.DataFrame(counts),
        'test_tendency_prevalence': prevalence,
    }
    for name, frame in frames.items():
        frame.to_csv(HERE / (name + '.csv'), index=False)
    with pd.ExcelWriter(HERE / 'Derm7pt_feature_tendency核对.xlsx') as writer:
        for name, frame in frames.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
    (HERE / 'audit_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    # Reconcile independent count-based metrics with the previously frozen report.
    frozen = pd.read_csv(RESULTS / 'mean_SD.csv')
    for name in names:
        ref = frozen.loc[(frozen.view == 0) & (frozen.scope == 'full_reference') & (frozen.variant == name)].iloc[0]
        assert abs(float((states[name] == 0).mean()) - ref.macro_feature_mean) < 1e-12
        assert abs(float((states[name] != 2).mean()) - ref.macro_tendency_mean) < 1e-12
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('CATEGORY CHANGES:')
    print(frames['category_changes'].to_string(index=False))
    print('PREVALENCE:')
    print(prevalence.to_string(index=False))
    assert onehot_bad == 0 and aligned_matches_raw
    assert all(v == 0 for v in invalid.values())


if __name__ == '__main__':
    main()
