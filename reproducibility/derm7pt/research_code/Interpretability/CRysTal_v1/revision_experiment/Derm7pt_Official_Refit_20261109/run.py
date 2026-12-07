"""Official vascular-label correction, paired mapping-only refits and locked evaluation."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RANK = ROOT / 'revision_experiment/Derm7pt_Rank_Rare_20261109'
sys.path.insert(0, str(RANK))
from common import d, alpha_core, rank_key
from rank_optimizer import solve


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


RULE_PATH = ROOT / 'revision_audit_20261109/derm7pt_feature_tendency_explanation/audit.py'
ranking_design = module('official_refit_rank_prepare', RANK / 'prepare.py').ranking_design
rules = module('official_refit_label_rules', RULE_PATH)
rescore = module('official_refit_boot_reference', ROOT / 'revision_audit_20261109/derm7pt_official_mapping_rescore/rescore.py')
METRICS = ['macro_tendency', 'macro_feature', 'macro_MCC', 'macro_F1', 'macro_balanced_accuracy']
NAMES = ['LE_fixed', 'CR_response_only', 'CR_aux_tendency_first', 'CR_aux_balanced']


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def lock(path, files):
    dump(path, {str(p.resolve()): d.sha(p) for p in files})


def load():
    p, manifest, old, activation, relevance, train = d.load_resource('Derm7pt', 'resnet50')
    meta = pd.read_csv(rules.DATA / 'meta/meta.csv')
    meta['key'] = meta.derm.map(rules.stem)
    assert not meta.key.duplicated().any()
    labels = np.zeros_like(old)
    m = meta.set_index('key').loc[manifest.image_id.map(rules.stem)]
    for category, members in p['fit_groups'].items():
        column, conversion = rules.NATIVE[category]
        names = m[column].map(conversion)
        assert names.notna().all()
        indices = np.array([p['vocabulary_names'].index(n) for n in names])
        assert np.isin(indices, members).all()
        labels[np.arange(len(labels)), indices] = 1
    changed = (labels != old).any(1)
    assert changed.sum() == 46
    assert manifest.loc[changed].split.value_counts().to_dict() == {'test': 20, 'tune': 14, 'train': 12}
    for members in p['fit_groups'].values():
        assert (labels[:, members].sum(1) == 1).all()
    return p, manifest, labels, activation, relevance, train, old


def metrics(st):
    value = d.stable_core.performance(st)
    y, pred = st['truth'], st['pred']
    sensitivity = (y * pred).sum(0) / y.sum(0)
    specificity = ((1-y) * (1-pred)).sum(0) / (1-y).sum(0)
    value['macro_balanced_accuracy'] = float(((sensitivity + specificity)/2).mean())
    return value


def score(model, r):
    return r @ model['weights'].T


def main():
    import torch
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.1, 0)
    p, m, z, activation, relevance, tr, old = load()
    tune = m.split.eq('tune').to_numpy()
    repeats = [-1, *range(10)]
    mus = [.001, .01, .1, 1., 10.]
    plan = dict(
        study='Exploratory follow-up: remove train/tune/test label-version inconsistency before comparing tendency',
        model='Frozen Derm7pt RN50, original layer4, all2048 neurons, same signed LRP cache',
        labels='Derived copy from native metadata: within regression -> regular vessels, official author grouping; 46 changes',
        official_reference='https://github.com/jeremykawahara/derm7pt/blob/master/derm7pt/dataset.py',
        annotation_scope='Keep full23 concepts and7 groups; do not collapse pigmentation/regression into reduced official classes',
        split='Original413 train /203 tune /395 test; one image treated as one patient; no changes',
        lambda_fixed=.001, repeats=repeats, folds='Reuse original5-fold assignments and training multiplicities',
        LE='Signed L1 at fixed lambda; ordinary refit on corrected labels. No calibration, constraints or extra search.',
        original_C='Category nonnegative L1; nonnegative fusion learned on training-only5-fold OOF predictions',
        auxiliary='Unchanged existing clinical-ranking objective, same two targets, mu grid and budget; corrected labels throughout',
        mu_grid=[0, *mus], targets=['tendency_rank', 'feature_rank'], tau=.01, alpha_bounds=[0,2],
        primary_selection='CR_aux_tendency_first: maximize tuning tendency, feature, MCC, F1; then smaller mu and stable ID',
        secondary_selection='CR_aux_balanced: existing minimum-four-metric-gain criterion versus corrected C/LE envelope',
        evaluation='Lock all11 fits and selections before test scoring; keep every repeat and every candidate',
        main_metrics=['macro_tendency', 'macro_feature', 'macro_MCC', 'macro_F1'],
        supplementary='Balanced accuracy and per-category sensitivity/specificity; do not replace prespecified tendency accuracy',
        intervals='2000 previously shared image-level paired bootstrap draws, conditional on10 fixed fits; full-pool separate',
        no_winning_requirement=True, diagnostic_training=False, no_raw_modification=True,
        test_status='Previously inspected test; all results remain exploratory. No test-based seed/category/parameter selection.',
    )
    if (HERE / 'plan.json').exists():
        assert json.loads((HERE / 'plan.json').read_text()) == plan
        d.check_hashes(HERE / 'input_lock.json')
    else:
        dump(HERE / 'plan.json', plan)
        pd.DataFrame(z, columns=p['vocabulary_names']).assign(image_id=m.image_id.to_numpy()).to_csv(HERE / 'official_annotation_copy.csv', index=False)
        m.to_csv(HERE / 'original_manifest_copy.csv', index=False)
        sources = [Path(__file__), HERE/'plan.json', HERE/'official_annotation_copy.csv', HERE/'original_manifest_copy.csv',
            RULE_PATH, rescore.__file__, RANK/'common.py', RANK/'prepare.py', RANK/'rank_optimizer.py',
            ROOT/'revision_experiment/Alpha_Constraints_ReLU_20261109/alpha_core.py',
            ROOT/'revision_experiment/Joint4_Derm7pt_Breast_v1/joint_data.py',
            ROOT/'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/shared_core.py',
            ROOT/'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/search.py',
            rules.DATA/'meta/meta.csv', RANK/'results/bootstrap_draws.npz']
        lock(HERE/'input_lock.json', [Path(x) for x in sources])
    all_candidates, selections, qa_rows = [], [], []
    for repeat in repeats:
        out = HERE/'fitting'/('full_pool' if repeat == -1 else f'repeat_{repeat}')
        out.mkdir(parents=True, exist_ok=True)
        if (out/'tuning_lock.json').exists():
            d.check_hashes(out/'tuning_lock.json')
            all_candidates.append(pd.read_csv(out/'tuning_candidates.csv'))
            selections.append(pd.read_csv(out/'selections.csv'))
            qa_rows.append(json.loads((out/'optimizer.json').read_text()))
            continue
        started = time.monotonic()
        weight, folds, source_draw = d.get_draw('Derm7pt', m, tr, repeat)
        if source_draw is not None:
            d.check_hashes(HERE/'input_lock.json')
        prep = d.stable_core.prepare_three(z[tr], activation[tr], weight, folds, p['fit_groups'])
        active = weight > 0
        gw, gb = [], []
        fw = np.zeros((5, len(p['fit_groups']), z.shape[1], activation.shape[1]))
        q = np.zeros((int(active.sum()), len(p['fit_groups']), activation.shape[1]))
        solver_checks = []
        for j, (name, members) in enumerate(p['fit_groups'].items()):
            part = prep['category_plans'][name]
            w, b, check = d.stable_core.solve_regression(part['full'], .001, **p['solver'])
            full = np.zeros((z.shape[1], activation.shape[1])); full[members] = w
            gw.append(full); gb.append(b); solver_checks.append(dict(stage=name+'_full', **check))
            for f, (held, fold_plan) in enumerate(part['folds']):
                wf, bf, check = d.stable_core.solve_regression(fold_plan, .001, **p['solver'])
                fw[f,j,members] = wf
                q[held,j] = prep['x'][held][:,members] @ wf + bf
                solver_checks.append(dict(stage=name+'_fold'+str(f), **check))
        gw, gb = np.stack(gw), np.stack(gb)
        alpha, bias, check = d.stable_core.fusion_regression(q, prep['y'], prep['weights'], 0., **p['solver'])
        solver_checks.append(dict(stage='NNLS_fusion', **check))
        stats = alpha_core.fusion_statistics(q, prep['y'], prep['weights'])
        base = alpha_core.make_mapping(gw, gb, alpha, stats)
        le, check = d.signed_mapping(prep, .001, 1e-8, **p['solver'])
        solver_checks.append(dict(stage='signed_LE', **check))
        np.savez_compressed(out/'CR_response_only.npz', **base)
        np.savez_compressed(out/'LE_fixed.npz', **le)
        phi, pair_weights, scales, pairs = ranking_design(z[tr][active], relevance[tr][active],
            weight[active], folds[active], fw, alpha, p['fit_groups'], p['tendencies'], np.ones(z.shape[1],bool))
        design = dict(category_weights=gw, category_intercepts=gb, fold_category_weights=fw,
            alpha_reference=alpha, ranking_features=phi, ranking_pair_weights=pair_weights, margin_scales=scales, **stats)
        np.savez_compressed(out/'training_design.npz', **design)
        pd.DataFrame(pairs).to_csv(out/'ranking_pair_counts.csv', index=False)
        pd.DataFrame(dict(patient_id=m.loc[tr,'patient_id'], multiplicity=weight, fold=folds)).to_csv(out/'training_draw.csv', index=False)
        print('BASE AND OOF READY', repeat, round(time.monotonic()-started,2), flush=True)
        alpha_all, qa = solve(design, mus*2, [0]*5+[1]*5, .01, 'cuda', maxiter=1500)
        if qa['max_projected_KKT'] > 3e-5:
            dump(out/'initial_optimizer.json', qa)
            alpha_all, qa = solve(design, mus*2, [0]*5+[1]*5, .01, 'cuda', maxiter=6000)
        assert qa['max_projected_KKT'] <= 3e-5, qa
        qa.update(repeat=repeat, wall_seconds=time.monotonic()-started)
        dump(out/'optimizer.json', qa); qa_rows.append(qa)
        np.savez_compressed(out/'auxiliary_alpha.npz', alpha=alpha_all, mu=np.array(mus*2), target_index=np.repeat([0,1],5))
        definitions = [('response_only', 0., out/'CR_response_only.npz')]
        for family, offset in [('tendency_rank',0), ('feature_rank',5)]:
            for j, mu in enumerate(mus):
                model = alpha_core.make_mapping(gw, gb, alpha_all[offset+j], stats)
                dest = out/(family+'_mu'+str(mu)+'.npz')
                np.savez_compressed(dest, **model); definitions.append((family,mu,dest))
        rows = []
        for family, mu, dest in definitions:
            model = np.load(dest, allow_pickle=False)
            value = metrics(d.stable_core.case_statistics(score(model,relevance[tune]), z[tune], p['evaluation_groups'], p['tendencies']))
            rec = d.stable_core.reconstruction(z[tune], activation[tune], model)
            rows.append(dict(repeat=repeat, family=family, mu=mu, candidate_id=family+'_mu'+str(mu),
                readout_path=str(dest.resolve()), tune_R2=rec['R2'], tune_MSE=rec['MSE'],
                **{'tune_'+k:value[k] for k in METRICS}))
        le_metrics = metrics(d.stable_core.case_statistics(score(le,relevance[tune]),z[tune],p['evaluation_groups'],p['tendencies']))
        envelope = np.maximum([rows[0]['tune_'+metric] for metric in d.METRICS], [le_metrics[metric] for metric in d.METRICS])
        chosen = []
        for name, rule in [('CR_aux_tendency_first','tendency_first'), ('CR_aux_balanced','balanced')]:
            selected = min(rows, key=lambda row:rank_key(row,envelope,rule)).copy()
            selected['variant'] = name; chosen.append(selected)
        chosen.append(dict(rows[0], variant='CR_response_only'))
        chosen.append(dict(repeat=repeat, family='LE_fixed', mu=0., candidate_id='LE_fixed', variant='LE_fixed',
            readout_path=str((out/'LE_fixed.npz').resolve()), **{'tune_'+k:le_metrics[k] for k in METRICS}))
        frame = pd.DataFrame(rows); selected = pd.DataFrame(chosen)
        frame.to_csv(out/'tuning_candidates.csv', index=False)
        selected.to_csv(out/'selections.csv', index=False)
        pd.DataFrame(solver_checks).to_csv(out/'solver_checks.csv', index=False)
        lock(out/'tuning_lock.json', [HERE/'input_lock.json', *out.glob('*.npz'), *out.glob('*.csv'), out/'optimizer.json'])
        all_candidates.append(frame); selections.append(selected)
        print('FITTED AND TUNING LOCKED',repeat,'seconds',round(time.monotonic()-started,2),
              selected[['variant','family','mu','tune_macro_tendency']].to_dict('records'),flush=True)
        del prep,q,design,phi,fw,gw,gb,alpha_all
        torch.cuda.empty_cache()
    pd.concat(all_candidates,ignore_index=True).to_csv(HERE/'all_tuning_candidates.csv',index=False)
    chosen = pd.concat(selections,ignore_index=True); chosen.to_csv(HERE/'all_selections.csv',index=False)
    pd.DataFrame(qa_rows).to_csv(HERE/'optimizer_summary.csv',index=False)
    lock(HERE/'all_tuning_lock.json', [HERE/'input_lock.json',HERE/'all_tuning_candidates.csv',HERE/'all_selections.csv',
        *HERE.glob('fitting/*/tuning_lock.json')])
    print('ALL TRAINING/TUNING LOCKED; START FIXED TEST EVALUATION',flush=True)
    evaluate(p,m,z,activation,relevance,chosen)


def bootstrap(states, counts):
    result = rescore.boot(states, counts)
    y = np.stack([s['truth'] for s in states]); pred = np.stack([s['pred'] for s in states])
    r,n,g = y.shape
    def agg(v):
        return (counts @ v.transpose(1,0,2).reshape(n,-1)).reshape(len(counts),r,g)
    sensitivity = agg(y*pred)/agg(y)
    specificity = agg((1-y)*(1-pred))/agg(1-y)
    result['macro_balanced_accuracy'] = ((sensitivity+specificity)/2).mean((1,2))
    return result


def evaluate(p,m,z,activation,relevance,chosen):
    d.check_hashes(HERE/'all_tuning_lock.json'); d.check_hashes(HERE/'input_lock.json')
    out = HERE/'results'; out.mkdir(exist_ok=True)
    te = m.split.eq('test').to_numpy(); target = z[te]; ids = m.loc[te,'image_id'].to_numpy(str)
    count_bank = np.load(RANK/'results/bootstrap_draws.npz',allow_pickle=False)
    np.testing.assert_array_equal(ids,count_bank['case_ids']); counts = count_bank['counts']
    rows, category_rows, case_rows, stats, score_bank, top_bank = [],[],[],{},[],[]
    for repeat in [-1,*range(10)]:
        ss,tt = [],[]
        for name in NAMES:
            selected = chosen[(chosen['repeat']==repeat)&(chosen.variant==name)].iloc[0]
            model = np.load(selected.readout_path,allow_pickle=False)
            raw = score(model,relevance[te]); st = d.stable_core.case_statistics(raw,target,p['evaluation_groups'],p['tendencies'])
            stats[name,repeat] = st; ss.append(raw); tt.append(st['top'])
            rec = d.stable_core.reconstruction(target,activation[te],model)
            rows.append(dict(repeat=repeat,variant=name,family=selected.family,mu=selected.mu,
                test_images=len(ids),reference_rows=st['feature'].size,R2=rec['R2'],MSE=rec['MSE'],
                nnz_per_neuron=np.count_nonzero(model['weights'],axis=0).mean(),**metrics(st)))
            for j,(group,members) in enumerate(p['evaluation_groups'].items()):
                y,pred = st['truth'][:,j],st['pred'][:,j]
                tp,tn = int((y*pred).sum()),int(((1-y)*(1-pred)).sum())
                fp,fn = int(((1-y)*pred).sum()),int((y*(1-pred)).sum())
                md = np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
                category_rows.append(dict(repeat=repeat,variant=name,category=group,
                    feature=st['feature'][:,j].mean(),tendency=(y==pred).mean(),
                    sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
                    F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,MCC=(tp*tn-fp*fn)/md if md else 0.,TP=tp,TN=tn,FP=fp,FN=fn))
                reference = np.asarray(p['vocabulary_names'])[np.asarray(members)[target[:,members].argmax(1)]]
                case_rows.append(pd.DataFrame(dict(repeat=repeat,variant=name,image_id=ids,category=group,
                    reference_concept=reference,top_concept=np.asarray(p['vocabulary_names'])[st['top'][:,j]],
                    feature_hit=st['feature'][:,j],reference_tendency=y,predicted_tendency=pred,tendency_hit=y==pred)))
        score_bank.append(ss); top_bank.append(tt)
    frame = pd.DataFrame(rows); frame.to_csv(out/'per_repeat_metrics.csv',index=False)
    np.savez_compressed(out/'fixed_test_predictions.npz',ranking_scores=np.array(score_bank),top_concept_index=np.array(top_bank),
        repeats=np.array([-1,*range(10)]),variants=np.array(NAMES),image_id=ids,
        concepts=np.array(p['vocabulary_names']),categories=np.array(list(p['evaluation_groups'])),reference_labels=target)
    pd.concat(case_rows,ignore_index=True).to_csv(out/'case_decisions.csv.gz',index=False)
    summary = []
    for name, part in frame[frame['repeat']>=0].groupby('variant'):
        row = dict(variant=name,repeats=len(part))
        for metric in [*METRICS,'R2','MSE','nnz_per_neuron']:
            row[metric+'_mean'] = part[metric].mean();row[metric+'_SD'] = part[metric].std(ddof=1)
        summary.append(row)
    summary = pd.DataFrame(summary);summary.to_csv(out/'mean_SD.csv',index=False)
    boots = {name:bootstrap([stats[name,i] for i in range(10)],counts) for name in NAMES}
    lookup = frame.set_index(['variant','repeat']); comparisons = []
    for name in NAMES[1:]:
        for baseline in ['LE_fixed'] + (['CR_response_only'] if name!='CR_response_only' else []):
            for metric in METRICS:
                delta = np.array([lookup.loc[(name,i),metric]-lookup.loc[(baseline,i),metric] for i in range(10)])
                draws = boots[name][metric]-boots[baseline][metric]
                q = np.quantile(draws,[.025,.975,.00625,.99375])
                comparisons.append(dict(variant=name,baseline=baseline,metric=metric,
                    paired_mean=delta.mean(),paired_SD=delta.std(ddof=1),positive_repeats=int((delta>1e-12).sum()),
                    negative_repeats=int((delta < -1e-12).sum()),CI95_low=q[0],CI95_high=q[1],
                    simultaneous4_low=q[2],simultaneous4_high=q[3],bootstrap_draws=2000))
    pairs = pd.DataFrame(comparisons);pairs.to_csv(out/'paired_differences_CI.csv',index=False)
    cats = pd.DataFrame(category_rows);cats.to_csv(out/'per_category_metrics.csv',index=False)
    notes = pd.DataFrame([('状态','探索性；训练、调参、测试统一官方血管归并，原始文件未修改'),
        ('主策略','调参集tendency优先；balanced作为既有策略对照；不按测试结果替换主策略'),
        ('范围','完整23概念、7类别、原413/203/395划分、同10次抽样、一图一患者约定'),
        ('损失','沿用已有排序辅助损失；无新分类器、校准、阈值或诊断模型训练'),
        ('LE','相同更正标签和抽样下固定lambda=0.001重拟合；未额外调参或约束'),
        ('指标','原tendency仍为accuracy；balanced accuracy单列补充，不能替换原指标'),
        ('统计','共享2000次图像配对bootstrap，条件于10组固定拟合；SD另报；此前测试已多次查看'),
        ('不确定性','真实患者ID未证实；未更换为官方索引解释的划分；不保证CRysTal胜出')],columns=['项目','说明'])
    with pd.ExcelWriter(out/'Derm7pt_官方标签统一重拟合.xlsx',engine='openpyxl') as writer:
        for title,table in {'说明':notes,'十次均值SD':summary,'配对差值CI':pairs,
            '逐次结果含重建':frame[frame['repeat']>=0],'全训练池单列':frame[frame['repeat']==-1],
            '逐类别表现':cats,'冻结选择':chosen,'全部调参候选':pd.read_csv(HERE/'all_tuning_candidates.csv')}.items():
            table.to_excel(writer,sheet_name=title,index=False);writer.sheets[title].freeze_panes='A2'
    d.check_hashes(HERE/'all_tuning_lock.json');d.check_hashes(HERE/'input_lock.json')
    dump(HERE/'status.json',dict(state='evaluated',prediction_rows=len(frame),test_images=len(ids),all_fits_locked_before_test=True))
    print('TEN-REPEAT RESULTS',summary.to_string(index=False),sep='\n',flush=True)
    print('PAIRED COMPARISONS',pairs.to_string(index=False),sep='\n',flush=True)


if __name__ == '__main__':
    main()
