"""Two-stage execution: fit/tune ALL runs and lock choices before evaluation."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from core import ContractError,validate_partition,patient_draw,fit_three,prepare_three,solve_three,case_statistics,performance,reconstruction,paired_bootstrap,moments
from prepare import HERE,PROJECT,dump,sha

METHODS=['A','B','C']

def fitting_mask(frame):
    mask=frame.split.to_numpy()=='train'
    if 'fit_eligible' in frame:
        eligible=frame.fit_eligible.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
        if eligible.isna().any():raise ContractError('Invalid fitting eligibility flags')
        mask &= eligible.to_numpy(bool)
    return mask

def require_inputs():
    if not (HERE/'protocol.json').is_file() or not (HERE/'inputs/input_lock.json').is_file():
        raise ContractError('Real patient map and frozen patient-separated manifest are required; run prepare.py --patient-map ... --identity-note ...')
    protocol=json.loads((HERE/'protocol.json').read_text())
    image_units=protocol.get('observation_unit')=='image_case_author_assumed_patient' and protocol.get('author_assumption_one_image_per_patient') is True and bool(protocol.get('author_instruction'))
    if protocol.get('patient_identity_verified') is not True and not image_units:raise ContractError('Need verified identities or explicit author image-unit instruction')
    if len(protocol['training_resample_seeds'])!=10 or len(set(protocol['training_resample_seeds']))!=10 or protocol['bootstrap_draws']!=2000:
        raise ContractError('X6 requires ten fixed paired fitting resamples and 2000 test-patient bootstrap draws')
    if len(protocol['lambda_grid'])!=protocol['trial_budget_per_method'] or len(set(protocol['lambda_grid']))!=len(protocol['lambda_grid']):
        raise ContractError('Prespecified shared lambda budget changed')
    for name,digest in json.loads((HERE/'inputs/input_lock.json').read_text()).items():
        if sha(name)!=digest:raise ContractError('Frozen input changed: '+name)
    manifest=pd.read_csv(HERE/'inputs/manifest.csv',dtype={'image_id':str,'patient_id':str})
    validate_partition(manifest,allow_byte_overlap=image_units and protocol.get('allow_cross_split_identical_images') is True)
    ann=pd.read_csv(protocol['original_annotation']);ann.columns=[str(s).strip().lower() for s in ann]
    ann.iloc[:,0]=ann.iloc[:,0].astype(str).map(lambda s:Path(s).stem)
    if ann.iloc[:,0].duplicated().any():raise ContractError('Ambiguous annotation rows')
    ann=ann.set_index(ann.columns[0]);labels=ann.reindex(manifest.image_id)[protocol['vocabulary_names']].to_numpy(float)
    if not np.isin(labels[np.isfinite(labels)],[0,1]).all():raise ContractError('Nonbinary annotations')
    if not np.isfinite(labels[fitting_mask(manifest)]).all():raise ContractError('Missing fitting labels')
    return protocol,manifest,labels

def cache(arch,p,manifest):
    path=HERE/'features'/(arch+'.npz');metadata=HERE/'features'/(arch+'.json')
    if not path.is_file() or not metadata.is_file():raise ContractError('Missing complete feature cache: '+arch)
    meta=json.loads(metadata.read_text());spec=p['models'][arch]
    if meta['state']!='features_complete' or meta['model_sha256']!=spec['sha256'] or meta['layer']!=spec['layer'] or meta['feature_sha256']!=sha(path):
        raise ContractError('Feature/model/layer provenance mismatch')
    if meta['inventory_sha256']!=sha(HERE/'inputs/image_inventory.csv'):raise ContractError('Feature inventory changed')
    if meta.get('source_protocol_sha256')!=sha(HERE/'protocol.json'):raise ContractError('Feature protocol differs from the frozen formal protocol')
    data=np.load(path,allow_pickle=False);ids=data['image_id'].astype(str)
    if len(ids)!=len(set(ids)):raise ContractError('Duplicate feature rows')
    order=pd.Index(ids).get_indexer(manifest.image_id)
    if np.any(order<0):raise ContractError('Missing requested feature rows')
    a=data['activations'][order].astype(float);r=data['relevance'][order].astype(float)
    if a.shape!=r.shape or not np.isfinite(a).all() or not np.isfinite(r).all():raise ContractError('Invalid cached features')
    return a,r

def read_mapping(path):
    d=np.load(path,allow_pickle=False)
    return {k:d[k] for k in ['weights','intercept','fusion','nnz_per_neuron']}

def select_candidate(frame):
    if frame.empty:return None
    return frame.sort_values(['tune_macro_feature','tune_normalized_MSE','lambda'],ascending=[False,True,False],kind='stable').iloc[0]

def fit(p,m,z):
    out=HERE/'fitting';out.mkdir(exist_ok=True)
    if (HERE/'fit_lock.json').exists():raise ContractError('All fitting already locked; no refitting in place')
    dump(HERE/'status.json',dict(state='fitting_training_and_tuning_only',formal_fitting_started=True,test_metrics_accessed=False))
    train=fitting_mask(m);tune=m.split.to_numpy()=='tune'
    # Shared patient bootstrap and OOF assignment across ALL architectures/methods.
    draws=[]
    for repeat,seed in enumerate(p['training_resample_seeds']):
        weights,folds,counts,patient_folds=patient_draw(m.loc[train,'patient_id'],seed)
        pd.DataFrame({'patient_id':list(counts),'multiplicity':list(counts.values()),'fold':[patient_folds[x] for x in counts]}).to_csv(out/('draw_'+str(repeat)+'.csv'),index=False)
        draws.append((weights,folds))
    selections=[];provenance={};completed_trials=0;started=time.time()
    for arch in p['architectures']:
        a,r=cache(arch,p,m);provenance[str(HERE/'features'/(arch+'.npz'))]=sha(HERE/'features'/(arch+'.npz'))
        for repeat,(weights,folds) in enumerate(draws):
            dest=out/arch/('repeat_'+str(repeat));dest.mkdir(parents=True,exist_ok=False)
            candidate_rows=[];_,scale=moments(a[train],weights)
            plan=prepare_three(z[train],a[train],weights,folds,p['fit_groups'])
            for trial,alpha in enumerate(sorted(p['lambda_grid'],reverse=True)):
                maps=solve_three(plan,alpha,zero_tolerance=p['zero_tolerance_standardized_response'],**p['solver'])
                for method,mapping in maps.items():
                    target=dest/(method+'_trial_'+str(trial)+'.npz')
                    np.savez_compressed(target,**{k:v for k,v in mapping.items() if k!='diagnostics'})
                    stats=case_statistics(r[tune]@mapping['weights'].T,z[tune],p['evaluation_groups'],p['tendencies'])
                    scores=performance(stats);recon=reconstruction(z[tune],a[tune],mapping)
                    if not np.isfinite(scores['macro_feature']):raise ContractError('Tuning macro unavailable for one or more fixed categories')
                    candidate_rows.append(dict(architecture=arch,repeat=repeat,method=method,trial=trial,**{'lambda':alpha},
                        weights_path=str(target),nnz_mean=float(mapping['nnz_per_neuron'].mean()),nnz_total=int(mapping['nnz_per_neuron'].sum()),
                        tune_macro_feature=scores['macro_feature'],tune_normalized_MSE=float(np.mean(recon['MSE_by_neuron']/scale**2)),tune_R2=recon['R2']))
                dump(dest/('solver_trial_'+str(trial)+'.json'),maps['C']['diagnostics'])
                completed_trials+=1
                dump(out/'progress.json',dict(architecture=arch,repeat=repeat,trial=trial,lambda_value=alpha,completed_trials=completed_trials,total_trials=len(p['architectures'])*len(p['training_resample_seeds'])*len(p['lambda_grid']),wall_seconds=time.time()-started))
                print('fit',arch,repeat,alpha,flush=True)
            frame=pd.DataFrame(candidate_rows);frame.to_csv(dest/'tuning_candidates.csv',index=False)
            for method in METHODS:
                subset=frame[frame.method==method];best=select_candidate(subset)
                selections.append(dict(architecture=arch,repeat=repeat,method=method,setting='primary',status='selected',trial=int(best.trial),**{'lambda':float(best['lambda'])},weights_path=best.weights_path,nnz_mean=float(best.nnz_mean)))
                for target in p['complexity_targets']:
                    tolerance=max(p['complexity_tolerance_absolute'],p['complexity_tolerance_relative']*target)
                    best=select_candidate(subset[np.abs(subset.nnz_mean-target)<=tolerance])
                    row=dict(architecture=arch,repeat=repeat,method=method,setting='complexity_'+str(target),target=target,tolerance=tolerance)
                    row.update(dict(status='unavailable_no_candidate_in_prespecified_band') if best is None else dict(status='selected',trial=int(best.trial),**{'lambda':float(best['lambda'])},weights_path=best.weights_path,nnz_mean=float(best.nnz_mean)))
                    selections.append(row)
    table=pd.DataFrame(selections);table.to_csv(HERE/'selections.csv',index=False)
    files=[HERE/'protocol.json',HERE/'selections.csv',HERE/'inputs/manifest.csv',HERE/'inputs/vocabulary.csv',*sorted(HERE.glob('*.py')),*sorted(out.rglob('*.npz')),*sorted(out.glob('draw_*.csv'))]
    provenance.update({str(x):sha(x) for x in files})
    dump(HERE/'fit_lock.json',dict(state='all_available_derm7pt_architectures_all_ten_resamples_fit_and_tune_locked',hashes=provenance,test_metrics_accessed=False))
    dump(HERE/'status.json',dict(state='fit_and_tuning_complete_test_not_evaluated',formal_fitting_started=True))

def evaluate(p,m,z):
    lock_path=HERE/'fit_lock.json'
    if not lock_path.is_file():raise ContractError('All architecture/repeat choices must be locked before test access')
    for name,digest in json.loads(lock_path.read_text())['hashes'].items():
        if sha(name)!=digest:raise ContractError('Fit lock changed: '+name)
    dest=HERE/'results';dest.mkdir(exist_ok=False)
    selected=pd.read_csv(HERE/'selections.csv');test=m.split.to_numpy()=='test';frame=m[test].reset_index(drop=True)
    all_rows=[];all_differences=[];curve=[];per_repeat_differences=[]
    sample_sizes=[]
    for split in ['train','tune','test']:
        part=m.split.to_numpy()==split
        for group,ix in p['fit_groups'].items():
            references=z[part][:,ix];known=np.isfinite(references).all(1)
            sample_sizes.append(dict(split=split,category=group,images=int(part.sum()),patients=m.loc[part,'patient_id'].nunique(),
                annotation_known=int(known.sum()),feature_evaluable=int((known&(np.nan_to_num(references)>.5).any(1)).sum())))
    pd.DataFrame(sample_sizes).to_csv(dest/'sample_sizes_by_category.csv',index=False)
    for arch in p['architectures']:
        a,r=cache(arch,p,m);stats_by_key={};per_case=dest/arch;per_case.mkdir()
        for repeat in range(10):
            fitting=HERE/'fitting'/arch/('repeat_'+str(repeat))
            candidates=pd.read_csv(fitting/'tuning_candidates.csv')
            for candidate in candidates.rename(columns={'lambda':'alpha'}).itertuples():
                mapping=read_mapping(candidate.weights_path);scores=r[test]@mapping['weights'].T
                stats=case_statistics(scores,z[test],p['evaluation_groups'],p['tendencies']);perf=performance(stats)
                recon=reconstruction(z[test],a[test],mapping)
                extended=performance(case_statistics(scores,z[test],p['fit_groups'],p['tendencies']))
                curve.append(dict(architecture=arch,repeat=repeat,method=candidate.method,trial=candidate.trial,**{'lambda':candidate.alpha},
                    nnz_mean=candidate.nnz_mean,**perf,macro_feature_all_groups=extended['macro_feature']))
                choice=selected[(selected.architecture==arch)&(selected.repeat==repeat)&(selected.method==candidate.method)&(selected.status=='selected')&(selected.trial==candidate.trial)]
                if len(choice):
                    known=np.isfinite(z[test]).all(1)
                    error=np.zeros_like(a[test]);estimate=z[test][known]@mapping['weights']+mapping['intercept']
                    error[known]=(estimate-a[test][known])**2
                    stats.update(squared_error=error,response=a[test],reconstruction_mask=known)
                for chosen in choice.itertuples():
                    stats_by_key[(chosen.setting,candidate.method,repeat)]=stats
                    all_rows.append(dict(architecture=arch,repeat=repeat,method=candidate.method,setting=chosen.setting,nnz_mean=candidate.nnz_mean,nnz_total=candidate.nnz_total,
                        **perf,macro_feature_all_groups=extended['macro_feature'],MSE=recon['MSE'],R2=recon['R2'],reconstruction_cases=recon['reconstruction_cases'],R2_neurons_defined=recon['R2_neurons_defined'],R2_neurons_undefined=recon['R2_neurons_undefined']))
                # All lambda points remain archived; test values never feed selection.
                pd.DataFrame(scores,index=frame.image_id,columns=p['vocabulary_names']).to_csv(per_case/(candidate.method+'_repeat'+str(repeat)+'_trial'+str(candidate.trial)+'_scores.csv.gz'),index_label='image_id')
                if len(choice):
                    pd.DataFrame(mapping['weights'].T,columns=p['vocabulary_names']).rename_axis('neuron_id').to_csv(per_case/(candidate.method+'_repeat'+str(repeat)+'_trial'+str(candidate.trial)+'_weights.csv.gz'))
                    pd.DataFrame(dict(neuron_id=np.arange(a.shape[1]),intercept=mapping['intercept'],nonzero_concepts=mapping['nnz_per_neuron'],MSE=recon['MSE_by_neuron'],R2=recon['R2_by_neuron'])).to_csv(per_case/(candidate.method+'_repeat'+str(repeat)+'_trial'+str(candidate.trial)+'_neurons.csv.gz'),index=False)
                    records=[]
                    for category,g in enumerate(p['evaluation_groups']):
                        for i,row in frame.iterrows():
                            records.append(dict(image_id=row.image_id,patient_id=row.patient_id,category=g,top_concept=p['vocabulary_names'][stats['top'][i,category]],feature_hit=stats['feature'][i,category],reference_tendency=stats['truth'][i,category],predicted_tendency_binary=stats['pred'][i,category],neutral_top1=stats['neutral'][i,category]))
                    pd.DataFrame(records).to_csv(per_case/(candidate.method+'_repeat'+str(repeat)+'_trial'+str(candidate.trial)+'_decisions.csv.gz'),index=False)
            print('evaluated',arch,repeat,flush=True)
        for setting in selected.setting.unique():
            for other in ['A','B']:
                pairs=[repeat for repeat in range(10) if (setting,'C',repeat) in stats_by_key and (setting,other,repeat) in stats_by_key]
                for repeat in pairs:
                    sc=performance(stats_by_key[(setting,'C',repeat)]);so=performance(stats_by_key[(setting,other,repeat)])
                    cm=selected[(selected.architecture==arch)&(selected.repeat==repeat)&(selected.setting==setting)&(selected.method=='C')].iloc[0]
                    om=selected[(selected.architecture==arch)&(selected.repeat==repeat)&(selected.setting==setting)&(selected.method==other)].iloc[0]
                    for metric in ['macro_feature','macro_tendency','macro_F1','macro_MCC']:
                        per_repeat_differences.append(dict(architecture=arch,setting=setting,repeat=repeat,contrast='C-'+other,metric=metric,difference=sc[metric]-so[metric],C_nnz_mean=cm.nnz_mean,other_nnz_mean=om.nnz_mean,absolute_complexity_gap=abs(cm.nnz_mean-om.nnz_mean)))
                if len(pairs)!=10:
                    all_differences.append(dict(architecture=arch,setting=setting,contrast='C-'+other,status='unavailable_all_ten_paired_resamples_not_matched',paired_repeats=len(pairs)));continue
                c=[stats_by_key[(setting,'C',i)] for i in pairs];o=[stats_by_key[(setting,other,i)] for i in pairs]
                summaries,draws=paired_bootstrap(c,o,frame.patient_id,draws=p['bootstrap_draws'],seed=p['bootstrap_seed'])
                for row in summaries:all_differences.append(dict(architecture=arch,setting=setting,contrast='C-'+other,status='computed',paired_repeats=10,**row))
                np.savez_compressed(per_case/(setting+'_Cminus'+other+'_bootstrap.npz'),paired_differences=draws)
    runs=pd.DataFrame(all_rows);runs.to_csv(dest/'per_repeat_metrics.csv',index=False)
    metrics=['macro_feature','macro_tendency','macro_F1','macro_MCC','macro_feature_all_groups','MSE','R2','nnz_mean','nnz_total']
    runs.groupby(['architecture','setting','method'])[metrics].agg(['mean','std','count']).to_csv(dest/'method_summary_mean_SD.csv')
    pd.DataFrame(all_differences).to_csv(dest/'paired_CminusA_CminusB.csv',index=False)
    # Also retain paired reconstruction and complexity differences per repeat.
    for (arch,setting,repeat),group in runs.groupby(['architecture','setting','repeat']):
        indexed=group.set_index('method')
        for other in ['A','B']:
            if 'C' not in indexed.index or other not in indexed.index:continue
            for metric in ['MSE','R2','nnz_mean','nnz_total']:
                per_repeat_differences.append(dict(architecture=arch,setting=setting,repeat=repeat,contrast='C-'+other,metric=metric,
                    difference=indexed.loc['C',metric]-indexed.loc[other,metric],C_nnz_mean=indexed.loc['C','nnz_mean'],other_nnz_mean=indexed.loc[other,'nnz_mean'],absolute_complexity_gap=abs(indexed.loc['C','nnz_mean']-indexed.loc[other,'nnz_mean'])))
    pd.DataFrame(per_repeat_differences).to_csv(dest/'paired_differences_by_repeat.csv',index=False)
    differences=pd.DataFrame(per_repeat_differences)
    differences.groupby(['architecture','setting','contrast','metric']).difference.agg(['mean','std','count']).to_csv(dest/'paired_difference_mean_SD_all_metrics.csv')
    pd.DataFrame(curve).to_csv(dest/'performance_complexity_all_trials.csv',index=False)
    selected.to_csv(dest/'selections_including_unavailable_complexities.csv',index=False)
    frame.to_csv(dest/'fixed_test_manifest.csv',index=False)
    with pd.ExcelWriter(dest/'X6_results.xlsx',engine='openpyxl') as writer:
        runs.to_excel(writer,sheet_name='per_repeat',index=False);pd.DataFrame(all_differences).to_excel(writer,sheet_name='paired_differences',index=False)
        selected.to_excel(writer,sheet_name='selected_parameters',index=False);pd.DataFrame(curve).to_excel(writer,sheet_name='complexity_curve_points',index=False)
    dump(HERE/'status.json',dict(state='analysis_complete_figures_pending',formal_fitting_started=True,training_resamples=10,test_bootstrap_draws=2000,
        patient_identity_scope=p['patient_identity_scope'],source_overlap_limitation=p['source_overlap_limitation']))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['preflight','fit','evaluate']);args=parser.parse_args()
    p,m,z=require_inputs()
    if args.stage=='preflight':
        for arch in p['architectures']:cache(arch,p,m)
        print('Declared observation units, fixed partitions and all requested complete frozen caches verified; see protocol for identity assumption/duplicate limitation.')
    elif args.stage=='fit':fit(p,m,z)
    else:evaluate(p,m,z)

if __name__=='__main__':main()
