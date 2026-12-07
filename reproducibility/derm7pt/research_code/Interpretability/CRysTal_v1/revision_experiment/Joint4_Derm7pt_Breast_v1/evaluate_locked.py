"""One complete frozen evaluation, retaining all families and transfer outcomes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joint_data as d
import phase2_neuron as neuron
import evaluation_core as e

PRIMARY=['original_reference','joint_final','strict_transfer']


def scalar(row,key,default=0.):
    value=row.get(key,default)
    return default if pd.isna(value) else float(value)


def main():
    d.check_hashes(d.HERE/'tuning_lock.json');d.check_hashes(d.HERE/'bank_lock.json')
    assert json.loads((d.HERE/'verification/tuning_verification.json').read_text())['status']=='PASS'
    local=pd.read_csv(d.HERE/'all_local_selections.csv')
    references=pd.read_csv(d.HERE/'all_raw_references.csv')
    transfer=pd.read_csv(d.HERE/'all_transfer_selections.csv')
    out=d.HERE/'results';out.mkdir(exist_ok=False)
    files=[d.HERE/'evaluation_plan.json',d.HERE/'evaluate_locked.py',d.HERE/'evaluation_core.py',
        d.HERE/'test_evaluation_core.py',d.HERE/'tuning_lock.json']
    (d.HERE/'evaluation_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
    runs,contrasts,category_rows,case_rows,denominator_rows,control_rows=[],[],[],[],[],[]
    for dataset,architecture in d.RESOURCES:
        p,m,z,a,r,tr=d.load_resource(dataset,architecture);te=m.split.eq('test').to_numpy()
        labels=z[te];activation=a[te];relevance=r[te];test_m=m.loc[te].reset_index(drop=True)
        first=d.HERE/'development'/dataset/architecture;second=d.HERE/'phase2'/dataset/architecture
        d.check_hashes(first/'tuning_lock.json');d.check_hashes(second/'tuning_lock.json')
        descriptors=[]
        for _,row in local[local.dataset.eq(dataset)&local.architecture.eq(architecture)].iterrows():
            item=row.to_dict();item['setting']=row.selection_setting;item['raw_only']=False;descriptors.append(item)
        for _,row in references[references.dataset.eq(dataset)&references.architecture.eq(architecture)].iterrows():
            item=row.to_dict();item.update(setting='original_reference',raw_only=True,class_coefficients=0);descriptors.append(item)
        for _,row in transfer[transfer.dataset.eq(dataset)&transfer.architecture.eq(architecture)].iterrows():
            item=row.to_dict();item.update(setting='strict_transfer',raw_only=False);descriptors.append(item)
        selected=[item for item in descriptors if item['setting'] in ['joint_final','strict_transfer']]
        for row in selected:
            item=row.copy();item.update(setting='encoder_for_'+row['setting'],raw_only=True,class_coefficients=0);descriptors.append(item)
        cohorts={'original_split':np.ones(len(test_m),bool)}
        if dataset=='breast':
            train_tune=set(m.loc[~te,'sha256'])
            keep=~test_m.sha256.isin(train_tune).to_numpy()
            cohorts['exclude_exact_cross_split_duplicates']=keep
            test_m.loc[~keep].to_csv(out/'breast_exact_duplicate_test_images.csv',index=False)
        stats_cache={};score_cache={};recon_cache={};states={};resource_runs=[]
        for descriptor in descriptors:
            method=descriptor['method'];repeat=int(descriptor['repeat']);setting=descriptor['setting']
            source=descriptor['weights_path']
            if descriptor['raw_only']:
                key='raw:'+source
                if key not in stats_cache:
                    mapping=np.load(source,allow_pickle=False)
                    scores=relevance@mapping['weights'].T
                    stats_cache[key]=d.stable_core.case_statistics(scores,labels,p['evaluation_groups'],p['tendencies'])
                    score_cache[key]=scores
                fine_weights=np.load(source,allow_pickle=False)['weights'];fine_bias=np.zeros(labels.shape[1])
            else:
                key='readout:'+descriptor['readout_path']
                mapping=np.load(descriptor['readout_path'],allow_pickle=False)
                if key not in stats_cache:
                    scores=neuron.apply(relevance,mapping,p)
                    stats_cache[key]=d.stable_core.case_statistics(scores,labels,p['evaluation_groups'],p['tendencies'])
                    score_cache[key]=scores
                fine_weights,fine_bias=mapping['fine_weights'],mapping['fine_bias']
            encoder=np.load(source,allow_pickle=False)
            if source not in recon_cache:
                recon_cache[source]=d.stable_core.reconstruction(labels,activation,encoder)
            recon=recon_cache[source]
            for cohort,mask in cohorts.items():
                stats=e.subset_stats(stats_cache[key],mask)
                values=d.stable_core.performance(stats)
                states[(cohort,setting,method,repeat)]=stats
                row={'dataset':dataset,'architecture':architecture,'cohort':cohort,'setting':setting,
                    'method':method,'repeat':repeat,'test_images':int(mask.sum()),'lambda':float(descriptor['lambda']),
                    'candidate_id':descriptor.get('candidate_id',descriptor.get('source_recipe_id','original')),
                    'candidate_family':descriptor.get('candidate_family',setting),
                    'class_coefficients':scalar(descriptor,'class_coefficients'),
                    'encoder_nnz_per_neuron':float(np.count_nonzero(encoder['weights'],axis=0).mean()),
                    'readout_nnz_per_neuron':float(np.count_nonzero(fine_weights,axis=0).mean()),
                    'nonzero_concept_biases':int(np.count_nonzero(fine_bias)),
                    'encoder_MSE':recon['MSE'] if cohort=='original_split' else np.nan,
                    'encoder_R2':recon['R2'] if cohort=='original_split' else np.nan,
                    'reconstruction_cases':recon['reconstruction_cases'] if cohort=='original_split' else np.nan,
                    **values}
                resource_runs.append(row);runs.append(row)
                for j,category in enumerate(p['evaluation_groups']):
                    feature_valid=np.isfinite(stats['feature'][:,j]);valid=np.isfinite(stats['truth'][:,j])
                    yy=stats['truth'][valid,j];pp=stats['pred'][valid,j]
                    tp=float((yy*pp).sum());tn=float(((1-yy)*(1-pp)).sum())
                    fp=float(((1-yy)*pp).sum());fn=float((yy*(1-pp)).sum())
                    denominator_rows.append({'dataset':dataset,'architecture':architecture,'cohort':cohort,
                        'setting':setting,'method':method,'repeat':repeat,'category':category,
                        'feature_n':int(feature_valid.sum()),'tendency_n':int(valid.sum())})
                    category_rows.append({'dataset':dataset,'architecture':architecture,'cohort':cohort,'setting':setting,
                        'method':method,'repeat':repeat,'category':category,'TP':tp,'TN':tn,'FP':fp,'FN':fn,
                        'sensitivity':tp/(tp+fn) if tp+fn else np.nan,'specificity':tn/(tn+fp) if tn+fp else np.nan,
                        'predicted_malignant_rate':float(pp.mean()),'neutral_prediction_rate':float(stats['neutral'][:,j].mean()),
                        'feature':float(np.nanmean(stats['feature'][:,j]))})
            if setting in PRIMARY:
                scores_dir=out/'predictions'/dataset/architecture/setting/method;scores_dir.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(scores_dir/('full_pool.npz' if repeat==-1 else f'repeat_{repeat}.npz'),
                    image_id=test_m.image_id.to_numpy(str),concepts=np.asarray(p['vocabulary_names']),ranking_scores=score_cache[key])
                stats=stats_cache[key]
                for j,category in enumerate(p['evaluation_groups']):
                    for i,image in enumerate(test_m.image_id):
                        case_rows.append({'dataset':dataset,'architecture':architecture,'setting':setting,'method':method,
                            'repeat':repeat,'image_id':image,'patient_unit':test_m.patient_id.iloc[i],'category':category,
                            'top_concept':p['vocabulary_names'][stats['top'][i,j]],'feature_hit':stats['feature'][i,j],
                            'reference_tendency':stats['truth'][i,j],'predicted_tendency':stats['pred'][i,j],
                            'neutral_prediction':stats['neutral'][i,j]})
        # Controls use training labels only and never inspect a test outcome.
        train_truth=d.stable_core.case_statistics(np.zeros_like(z[tr]),z[tr],p['evaluation_groups'],p['tendencies'])['truth']
        tendency=np.asarray(p['tendencies'])
        for repeat in [-1,*range(10)]:
            weight,_,_=d.get_draw(dataset,m,tr,repeat)
            counts_train=(z[tr]*weight[:,None]).sum(0)
            for method in ['Majority_concept','Majority_tendency']:
                scores=np.zeros((len(test_m),len(p['vocabulary_names'])))
                for j,(category,members) in enumerate(p['evaluation_groups'].items()):
                    members=np.asarray(members);allowed=members
                    if method=='Majority_tendency':
                        known=np.isfinite(train_truth[:,j]);ww=weight*known
                        if ww.sum()>0:
                            positive=np.sum(ww*np.nan_to_num(train_truth[:,j]))/ww.sum()>=.5
                            allowed=members[(tendency[members]==1)==positive]
                    selected_concept=allowed[counts_train[allowed].argmax()]
                    scores[:,selected_concept]=1
                    control_rows.append({'dataset':dataset,'architecture':architecture,'repeat':repeat,'method':method,
                        'category':category,'concept':p['vocabulary_names'][selected_concept]})
                original=d.stable_core.case_statistics(scores,labels,p['evaluation_groups'],p['tendencies'])
                for cohort,mask in cohorts.items():
                    stats=e.subset_stats(original,mask);values=d.stable_core.performance(stats)
                    states[(cohort,'training_controls',method,repeat)]=stats
                    row={'dataset':dataset,'architecture':architecture,'cohort':cohort,'setting':'training_controls',
                        'method':method,'repeat':repeat,'test_images':int(mask.sum()),'lambda':np.nan,
                        'candidate_id':'training_only_constant','candidate_family':'training_control',
                        'class_coefficients':0,'encoder_nnz_per_neuron':0.,'readout_nnz_per_neuron':0.,
                        'nonzero_concept_biases':len(p['evaluation_groups']),'encoder_MSE':np.nan,'encoder_R2':np.nan,
                        'reconstruction_cases':np.nan,**values}
                    resource_runs.append(row);runs.append(row)
                    for j,category in enumerate(p['evaluation_groups']):
                        fv=np.isfinite(stats['feature'][:,j]);valid=np.isfinite(stats['truth'][:,j])
                        yy=stats['truth'][valid,j];pp=stats['pred'][valid,j]
                        tp=float((yy*pp).sum());tn=float(((1-yy)*(1-pp)).sum());fp=float(((1-yy)*pp).sum());fn=float((yy*(1-pp)).sum())
                        denominator_rows.append({'dataset':dataset,'architecture':architecture,'cohort':cohort,
                            'setting':'training_controls','method':method,'repeat':repeat,'category':category,
                            'feature_n':int(fv.sum()),'tendency_n':int(valid.sum())})
                        category_rows.append({'dataset':dataset,'architecture':architecture,'cohort':cohort,'setting':'training_controls',
                            'method':method,'repeat':repeat,'category':category,'TP':tp,'TN':tn,'FP':fp,'FN':fn,
                            'sensitivity':tp/(tp+fn) if tp+fn else np.nan,'specificity':tn/(tn+fp) if tn+fp else np.nan,
                            'predicted_malignant_rate':float(pp.mean()),'neutral_prediction_rate':float(stats['neutral'][:,j].mean()),
                            'feature':float(np.nanmean(stats['feature'][:,j]))})
                for j,category in enumerate(p['evaluation_groups']):
                    for i,image in enumerate(test_m.image_id):
                        case_rows.append({'dataset':dataset,'architecture':architecture,'setting':'training_controls','method':method,
                            'repeat':repeat,'image_id':image,'patient_unit':test_m.patient_id.iloc[i],'category':category,
                            'top_concept':p['vocabulary_names'][original['top'][i,j]],'feature_hit':original['feature'][i,j],
                            'reference_tendency':original['truth'][i,j],'predicted_tendency':original['pred'][i,j],
                            'neutral_prediction':original['neutral'][i,j]})
        resource_frame=pd.DataFrame(resource_runs)
        for cohort,mask in cohorts.items():
            patient_ids=test_m.loc[mask,'patient_id'].to_numpy(str)
            unique,index=np.unique(patient_ids,return_inverse=True)
            counts=np.random.default_rng(20261106).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
            weights=counts[:,index].astype(float)
            draw_dir=out/'bootstrap_draws'/dataset;draw_dir.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(draw_dir/(cohort+'.npz'),patient_ids=unique,counts=counts,image_id=test_m.loc[mask,'image_id'].to_numpy(str))
            bootstrap={}
            points=resource_frame[resource_frame.cohort.eq(cohort)&resource_frame['repeat'].ge(0)]
            for setting,method in points[['setting','method']].drop_duplicates().itertuples(index=False,name=None):
                bootstrap[(setting,method)]=e.weighted_bootstrap([states[(cohort,setting,method,i)] for i in range(10)],weights)
            for setting in [name for name in resource_frame.setting.unique() if name not in ['original_reference','encoder_for_joint_final','encoder_for_strict_transfer']]:
                for method in ['CRysTal_L1_fusion','CRysTal_NNLS_fusion']:
                    if (setting,method) not in bootstrap:continue
                    comparators=[('original_reference',method),('original_reference','LE_L1'),('original_reference','nonnegative_LE')]
                    if setting in ['joint_final','strict_transfer']:
                        comparators += [(setting,'LE_L1'),(setting,'nonnegative_LE'),('encoder_for_'+setting,method)]
                        comparators += [('training_controls','Majority_concept'),('training_controls','Majority_tendency')]
                    current=points[points.setting.eq(setting)&points.method.eq(method)].set_index('repeat').sort_index()
                    for other_setting,other_method in comparators:
                        if (other_setting,other_method) not in bootstrap:continue
                        baseline=points[points.setting.eq(other_setting)&points.method.eq(other_method)].set_index('repeat').sort_index()
                        for metric in d.METRICS:
                            delta=current[metric]-baseline[metric]
                            draws=bootstrap[(setting,method)][metric]-bootstrap[(other_setting,other_method)][metric]
                            contrasts.append({'dataset':dataset,'architecture':architecture,'cohort':cohort,'setting':setting,
                                'method':method,'baseline_setting':other_setting,'baseline_method':other_method,'metric':metric,
                                'paired_mean':float(delta.mean()),'paired_SD':float(delta.std(ddof=1)),
                                'positive_repeats':int((delta>1e-12).sum()),'negative_repeats':int((delta<-1e-12).sum()),
                                'unchanged_repeats':int((abs(delta)<=1e-12).sum()),**e.intervals(draws)})
        print('Frozen test evaluated',dataset,architecture,len(resource_runs),'rows',flush=True)
        pd.DataFrame(runs).to_csv(out/'per_repeat_metrics.csv',index=False)
        pd.DataFrame(contrasts).to_csv(out/'paired_differences_and_CI.csv',index=False)
    frame=pd.DataFrame(runs);frame.to_csv(out/'per_repeat_metrics.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'paired_differences_and_CI.csv',index=False)
    pd.DataFrame(category_rows).to_csv(out/'per_category_confusion.csv',index=False)
    pd.DataFrame(denominator_rows).to_csv(out/'fixed_denominators.csv',index=False)
    pd.DataFrame(case_rows).to_csv(out/'primary_case_decisions.csv.gz',index=False)
    pd.DataFrame(control_rows).to_csv(out/'training_control_choices.csv',index=False)
    metrics=[*d.METRICS,'encoder_MSE','encoder_R2','encoder_nnz_per_neuron','readout_nnz_per_neuron',
             'nonzero_concept_biases','class_coefficients']
    frame[frame['repeat'].ge(0)].groupby(['dataset','architecture','cohort','setting','method'])[metrics].agg(['mean','std']).to_csv(out/'mean_SD.csv')
    d.check_hashes(d.HERE/'tuning_lock.json');d.check_hashes(d.HERE/'evaluation_lock.json')
    (d.HERE/'evaluation_status.json').write_text(json.dumps({'state':'all_frozen_evaluations_complete',
        'per_repeat_rows':len(frame),'case_decision_rows':len(case_rows),'comparisons_metric_rows':len(contrasts),
        'test_fitted_parameters':False,'post_test_search':False},indent=2))
    print('COMPLETE frozen evaluation',len(frame),'rows',flush=True)


if __name__=='__main__':main()
