"""Evaluate the complete frozen selection, without new fits or test-based choices."""
import importlib.util
import json
import numpy as np
import pandas as pd
from fit_tune import HERE,JOINT,PLAN,d,core

spec=importlib.util.spec_from_file_location('alpha_eval_core',JOINT/'evaluation_core.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
spec=importlib.util.spec_from_file_location('alpha_eval_independent',JOINT/'verify_and_lock_tuning.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def variant(row):
    key=row.selection_family+'__'+row.selection_rule
    return key+'__'+row.readout if row.selection_rule=='fixed_control' else key


def main():
    d.check_hashes(HERE/'tuning_lock.json')
    assert json.loads((HERE/'tuning_verification.json').read_text())['status']=='PASS'
    out=HERE/'results';out.mkdir(exist_ok=False)
    (HERE/'evaluation_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in [HERE/'evaluate.py',HERE/'tuning_lock.json',JOINT/'evaluation_core.py']},indent=2))
    selections=pd.read_csv(HERE/'all_selections.csv');all_runs=[];contrasts=[];confusions=[];checked=0
    for dataset,architecture in PLAN['resources']:
        p,m,z,a,r,_=d.load_resource(dataset,architecture);te=m.split.eq('test').to_numpy()
        manifest=m.loc[te].reset_index(drop=True);labels=z[te];relevance=r[te]
        chosen=selections[selections.dataset.eq(dataset)&selections.architecture.eq(architecture)].copy()
        chosen['variant']=[variant(row) for _,row in chosen.iterrows()]
        keys=sorted(chosen.variant.unique());assert len(keys)==40
        key_index={name:j for j,name in enumerate(keys)};n=len(manifest);groups=len(p['evaluation_groups'])
        scores_bank=np.empty((11,40,n,len(p['vocabulary_names'])))
        top_bank=np.empty((11,40,n,groups),np.int32)
        resource_runs=[];states={};readouts={}
        cohorts={'original_split':np.ones(n,bool)}
        if dataset=='breast':cohorts['exclude_exact_cross_split_duplicates']=~manifest.sha256.isin(set(m.loc[~te,'sha256'])).to_numpy()
        for repeat_position,repeat in enumerate(PLAN['repeats']):
            frame=chosen[chosen['repeat'].eq(repeat)]
            assert sorted(frame.variant)==keys
            for _,row in frame.iterrows():
                model=np.load(row.readout_path,allow_pickle=False)
                score=core.readout_scores(relevance,model['weights'])[row.readout]
                stat=d.stable_core.case_statistics(score,labels,p['evaluation_groups'],p['tendencies'])
                rec=d.stable_core.reconstruction(labels,a[te],model)
                top=stat['top'];readouts[(row.variant,repeat)]=row.readout
                scores_bank[repeat_position,key_index[row.variant]]=score
                top_bank[repeat_position,key_index[row.variant]]=top
                tie=np.column_stack([(score[:,ix]==score[:,ix].max(1,keepdims=True)).sum(1)>1 for ix in p['evaluation_groups'].values()])
                nonpositive=np.column_stack([score[:,ix].max(1)<=0 for ix in p['evaluation_groups'].values()])
                similar=core.similarity(model['fusion']) if 'fusion' in model.files and model['fusion'].size else {}
                for cohort,mask in cohorts.items():
                    st=e.subset_stats(stat,mask);states[(cohort,row.variant,repeat)]=st
                    metrics=d.stable_core.performance(st)
                    independent,den=audit.independent_metrics(top[mask],labels[mask],p)
                    for name in d.METRICS:np.testing.assert_allclose(metrics[name],independent[name],atol=1e-12,rtol=0)
                    checked+=1
                    record=dict(dataset=dataset,architecture=architecture,cohort=cohort,repeat=repeat,
                        variant=row.variant,selection_family=row.selection_family,selection_rule=row.selection_rule,
                        actual_family=row.family,candidate_id=row.candidate_id,strength=row.strength,readout=row.readout,
                        fallback_original=bool(row.get('fallback_original',False)) if pd.notna(row.get('fallback_original',False)) else False,
                        test_images=int(mask.sum()),test_top1_tie_fraction=float(tie[mask].mean()),test_all_nonpositive_group_fraction=float(nonpositive[mask].mean()),
                        encoder_MSE=rec['MSE'] if cohort=='original_split' else np.nan,
                        encoder_R2=rec['R2'] if cohort=='original_split' else np.nan,
                        nonzero_concepts_per_neuron=float(np.count_nonzero(model['weights'],axis=0).mean()),
                        **similar,**metrics)
                    resource_runs.append(record);all_runs.append(record)
                    yy=np.nan_to_num(st['truth']);pp=st['pred'];known=np.isfinite(st['truth'])
                    for g,name in enumerate(p['evaluation_groups']):
                        valid=known[:,g];y=yy[valid,g];pr=pp[valid,g]
                        confusions.append(dict(dataset=dataset,architecture=architecture,cohort=cohort,repeat=repeat,variant=row.variant,
                            category=name,feature_n=int(np.isfinite(st['feature'][:,g]).sum()),tendency_n=int(valid.sum()),
                            feature=float(np.nanmean(st['feature'][:,g])),TP=int((y*pr).sum()),TN=int(((1-y)*(1-pr)).sum()),
                            FP=int(((1-y)*pr).sum()),FN=int((y*(1-pr)).sum())))
        dest=out/dataset/architecture;dest.mkdir(parents=True)
        np.savez_compressed(dest/'all_selected_case_predictions.npz',ranking_scores=scores_bank,top_concept_index=top_bank,
            repeats=np.asarray(PLAN['repeats']),variants=np.asarray(keys),image_id=manifest.image_id.to_numpy(str),
            patient_unit=manifest.patient_id.to_numpy(str),concepts=np.asarray(p['vocabulary_names']),
            categories=np.asarray(list(p['evaluation_groups'])))
        manifest.to_csv(dest/'fixed_test_manifest.csv',index=False)
        points=pd.DataFrame(resource_runs)
        for cohort,mask in cohorts.items():
            original=JOINT/'results/bootstrap_draws'/dataset/(cohort+'.npz')
            draws=np.load(original,allow_pickle=False)
            units,index=np.unique(manifest.loc[mask,'patient_id'].to_numpy(str),return_inverse=True)
            np.testing.assert_array_equal(units,draws['patient_ids']);counts=draws['counts'][:,index].astype(float)
            np.savez_compressed(dest/(cohort+'_bootstrap_draws.npz'),case_ids=manifest.loc[mask,'image_id'].to_numpy(str),counts=counts)
            caches={}
            def boot(variant_names):
                cache_key=tuple(variant_names)
                if cache_key not in caches:
                    caches[cache_key]=e.weighted_bootstrap([states[(cohort,key,i)] for i,key in enumerate(variant_names)],counts)
                return caches[cache_key]
            primary_variants=[key for key in keys if '__fixed_control__' not in key]
            primary_variants.extend([key for key in keys if key.startswith(('original_NNLS__fixed_control__','equal_one__fixed_control__'))])
            for name in primary_variants:
                c=boot([name]*10)
                comparisons={
                    'original_NNLS':'original_NNLS__fixed_control__signed_LRP',
                    'original_LE_L1':'LE_L1__fixed_control__signed_LRP',
                    'original_nonnegative_LE':'nonnegative_LE__fixed_control__signed_LRP',
                    'equal_one':'equal_one__fixed_control__signed_LRP'}
                for baseline,baseline_key in list(comparisons.items())+[('matched_ReLU_LE_L1',None)]:
                    baseline_names=[baseline_key]*10 if baseline_key else ['LE_L1__fixed_control__'+readouts[(name,i)] for i in range(10)]
                    b=boot(baseline_names)
                    cpoints=points[points.cohort.eq(cohort)&points.variant.eq(name)&points['repeat'].ge(0)].set_index('repeat')
                    bpoints=[points[points.cohort.eq(cohort)&points.variant.eq(key)&points['repeat'].eq(i)].iloc[0] for i,key in enumerate(baseline_names)]
                    for metric in d.METRICS:
                        delta=np.array([cpoints.loc[i,metric]-bpoints[i][metric] for i in range(10)])
                        contrasts.append(dict(dataset=dataset,architecture=architecture,cohort=cohort,variant=name,
                            baseline=baseline,metric=metric,paired_mean=float(delta.mean()),paired_SD=float(delta.std(ddof=1)),
                            positive_repeats=int((delta>1e-12).sum()),negative_repeats=int((delta<-1e-12).sum()),
                            **e.intervals(c[metric]-b[metric])))
        print('COMPLETE frozen test and independent metrics',dataset,architecture,flush=True)
    runs=pd.DataFrame(all_runs);runs.to_csv(out/'per_repeat_metrics.csv',index=False)
    repeated=runs[runs['repeat'].ge(0)]
    summary=repeated.groupby(['dataset','architecture','cohort','variant'])[d.METRICS+
        ['alpha_CV_mean','alpha_std_between_groups_mean','test_top1_tie_fraction','test_all_nonpositive_group_fraction','encoder_R2','encoder_MSE','nonzero_concepts_per_neuron']].agg(['mean','std'])
    summary.to_csv(out/'mean_SD.csv')
    flat=[]
    for key,frame in repeated.groupby(['dataset','architecture','cohort','variant']):
        row=dict(zip(['dataset','architecture','cohort','variant'],key))
        for metric in d.METRICS:row[metric+'_mean']=frame[metric].mean();row[metric+'_SD']=frame[metric].std(ddof=1)
        row['alpha_CV_mean']=frame.alpha_CV_mean.mean();row['ReLU_LRP_selected_repeats']=int(frame.readout.eq('ReLU_LRP').sum())
        row['ReLU_concept_selected_repeats']=int(frame.readout.eq('ReLU_concept').sum());row['fallback_repeats']=int(frame.fallback_original.sum())
        flat.append(row)
    pd.DataFrame(flat).to_csv(out/'summary_flat.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'paired_differences_CI.csv',index=False)
    pd.DataFrame(confusions).to_csv(out/'per_category_confusions.csv',index=False)
    d.check_hashes(HERE/'tuning_lock.json')
    (HERE/'test_verification.json').write_text(json.dumps(dict(status='PASS',independent_test_metric_rows_checked=checked,
        no_test_fitted_parameters=True,no_post_test_selection=True,all_selected_predictions_saved=True),indent=2))
    print('ALL EVALUATIONS COMPLETE',len(runs),len(contrasts),flush=True)


if __name__=='__main__':main()
