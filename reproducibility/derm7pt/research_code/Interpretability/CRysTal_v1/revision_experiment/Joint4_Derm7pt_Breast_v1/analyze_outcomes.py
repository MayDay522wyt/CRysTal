"""Complete four-endpoint and breast-retention tables; no new fitting/selection."""
import json
import numpy as np
import pandas as pd
import joint_data as d
import evaluation_core as e


def main():
    assert json.loads((d.HERE/'verification/test_verification.json').read_text())['status']=='PASS'
    out=d.HERE/'results';runs=pd.read_csv(out/'per_repeat_metrics.csv')
    pairs=pd.read_csv(out/'paired_differences_and_CI.csv')
    repeated=runs[runs['repeat'].ge(0)]
    summary=[]
    for keys,frame in repeated.groupby(['dataset','architecture','cohort','setting','method']):
        row=dict(zip(['dataset','architecture','cohort','setting','method'],keys));row['n_repeats']=len(frame)
        for metric in d.METRICS:row[metric+'_mean']=frame[metric].mean();row[metric+'_SD']=frame[metric].std(ddof=1)
        summary.append(row)
    pd.DataFrame(summary).to_csv(out/'summary_flat.csv',index=False)
    successes=[]
    keys=['dataset','architecture','cohort','setting','method','baseline_setting','baseline_method']
    for grouping,frame in pairs.groupby(keys):
        assert len(frame)==4
        row=dict(zip(keys,grouping))
        row.update(positive_mean_metrics=int((frame.paired_mean>1e-12).sum()),negative_mean_metrics=int((frame.paired_mean<-1e-12).sum()),
            unchanged_mean_metrics=int((abs(frame.paired_mean)<=1e-12).sum()),positive_marginal_CIs=int((frame.CI95_low>0).sum()),
            positive_simultaneous4_CIs=int((frame.simultaneous4_low>0).sum()))
        row['all_four_mean_improved']=row['positive_mean_metrics']==4
        row['all_four_simultaneous_intervals_positive']=row['positive_simultaneous4_CIs']==4
        successes.append(row)
    pd.DataFrame(successes).to_csv(out/'all_four_metric_outcomes.csv',index=False)
    cases=pd.read_csv(out/'primary_case_decisions.csv.gz')
    original_ci=[];full_ci=[];checked_cases=0
    for dataset,architecture in d.RESOURCES:
        p,m,z,_,_,tr=d.load_resource(dataset,architecture);te=m.split.eq('test').to_numpy()
        manifest=m.loc[te].reset_index(drop=True);labels=z[te];categories=list(p['evaluation_groups']);tend=np.asarray(p['tendencies'])
        reference_truth=np.full((len(manifest),len(categories)),np.nan);feature_valid=np.zeros_like(reference_truth,bool)
        word_group=np.full(len(p['vocabulary_names']),-1,int)
        for j,members in enumerate(p['evaluation_groups'].values()):
            members=np.asarray(members);word_group[members]=j
            ref=labels[:,members];known=np.isfinite(ref).all(1);positive=np.nan_to_num(ref)>.5
            feature_valid[:,j]=known&positive.any(1)
            benign=(positive&(tend[members]==-1)).any(1);malignant=(positive&(tend[members]==1)).any(1)
            valid=known&(benign^malignant);reference_truth[valid,j]=malignant[valid]
        part=cases[cases.dataset.eq(dataset)&cases.architecture.eq(architecture)].copy()
        ii=pd.Index(manifest.image_id).get_indexer(part.image_id)
        gg=part.category.map({name:i for i,name in enumerate(categories)}).to_numpy(int)
        cc=part.top_concept.map({name:i for i,name in enumerate(p['vocabulary_names'])}).to_numpy(int)
        assert (ii>=0).all();np.testing.assert_array_equal(word_group[cc],gg)
        hits=np.where(feature_valid[ii,gg],labels[ii,cc]>.5,np.nan)
        np.testing.assert_allclose(part.feature_hit.to_numpy(float),hits,rtol=0,atol=0,equal_nan=True)
        np.testing.assert_allclose(part.reference_tendency.to_numpy(float),reference_truth[ii,gg],rtol=0,atol=0,equal_nan=True)
        np.testing.assert_array_equal(part.predicted_tendency.to_numpy(float),(tend[cc]==1).astype(float))
        np.testing.assert_array_equal(part.neutral_prediction.to_numpy(bool),tend[cc]==0)
        checked_cases+=len(part)
        states={}
        for (setting,method,repeat),frame in part.groupby(['setting','method','repeat']):
            arrays={}
            for field,target in [('feature_hit','feature'),('reference_tendency','truth'),('predicted_tendency','pred')]:
                arrays[target]=frame.pivot(index='image_id',columns='category',values=field).reindex(index=manifest.image_id,columns=categories).to_numpy(float)
            states[(setting,method,int(repeat))]=arrays
        cohorts={'original_split':np.ones(len(manifest),bool)}
        if dataset=='breast':cohorts['exclude_exact_cross_split_duplicates']=~manifest.sha256.isin(set(m.loc[~te,'sha256'])).to_numpy()
        for cohort,mask in cohorts.items():
            draw=np.load(out/'bootstrap_draws'/dataset/(cohort+'.npz'),allow_pickle=False)
            unique,index=np.unique(manifest.loc[mask,'patient_id'].to_numpy(str),return_inverse=True)
            np.testing.assert_array_equal(unique,draw['patient_ids']);weights=draw['counts'][:,index].astype(float)
            def selected(setting,method,repeats):
                return [{name:array[mask] for name,array in states[(setting,method,repeat)].items()} for repeat in repeats]
            boot_original={method:e.weighted_bootstrap(selected('original_reference',method,range(10)),weights) for method in d.METHODS}
            for method in ['CRysTal_L1_fusion','CRysTal_NNLS_fusion']:
                for baseline in ['LE_L1','nonnegative_LE']:
                    point_c=repeated[repeated.dataset.eq(dataset)&repeated.architecture.eq(architecture)&repeated.cohort.eq(cohort)&repeated.setting.eq('original_reference')&repeated.method.eq(method)].set_index('repeat')
                    point_o=repeated[repeated.dataset.eq(dataset)&repeated.architecture.eq(architecture)&repeated.cohort.eq(cohort)&repeated.setting.eq('original_reference')&repeated.method.eq(baseline)].set_index('repeat')
                    for metric in d.METRICS:
                        delta=point_c[metric]-point_o[metric]
                        original_ci.append({'dataset':dataset,'architecture':architecture,'cohort':cohort,'method':method,
                            'baseline_method':baseline,'metric':metric,'paired_mean':delta.mean(),'paired_SD':delta.std(ddof=1),
                            **e.intervals(boot_original[method][metric]-boot_original[baseline][metric])})
            # Full-pool fits were fixed before testing and are never selected as a best seed.
            settings=['joint_final']+(['strict_transfer'] if dataset=='breast' else [])
            needed={('original_reference',method) for method in d.METHODS}
            needed|={(setting,method) for setting in settings for method in d.METHODS}
            full_boot={key:e.weighted_bootstrap(selected(*key,[-1]),weights) for key in needed}
            full_points=runs[runs.dataset.eq(dataset)&runs.architecture.eq(architecture)&runs.cohort.eq(cohort)&runs['repeat'].eq(-1)].set_index(['setting','method'])
            for setting in settings:
                for method in ['CRysTal_L1_fusion','CRysTal_NNLS_fusion']:
                    baseline_keys=[('original_reference',method),('original_reference','LE_L1'),('original_reference','nonnegative_LE'),(setting,'LE_L1'),(setting,'nonnegative_LE')]
                    for base_setting,baseline in baseline_keys:
                        for metric in d.METRICS:
                            point=float(full_points.loc[(setting,method),metric]-full_points.loc[(base_setting,baseline),metric])
                            full_ci.append({'dataset':dataset,'architecture':architecture,'cohort':cohort,'setting':setting,
                                'method':method,'baseline_setting':base_setting,'baseline_method':baseline,'metric':metric,
                                'paired_difference':point,'scope':'separate fixed full-pool fit; not a best repeated run',
                                **e.intervals(full_boot[(setting,method)][metric]-full_boot[(base_setting,baseline)][metric])})
        print('Audited decisions and original/full-pool effects',dataset,architecture,flush=True)
    assert checked_cases==len(cases)
    pd.DataFrame(original_ci).to_csv(out/'original_C_minus_LE_reference_CI.csv',index=False)
    pd.DataFrame(full_ci).to_csv(out/'separate_full_pool_differences_CI.csv',index=False)
    # Retention is metric-specific: absence of an old advantage is not a lost advantage.
    original_table=pd.DataFrame(original_ci);retention=[]
    for _,row in pairs[pairs.dataset.eq('breast')&pairs.setting.isin(['joint_final','strict_transfer'])&pairs.baseline_setting.eq('original_reference')&pairs.baseline_method.isin(['LE_L1','nonnegative_LE'])].iterrows():
        old=original_table[original_table.dataset.eq(row.dataset)&original_table.architecture.eq(row.architecture)&original_table.cohort.eq(row.cohort)&original_table.method.eq(row.method)&original_table.baseline_method.eq(row.baseline_method)&original_table.metric.eq(row.metric)].iloc[0]
        old_positive=old.paired_mean>1e-12;new_positive=row.paired_mean>1e-12
        label='retained_positive_point_advantage' if old_positive and new_positive else 'lost_positive_point_advantage' if old_positive else 'new_positive_point_advantage' if new_positive else 'neither_old_nor_new_point_advantage'
        retention.append({'architecture':row.architecture,'cohort':row.cohort,'setting':row.setting,'method':row.method,
            'baseline_method':row.baseline_method,'metric':row.metric,'original_margin':old.paired_mean,
            'original_CI95_low':old.CI95_low,'original_CI95_high':old.CI95_high,'changed_margin':row.paired_mean,
            'changed_CI95_low':row.CI95_low,'changed_CI95_high':row.CI95_high,'point_retention':label})
    pd.DataFrame(retention).to_csv(out/'breast_advantage_retention.csv',index=False)
    (d.HERE/'verification/decision_fields_verification.json').write_text(json.dumps({'status':'PASS',
        'all_case_fields_checked_against_original_annotations':checked_cases,'fields':['feature_hit','reference_tendency','predicted_tendency','neutral_prediction','category_membership'],
        'no_new_fits_or_choices':True},indent=2))
    d.check_hashes(d.HERE/'tuning_lock.json');d.check_hashes(d.HERE/'evaluation_lock.json')
    print('COMPLETE outcome analysis and decision audit',checked_cases,flush=True)


if __name__=='__main__':main()
