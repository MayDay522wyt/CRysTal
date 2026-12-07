"""Rebuild every test metric and CI from locked models and actual references."""
import json
import numpy as np
import pandas as pd
import joint_data as d
from verify_and_lock_tuning import independent_top,independent_metrics


def independent_stats(top,labels,p):
    n,g=top.shape;tend=np.asarray(p['tendencies'])
    feature=np.full((n,g),np.nan);truth=np.full((n,g),np.nan)
    for j,members in enumerate(p['evaluation_groups'].values()):
        members=np.asarray(members);reference=labels[:,members]
        known=np.isfinite(reference).all(1);positive=np.nan_to_num(reference)>.5
        eligible=known&positive.any(1)
        feature[eligible,j]=labels[np.flatnonzero(eligible),top[eligible,j]]>.5
        benign=(positive&(tend[members]==-1)).any(1);malignant=(positive&(tend[members]==1)).any(1)
        valid=known&(benign^malignant);truth[valid,j]=malignant[valid]
    return {'feature':feature,'truth':truth,'pred':(tend[top]==1).astype(float)}


def independent_bootstrap(states,weights):
    result={key:[] for key in d.METRICS}
    for state in states:
        hit=state['feature'];known_f=np.isfinite(hit);den=weights@known_f.astype(float)
        numerator=weights@np.nan_to_num(hit)
        rate=np.divide(numerator,den,out=np.full_like(numerator,np.nan),where=den>0)
        y=np.nan_to_num(state['truth']);valid=np.isfinite(state['truth']);pred=state['pred']
        tp=weights@(valid*y*pred);tn=weights@(valid*(1-y)*(1-pred))
        fp=weights@(valid*(1-y)*pred);fn=weights@(valid*y*(1-pred))
        total=tp+tn+fp+fn
        accuracy=np.divide(tp+tn,total,out=np.full_like(tp,np.nan),where=total>0)
        fd=2*tp+fp+fn;f1=np.divide(2*tp,fd,out=np.zeros_like(tp),where=fd>0)
        md=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn));mcc=np.divide(tp*tn-fp*fn,md,out=np.zeros_like(tp),where=md>0)
        f1[total==0]=np.nan;mcc[total==0]=np.nan
        for name,value in [('macro_feature',rate),('macro_tendency',accuracy),('macro_MCC',mcc),('macro_F1',f1)]:result[name].append(value.mean(1))
    return {key:np.mean(value,axis=0) for key,value in result.items()}


def main():
    d.check_hashes(d.HERE/'tuning_lock.json');d.check_hashes(d.HERE/'evaluation_lock.json')
    out=d.HERE/'results';runs=pd.read_csv(out/'per_repeat_metrics.csv')
    pairs=pd.read_csv(out/'paired_differences_and_CI.csv')
    local=pd.read_csv(d.HERE/'all_local_selections.csv');refs=pd.read_csv(d.HERE/'all_raw_references.csv')
    transferred=pd.read_csv(d.HERE/'all_transfer_selections.csv')
    cases=pd.read_csv(out/'primary_case_decisions.csv.gz')
    case_groups={key:value for key,value in cases.groupby(['dataset','architecture','setting','method','repeat'])}
    control=pd.read_csv(out/'training_control_choices.csv')
    checked=0;ci_checked=0;case_checked=0
    for dataset,architecture in d.RESOURCES:
        p,m,z,a,r,tr=d.load_resource(dataset,architecture);te=m.split.eq('test').to_numpy()
        manifest=m.loc[te].reset_index(drop=True);labels=z[te];relevance=r[te]
        cohorts={'original_split':np.ones(len(manifest),bool)}
        if dataset=='breast':cohorts['exclude_exact_cross_split_duplicates']=~manifest.sha256.isin(set(m.loc[~te,'sha256'])).to_numpy()
        rows=[]
        for _,row in local[local.dataset.eq(dataset)&local.architecture.eq(architecture)].iterrows():
            item=row.to_dict();item['setting']=row.selection_setting;item['raw']=False;rows.append(item)
        for _,row in refs[refs.dataset.eq(dataset)&refs.architecture.eq(architecture)].iterrows():
            item=row.to_dict();item.update(setting='original_reference',raw=True);rows.append(item)
        for _,row in transferred[transferred.dataset.eq(dataset)&transferred.architecture.eq(architecture)].iterrows():
            item=row.to_dict();item.update(setting='strict_transfer',raw=False);rows.append(item)
        for row in list(rows):
            if row['setting'] in ['joint_final','strict_transfer']:
                item=row.copy();item.update(setting='encoder_for_'+row['setting'],raw=True);rows.append(item)
        states={};cache={}
        for row in rows:
            repeat=int(row['repeat']);method=row['method'];setting=row['setting']
            key=('raw' if row['raw'] else 'readout',row['weights_path'] if row['raw'] else row['readout_path'])
            if key not in cache:
                if row['raw']:
                    base=np.load(row['weights_path'],allow_pickle=False)['weights']
                    model={'fine_weights':base,'fine_bias':np.zeros(len(base)),'mode':np.asarray('direct')}
                else:model=np.load(row['readout_path'],allow_pickle=False)
                cache[key]=independent_top(relevance,model,p)
            top=cache[key];stats=independent_stats(top,labels,p)
            for cohort,mask in cohorts.items():
                metrics,den=independent_metrics(top[mask],labels[mask],p)
                expected=runs[runs.dataset.eq(dataset)&runs.architecture.eq(architecture)&runs.cohort.eq(cohort)&runs.setting.eq(setting)&runs.method.eq(method)&runs['repeat'].eq(repeat)]
                assert len(expected)==1
                for metric,value in metrics.items():np.testing.assert_allclose(value,expected.iloc[0][metric],atol=1e-12,rtol=0)
                states[(cohort,setting,method,repeat)]={name:value[mask] for name,value in stats.items()};checked+=1
            if setting in ['original_reference','joint_final','strict_transfer']:
                frame=case_groups[(dataset,architecture,setting,method,repeat)]
                assert len(frame)==len(manifest)*len(p['evaluation_groups'])
                pivot=frame.pivot(index='image_id',columns='category',values='top_concept').reindex(index=manifest.image_id,columns=list(p['evaluation_groups']))
                lookup={name:i for i,name in enumerate(p['vocabulary_names'])}
                np.testing.assert_array_equal(np.vectorize(lookup.__getitem__)(pivot.to_numpy()),top)
                scores_file=out/'predictions'/dataset/architecture/setting/method/('full_pool.npz' if repeat==-1 else f'repeat_{repeat}.npz')
                saved=np.load(scores_file,allow_pickle=False);np.testing.assert_array_equal(saved['image_id'],manifest.image_id.to_numpy(str))
                score_top=np.column_stack([np.asarray(ix)[saved['ranking_scores'][:,ix].argmax(1)] for ix in p['evaluation_groups'].values()])
                np.testing.assert_array_equal(score_top,top);case_checked+=len(frame)
        for repeat in [-1,*range(10)]:
            weight,_,_=d.get_draw(dataset,m,tr,repeat)
            prevalence=(z[tr]*weight[:,None]).sum(0)
            training_dummy=np.column_stack([np.full(tr.sum(),ix[0],int) for ix in p['evaluation_groups'].values()])
            training_truth=independent_stats(training_dummy,z[tr],p)['truth']
            for method in ['Majority_concept','Majority_tendency']:
                top_columns=[]
                for j,(name,members) in enumerate(p['evaluation_groups'].items()):
                    members=np.asarray(members);allowed=members
                    if method=='Majority_tendency':
                        known=np.isfinite(training_truth[:,j]);ww=weight*known
                        if ww.sum()>0:
                            positive=ww@np.nan_to_num(training_truth[:,j])/ww.sum()>=.5
                            allowed=members[(np.asarray(p['tendencies'])[members]==1)==positive]
                    chosen=allowed[prevalence[allowed].argmax()];top_columns.append(np.full(len(manifest),chosen,int))
                    cc=control[control.dataset.eq(dataset)&control.architecture.eq(architecture)&control['repeat'].eq(repeat)&control.method.eq(method)&control.category.eq(name)]
                    assert len(cc)==1 and cc.iloc[0].concept==p['vocabulary_names'][chosen]
                top=np.column_stack(top_columns);stats=independent_stats(top,labels,p)
                for cohort,mask in cohorts.items():
                    metrics,_=independent_metrics(top[mask],labels[mask],p)
                    expected=runs[runs.dataset.eq(dataset)&runs.architecture.eq(architecture)&runs.cohort.eq(cohort)&runs.setting.eq('training_controls')&runs.method.eq(method)&runs['repeat'].eq(repeat)].iloc[0]
                    for metric,value in metrics.items():np.testing.assert_allclose(value,expected[metric],atol=1e-12,rtol=0)
                    states[(cohort,'training_controls',method,repeat)]={name:value[mask] for name,value in stats.items()};checked+=1
                frame=case_groups[(dataset,architecture,'training_controls',method,repeat)]
                assert len(frame)==len(manifest)*len(p['evaluation_groups']);case_checked+=len(frame)
        for cohort,mask in cohorts.items():
            data=np.load(out/'bootstrap_draws'/dataset/(cohort+'.npz'),allow_pickle=False)
            unique,index=np.unique(manifest.loc[mask,'patient_id'].to_numpy(str),return_inverse=True)
            np.testing.assert_array_equal(unique,data['patient_ids'])
            np.testing.assert_array_equal(manifest.loc[mask,'image_id'].to_numpy(str),data['image_id'])
            weights=data['counts'][:,index].astype(float)
            current=pairs[pairs.dataset.eq(dataset)&pairs.architecture.eq(architecture)&pairs.cohort.eq(cohort)]
            needed=set(zip(current.setting,current.method))|set(zip(current.baseline_setting,current.baseline_method))
            boot={key:independent_bootstrap([states[(cohort,*key,i)] for i in range(10)],weights) for key in needed}
            for _,row in current.iterrows():
                delta=boot[(row.setting,row.method)][row.metric]-boot[(row.baseline_setting,row.baseline_method)][row.metric]
                finite=np.isfinite(delta);assert int(finite.sum())==row.valid_bootstrap_draws
                if finite.mean()>=.95:
                    values=np.quantile(delta[finite],[.025,.975,.00625,.99375])
                    np.testing.assert_allclose(values,row[['CI95_low','CI95_high','simultaneous4_low','simultaneous4_high']].to_numpy(float),atol=1e-11,rtol=0)
                ci_checked+=1
        print('Independently verified test',dataset,architecture,flush=True)
    assert checked==len(runs) and ci_checked==len(pairs) and case_checked==len(cases)
    denominator=pd.read_csv(out/'fixed_denominators.csv')
    groups=denominator.groupby(['dataset','architecture','cohort','category'])
    assert groups.feature_n.nunique().eq(1).all() and groups.tendency_n.nunique().eq(1).all()
    d.check_hashes(d.HERE/'tuning_lock.json');d.check_hashes(d.HERE/'evaluation_lock.json')
    result={'status':'PASS','test_metric_rows_independently_rebuilt':checked,'paired_metric_CIs_independently_rebuilt':ci_checked,
        'primary_case_category_rows_checked':case_checked,'reference_masks_identical_for_all_methods':True,
        'all_parameters_frozen_no_new_fitting':True,'scientific_locks_unchanged':True}
    (d.HERE/'verification/test_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
