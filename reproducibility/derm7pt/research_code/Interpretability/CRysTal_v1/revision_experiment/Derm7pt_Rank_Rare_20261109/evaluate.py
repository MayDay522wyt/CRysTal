"""Frozen full-reference and explicitly restricted-scope evaluation, including LE controls."""
import importlib.util
import json
import numpy as np
import pandas as pd
from common import HERE,JOINT,PLAN,VIEWS,d,folder,scores

spec=importlib.util.spec_from_file_location('rank_rare_eval_core',JOINT/'evaluation_core.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)


def main():
    d.check_hashes(HERE/'tuning_lock.json')
    out=HERE/'results';out.mkdir(exist_ok=False)
    (HERE/'evaluation_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in [HERE/'evaluate.py',HERE/'tuning_lock.json',JOINT/'evaluation_core.py']},indent=2))
    p,m,z,a,r,tr=d.load_resource('Derm7pt','resnet50');test=m.split.eq('test').to_numpy()
    labels=z[test];manifest=m.loc[test].reset_index(drop=True);n=len(manifest)
    selections=pd.read_csv(HERE/'all_selections.csv');selections['variant']=selections.selection_family+'__'+selections.selection_rule
    keys=sorted(selections.variant.unique());assert len(keys)==11
    predictions=[];runs=[];states={};coverage=[];category_rows=[]
    for view in VIEWS:
        keep=np.load(folder(view,-1)/'response_only_C.npz',allow_pickle=False)['keep_concepts']
        removed_reference=np.column_stack([(labels[:,np.asarray(ix)[~keep[np.asarray(ix)]]]>.5).any(1) for ix in p['evaluation_groups'].values()])
        for j,name in enumerate(p['evaluation_groups']):
            coverage.append(dict(view=view,category=name,total_images=n,full_reference_rows=n,
                retained_concept_reference_rows=int((~removed_reference[:,j]).sum()),excluded_reference_rows=int(removed_reference[:,j].sum())))
        score_bank=np.empty((11,11,n,len(p['vocabulary_names'])));top_bank=np.empty((11,11,n,len(p['evaluation_groups'])),int)
        for ri,repeat in enumerate(PLAN['repeats']):
            frame=selections[selections.view.eq(view)&selections['repeat'].eq(repeat)].set_index('variant')
            for vi,name in enumerate(keys):
                row=frame.loc[name];model=np.load(row.readout_path,allow_pickle=False)
                raw=scores(r[test],model,p);stat=d.stable_core.case_statistics(raw,labels,p['evaluation_groups'],p['tendencies'])
                assert np.all(keep[stat['top']])
                score_bank[ri,vi]=raw;top_bank[ri,vi]=stat['top']
                reconstruction=d.stable_core.reconstruction(labels,a[test],model)
                for scope in ['full_reference','retained_concept_scope']:
                    st={key:value.copy() for key,value in stat.items()}
                    if scope=='retained_concept_scope':
                        st['feature'][removed_reference]=np.nan;st['truth'][removed_reference]=np.nan
                    else:assert np.isfinite(st['feature']).sum()==n*len(p['evaluation_groups'])
                    states[(view,name,repeat,scope)]=st
                    value=d.stable_core.performance(st)
                    runs.append(dict(view=view,scope=scope,repeat=repeat,variant=name,actual_family=row.family,mu=row.mu,
                        images=n,prediction_vocabulary=int(keep.sum()),feature_reference_rows=int(np.isfinite(st['feature']).sum()),
                        tendency_reference_rows=int(np.isfinite(st['truth']).sum()),encoder_R2=reconstruction['R2'],encoder_MSE=reconstruction['MSE'],
                        nnz_concepts_per_neuron=float(np.count_nonzero(model['weights'],axis=0).mean()),**value))
                    for j,category in enumerate(p['evaluation_groups']):
                        valid=np.isfinite(st['truth'][:,j]);y=st['truth'][valid,j];pred=st['pred'][valid,j]
                        category_rows.append(dict(view=view,scope=scope,repeat=repeat,variant=name,category=category,
                            feature_n=int(np.isfinite(st['feature'][:,j]).sum()),tendency_n=int(valid.sum()),
                            TP=int((y*pred).sum()),TN=int(((1-y)*(1-pred)).sum()),FP=int(((1-y)*pred).sum()),FN=int((y*(1-pred)).sum())))
        np.savez_compressed(out/f'view_{view}_all_selected_predictions.npz',ranking_scores=score_bank,top_concept_index=top_bank,
            repeats=np.asarray(PLAN['repeats']),variants=np.asarray(keys),image_id=manifest.image_id.to_numpy(str),
            concepts=np.asarray(p['vocabulary_names']),categories=np.asarray(list(p['evaluation_groups'])),keep_concepts=keep,
            removed_reference=removed_reference)
        print('Scored complete fixed evaluation view',view,flush=True)
    runs=pd.DataFrame(runs);runs.to_csv(out/'per_repeat_metrics.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'reference_coverage.csv',index=False)
    pd.DataFrame(category_rows).to_csv(out/'per_category_confusions.csv',index=False)
    manifest.to_csv(out/'fixed_test_manifest.csv',index=False)
    draw=np.load(JOINT/'results/bootstrap_draws/Derm7pt/original_split.npz',allow_pickle=False)
    units,index=np.unique(manifest.patient_id.to_numpy(str),return_inverse=True)
    np.testing.assert_array_equal(units,draw['patient_ids']);counts=draw['counts'][:,index].astype(float)
    np.savez_compressed(out/'bootstrap_draws.npz',case_ids=manifest.image_id.to_numpy(str),counts=counts)
    comparisons=[];boots={};original_control_points=[]
    def boot(view,name,scope):
        key=(view,name,scope)
        if key not in boots:boots[key]=e.weighted_bootstrap([states[(view,name,i,scope)] for i in range(10)],counts)
        return boots[key]
    for view in VIEWS:
        removed=np.load(out/f'view_{view}_all_selected_predictions.npz',allow_pickle=False)['removed_reference']
        for scope in ['full_reference','retained_concept_scope']:
            # Original unfiltered LE is evaluated on the identical reference rows for each view.
            original_sets={};original_boots={}
            for label,source in [('original_fixed_LE','LE_same_vocab__fixed_control'),('original_full_C','CR_response_only__fixed_control')]:
                original=[]
                for repeat in range(10):
                    st={key:value.copy() for key,value in states[(0,source,repeat,'full_reference')].items()}
                    if scope=='retained_concept_scope':st['feature'][removed]=np.nan;st['truth'][removed]=np.nan
                    original.append(st)
                    original_control_points.append(dict(view=view,scope=scope,repeat=repeat,baseline=label,**d.stable_core.performance(st)))
                original_sets[label]=original;original_boots[label]=e.weighted_bootstrap(original,counts)
            for name in keys:
                if name.endswith('fixed_control'):continue
                point=runs[runs.view.eq(view)&runs.scope.eq(scope)&runs.variant.eq(name)&runs['repeat'].ge(0)].set_index('repeat')
                bnames=['original_fixed_LE','original_full_C','LE_same_vocabulary','C_same_vocabulary_response_only']
                for bname in bnames:
                    basekey='LE_same_vocab__fixed_control' if bname=='LE_same_vocabulary' else 'CR_response_only__fixed_control'
                    if bname in original_sets:
                        b=original_boots[bname];basepoints=[d.stable_core.performance(st) for st in original_sets[bname]]
                    else:
                        b=boot(view,basekey,scope)
                        basepoints=runs[runs.view.eq(view)&runs.scope.eq(scope)&runs.variant.eq(basekey)&runs['repeat'].ge(0)].set_index('repeat')
                        basepoints=[basepoints.loc[i].to_dict() for i in range(10)]
                    c=boot(view,name,scope)
                    for metric in d.METRICS:
                        delta=np.array([point.loc[i,metric]-basepoints[i][metric] for i in range(10)])
                        comparisons.append(dict(view=view,scope=scope,variant=name,baseline=bname,metric=metric,
                            paired_mean=float(delta.mean()),paired_SD=float(delta.std(ddof=1)),
                            positive_repeats=int((delta>1e-12).sum()),negative_repeats=int((delta<-1e-12).sum()),
                            **e.intervals(c[metric]-b[metric])))
    pd.DataFrame(comparisons).to_csv(out/'paired_differences_CI.csv',index=False)
    pd.DataFrame(original_control_points).to_csv(out/'original_controls_on_each_reference_scope.csv',index=False)
    summary=[]
    for key,frame in runs[runs['repeat'].ge(0)].groupby(['view','scope','variant']):
        row=dict(zip(['view','scope','variant'],key))
        for metric in d.METRICS:row[metric+'_mean']=frame[metric].mean();row[metric+'_SD']=frame[metric].std(ddof=1)
        row['retained_concepts']=int(frame.prediction_vocabulary.iloc[0]);row['feature_reference_rows']=int(frame.feature_reference_rows.iloc[0])
        summary.append(row)
    pd.DataFrame(summary).to_csv(out/'mean_SD.csv',index=False)
    d.check_hashes(HERE/'tuning_lock.json')
    (HERE/'evaluation_status.json').write_text(json.dumps(dict(state='complete',test_images=n,metric_rows=len(runs),
        no_test_fitted_parameters=True,threshold10_alias_of5=True),indent=2))
    print('ALL RANK/RARE EVALUATION COMPLETE',len(runs),len(comparisons),flush=True)


if __name__=='__main__':main()
