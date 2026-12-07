"""Independent result reconstruction plus complete category/transition diagnostics."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT/'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/inputs'
OLD = ROOT/'revision_experiment/Derm7pt_Rank_Rare_20261109/results'
METRICS = ['macro_tendency','macro_feature','macro_MCC','macro_F1','macro_balanced_accuracy']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(path):
    for name,digest in json.loads(Path(path).read_text()).items():
        assert sha(name)==digest,name


def calculate(top, truth, tendency, weights):
    feature = top == truth
    y = (tendency[truth] == 1).astype(float)
    pred = (tendency[top] == 1).astype(float)
    tp,tn = weights@(y*pred), weights@((1-y)*(1-pred))
    fp,fn = weights@((1-y)*pred), weights@(y*(1-pred))
    den = tp+tn+fp+fn
    fden = 2*tp+fp+fn
    mden = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    f1 = np.divide(2*tp,fden,out=np.zeros_like(tp),where=fden>0)
    mcc = np.divide(tp*tn-fp*fn,mden,out=np.zeros_like(tp),where=mden>0)
    sensitivity = tp/(tp+fn);specificity=tn/(tn+fp)
    return dict(macro_tendency=((tp+tn)/den).mean(1),
        macro_feature=((weights@feature.astype(float))/den).mean(1),macro_F1=f1.mean(1),macro_MCC=mcc.mean(1),
        macro_balanced_accuracy=((sensitivity+specificity)/2).mean(1))


def main():
    assert json.loads((HERE/'status.json').read_text())['state']=='evaluated'
    check(HERE/'input_lock.json');check(HERE/'all_tuning_lock.json')
    check(HERE/'numerical_refinement_lock.json')
    for path in HERE.glob('fitting/*/tuning_lock.json'):check(path)
    out=HERE/'results'
    vocab=pd.read_csv(SOURCE/'vocabulary.csv');concepts=vocab.concept.tolist();tendency=vocab.tendency.to_numpy(int)
    groups={g:np.flatnonzero(vocab.fit_group.eq(g)) for g in vocab.fit_group.unique()}
    bank=np.load(out/'fixed_test_predictions.npz',allow_pickle=False)
    np.testing.assert_array_equal(bank['concepts'],concepts);np.testing.assert_array_equal(bank['categories'],list(groups))
    counts=np.load(OLD/'bootstrap_draws.npz',allow_pickle=False)
    np.testing.assert_array_equal(bank['image_id'],counts['case_ids']);weights=counts['counts']
    annotation=pd.read_csv(HERE/'official_annotation_copy.csv').set_index('image_id')
    label=annotation.loc[bank['image_id'],concepts].to_numpy()
    np.testing.assert_array_equal(label,bank['reference_labels'])
    truth=np.stack([ix[label[:,ix].argmax(1)] for ix in groups.values()],1)
    assert len(bank['image_id'])==395 and weights.shape==(2000,395)
    points=pd.read_csv(out/'per_repeat_metrics.csv');pairs=pd.read_csv(out/'paired_differences_CI.csv')
    selected=pd.read_csv(HERE/'all_selections.csv')
    tuning=pd.read_csv(HERE/'all_tuning_candidates.csv')
    assert len(tuning)==121 and len(selected)==44
    assert set(tuning['repeat'])==set([-1,*range(10)])
    # Independently reconstruct both selection rules from every candidate, including losses.
    for repeat in [-1,*range(10)]:
        pool=tuning[tuning['repeat']==repeat].copy()
        selection=selected[selected['repeat']==repeat]
        original=selection[selection.variant.eq('CR_response_only')].iloc[0]
        le=selection[selection.variant.eq('LE_fixed')].iloc[0]
        order=['macro_tendency','macro_feature','macro_MCC','macro_F1']
        env=np.maximum([original['tune_'+k] for k in order],[le['tune_'+k] for k in order])
        for name in ['CR_aux_tendency_first','CR_aux_balanced']:
            def key(row):
                v=np.array([row['tune_'+k] for k in order])
                prefix=(-(v-env).min(),-(v-env).mean()) if name=='CR_aux_balanced' else ()
                return (*prefix,*(-v),row['mu'],row['candidate_id'])
            expected=min(pool.to_dict('records'),key=key)
            actual=selection[selection.variant.eq(name)].iloc[0]
            assert actual.candidate_id==expected['candidate_id']
        # Training multiplicities and folds are identical to the previous paired fits.
        folder=HERE/'fitting'/('full_pool' if repeat==-1 else f'repeat_{repeat}')
        draw=pd.read_csv(folder/'training_draw.csv').set_index('patient_id')
        if repeat>=0:
            old=pd.read_csv(ROOT/f'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/fitting/repeat_{repeat}/draw.csv').set_index('patient_id')
            for column in ['multiplicity','fold']:
                np.testing.assert_array_equal(draw[column],old.loc[draw.index,column])
        diag=json.loads((folder/'optimizer.json').read_text())
        assert diag['max_projected_KKT']<=3e-5
    features=np.load(SOURCE/'frozen_resnet50_features.npz',allow_pickle=False)
    ix=pd.Index(features['image_id']).get_indexer(bank['image_id']);assert (ix>=0).all()
    response=features['activations'][ix].astype(float);relevance=features['relevance'][ix].astype(float)
    diagnostic_prediction=features['logits'][ix].argmax(1)
    manifest=pd.read_csv(HERE/'original_manifest_copy.csv').set_index('image_id').loc[bank['image_id']]
    diagnostic_accuracy=float((diagnostic_prediction==manifest.diagnosis.to_numpy()).mean())
    concordance=[]
    bootstrap_bank={};states={};metric_checked=0
    for vi,name in enumerate(bank['variants']):
        repeated=[]
        for ri,repeat in enumerate(bank['repeats']):
            raw=bank['ranking_scores'][ri,vi];top=bank['top_concept_index'][ri,vi]
            expected=np.stack([ix[raw[:,ix].argmax(1)] for ix in groups.values()],1)
            np.testing.assert_array_equal(top,expected)
            row=points[(points['repeat']==repeat)&points.variant.eq(name)].iloc[0]
            point=calculate(top,truth,tendency,np.ones((1,395)))
            for metric in METRICS:
                np.testing.assert_allclose(point[metric][0],row[metric],atol=1e-12,rtol=0);metric_checked+=1
            path=selected[(selected['repeat']==repeat)&selected.variant.eq(name)].iloc[0].readout_path
            model=np.load(path,allow_pickle=False)
            np.testing.assert_allclose(relevance@model['weights'].T,raw,atol=1e-12,rtol=0)
            estimate=label@model['weights']+model['intercept']
            mse=((estimate-response)**2).mean(0);variance=((response-response.mean(0))**2).mean(0)
            np.testing.assert_allclose(mse.mean(),row.MSE,atol=1e-12,rtol=0)
            np.testing.assert_allclose((1-mse[variance>1e-12]/variance[variance>1e-12]).mean(),row.R2,atol=1e-12,rtol=0)
            assert row.nnz_per_neuron==np.count_nonzero(model['weights'],axis=0).mean()
            feature=top==truth;tend=tendency[top]==tendency[truth]
            assert not (feature&~tend).any()
            for j,category in enumerate(groups):
                concordance.append(dict(variant=name,repeat=int(repeat),category=category,
                    tendency_diagnostic_prediction_agreement=float(((tendency[top[:,j]]==1)==diagnostic_prediction).mean()),
                    tendency_positive_predictions=int((tendency[top[:,j]]==1).sum()),
                    diagnostic_positive_predictions=int(diagnostic_prediction.sum())))
            states[name,int(repeat)]=np.where(feature,0,np.where(tend,1,2))
            if repeat>=0:repeated.append(calculate(top,truth,tendency,weights))
        bootstrap_bank[name]={metric:np.mean([r[metric] for r in repeated],axis=0) for metric in METRICS}
    ci_checked=0
    for _,row in pairs.iterrows():
        draws=bootstrap_bank[row.variant][row.metric]-bootstrap_bank[row.baseline][row.metric]
        q=np.quantile(draws,[.025,.975,.00625,.99375])
        np.testing.assert_allclose(q,[row.CI95_low,row.CI95_high,row.simultaneous4_low,row.simultaneous4_high],atol=1e-12,rtol=0)
        ci_checked+=1
    # Complete transition decomposition, not a subset of favorable categories/runs.
    transition=[];decomposition=[]
    for name in ['CR_response_only','CR_aux_tendency_first','CR_aux_balanced']:
        old=np.stack([states['LE_fixed',i] for i in range(10)])
        new=np.stack([states[name,i] for i in range(10)])
        for j in range(len(groups)+1):
            category=list(groups)[j] if j<len(groups) else 'ALL'
            before=old[:,:,j] if j<len(groups) else old
            after=new[:,:,j] if j<len(groups) else new
            for a in range(3):
                for b in range(3):
                    transition.append(dict(variant=name,baseline='LE_fixed',category=category,old_state=a,new_state=b,
                        count=int(((before==a)&(after==b)).sum()),total_repeated_rows=before.size))
            record=dict(variant=name,baseline='LE_fixed',category=category,
                feature_difference=float((after==0).mean()-(before==0).mean()),
                tendency_difference=float((after!=2).mean()-(before!=2).mean()),
                same_tendency_error_before=float((before==1).mean()),same_tendency_error_after=float((after==1).mean()),
                corrected_feature=int(((before!=0)&(after==0)).sum()),
                corrected_within_tendency=int(((before==1)&(after==0)).sum()),
                lost_feature=int(((before==0)&(after!=0)).sum()),
                corrected_tendency=int(((before==2)&(after!=2)).sum()),lost_tendency=int(((before!=2)&(after==2)).sum()))
            np.testing.assert_allclose(record['feature_difference']+record['same_tendency_error_after']-
                                       record['same_tendency_error_before'],record['tendency_difference'],atol=1e-12)
            decomposition.append(record)
    pd.DataFrame(transition).to_csv(out/'all_category_transitions_vs_LE.csv',index=False)
    decomposition=pd.DataFrame(decomposition);decomposition.to_csv(out/'feature_tendency_decomposition.csv',index=False)
    prevalence=[]
    for j,category in enumerate(groups):
        positive=int((tendency[truth[:,j]]==1).sum());negative=395-positive
        prevalence.append(dict(category=category,positive_cases=positive,negative_cases=negative,
            always_negative_tendency=negative/395,majority_tendency=max(positive,negative)/395))
    pd.DataFrame(prevalence).to_csv(out/'test_prevalence_and_constant_baselines.csv',index=False)
    concordance=pd.DataFrame(concordance)
    concordance.to_csv(out/'tendency_vs_diagnostic_prediction.csv',index=False)
    diagnostic_baseline=[]
    for j,category in enumerate(groups):
        y=tendency[truth[:,j]]==1;pred=diagnostic_prediction==1
        tp,tn=int((y&pred).sum()),int((~y&~pred).sum())
        fp,fn=int((~y&pred).sum()),int((y&~pred).sum())
        md=np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        diagnostic_baseline.append(dict(category=category,tendency=float((y==pred).mean()),
            sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
            MCC=(tp*tn-fp*fn)/md if md else 0.,F1=2*tp/(2*tp+fp+fn),TP=tp,TN=tn,FP=fp,FN=fn))
    diagnostic_baseline=pd.DataFrame(diagnostic_baseline)
    diagnostic_baseline.to_csv(out/'diagnostic_class_repeated_as_tendency_baseline.csv',index=False)
    check(HERE/'input_lock.json');check(HERE/'all_tuning_lock.json')
    report=dict(status='PASS',independently_checked_point_metrics=metric_checked,
        independently_checked_all_paired_metric_CIs=ci_checked,all_11_tuning_selections_and_training_draws_checked=True,
        all_predictions_rebuilt_from_saved_weights=True,response_reconstruction_independently_checked=True,
        all_feature_tendency_transition_identities_checked=True,all_sources_unchanged=True,
        frozen_diagnostic_test_accuracy=diagnostic_accuracy,
        frozen_diagnostic_test_predicted_positive_cases=int(diagnostic_prediction.sum()),
        no_test_selected_cases_categories_seeds_parameters_or_methods=True)
    (HERE/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    with pd.ExcelWriter(out/'Derm7pt_官方标签统一重拟合.xlsx',engine='openpyxl',mode='a',if_sheet_exists='replace') as writer:
        pd.DataFrame(transition).to_excel(writer,sheet_name='全部类别判断转移',index=False)
        decomposition.to_excel(writer,sheet_name='Feature与Tendency差值拆解',index=False)
        pd.DataFrame(prevalence).to_excel(writer,sheet_name='类别比例与常量基线',index=False)
        concordance.to_excel(writer,sheet_name='倾向与诊断预测重合度',index=False)
        diagnostic_baseline.to_excel(writer,sheet_name='重复诊断类别的倾向基线',index=False)
        pd.DataFrame([dict(item=k,value=str(v)) for k,v in report.items()]).to_excel(writer,sheet_name='独立核验',index=False)
    files=[Path(__file__),HERE/'run.py',HERE/'resume_refined.py',HERE/'numerical_refinement_lock.json',
           HERE/'plan.json',HERE/'input_lock.json',HERE/'all_tuning_lock.json',HERE/'verification.json',
           *out.glob('*.csv'),*out.glob('*.gz'),*out.glob('*.npz'),*out.glob('*.xlsx')]
    (HERE/'delivery_sha256.json').write_text(json.dumps({str(f):sha(f) for f in files},ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False),flush=True)
    print('COMPLETE TRANSITION DECOMPOSITION',decomposition[decomposition.category.eq('ALL')].to_string(index=False),sep='\n')


if __name__=='__main__':main()
