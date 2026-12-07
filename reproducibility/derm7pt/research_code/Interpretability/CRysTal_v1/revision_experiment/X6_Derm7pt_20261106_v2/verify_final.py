"""Independent archive checks; no fitting, selection changes or figure edits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,matthews_corrcoef
from prepare import HERE,sha,dump

def clinical(scores,labels,groups,tendencies,index=None):
    if index is not None:scores=scores[index];labels=labels[index]
    tend=np.asarray(tendencies);feature=[];acc=[];f1=[];mcc=[]
    for ix in groups.values():
        ref=labels[:,ix];known=np.isfinite(ref).all(1);positive=np.nan_to_num(ref)>.5
        chosen=np.asarray(ix)[np.argmax(scores[:,ix],axis=1)]
        eligible=known&positive.any(1)
        feature.append(float(np.mean(labels[np.arange(len(labels))[eligible],chosen[eligible]]>.5)))
        benign=(positive&(tend[ix]==-1)).any(1);malignant=(positive&(tend[ix]==1)).any(1)
        valid=known&(benign^malignant);true=malignant[valid].astype(int);pred=(tend[chosen[valid]]==1).astype(int)
        acc.append(np.mean(true==pred));f1.append(f1_score(true,pred,zero_division=0));mcc.append(matthews_corrcoef(true,pred))
    return np.array([np.mean(feature),np.mean(acc),np.mean(f1),np.mean(mcc)])

def reconstruct(x,y,w,b,index=None):
    if index is not None:x=x[index];y=y[index]
    known=np.isfinite(x).all(1);x=x[known];y=y[known]
    error=((x@w+b-y)**2).mean(0);variance=y.var(0);valid=variance>1e-12
    return np.array([error.mean(),np.mean(1-error[valid]/variance[valid])])

def main():
    p=json.loads((HERE/'protocol.json').read_text());out=HERE/'results'
    lock=json.loads((HERE/'fit_lock.json').read_text())
    for name,digest in lock['hashes'].items():
        if sha(name)!=digest:raise ValueError('Fit archive changed: '+name)
    m=pd.read_csv(HERE/'inputs/manifest.csv',dtype={'image_id':str,'patient_id':str});test=m.split=='test';tm=m[test].reset_index(drop=True)
    labels=pd.read_csv(p['original_annotation']);labels.columns=[s.strip().lower() for s in labels]
    labels.iloc[:,0]=labels.iloc[:,0].astype(str).map(lambda s:Path(s).stem);labels=labels.set_index(labels.columns[0]).reindex(tm.image_id)[p['vocabulary_names']].to_numpy(float)
    primary=pd.read_csv(out/'per_repeat_metrics.csv');primary=primary[primary.setting=='primary']
    selected=pd.read_csv(HERE/'selections.csv');selected=selected[selected.setting=='primary']
    names=['macro_feature','macro_tendency','macro_F1','macro_MCC','MSE','R2']
    unit=tm.patient_id.astype(str).to_numpy();unique=np.unique(unit);rng=np.random.default_rng(p['bootstrap_seed'])
    counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)[:,np.searchsorted(unique,unit)]
    draws=[0,499,999,1499,1999];max_point=max_score=max_draw=0.;checked=0
    for arch in p['architectures']:
        data=np.load(HERE/'features'/(arch+'.npz'));order=pd.Index(data['image_id'].astype(str)).get_indexer(tm.image_id)
        response=data['activations'][order].astype(float);relevance=data['relevance'][order].astype(float)
        prediction={};response_predictions={}
        for row in selected[selected.architecture==arch].itertuples():
            mapping=np.load(row.weights_path);weights=mapping['weights'];bias=mapping['intercept']
            if np.min(weights)<0 or not np.isfinite(weights).all():raise ValueError('Invalid final coefficients')
            score=relevance@weights.T;prediction[(row.method,row.repeat)]=score
            response_predictions[(row.method,row.repeat)]=(weights,bias)
            archive=pd.read_csv(out/arch/(row.method+'_repeat'+str(row.repeat)+'_trial'+str(int(row.trial))+'_scores.csv.gz'),index_col=0)
            archive=archive.loc[tm.image_id,p['vocabulary_names']].to_numpy(float)
            np.testing.assert_allclose(score,archive,rtol=1e-10,atol=1e-9);max_score=max(max_score,float(np.max(np.abs(score-archive))))
            values=np.concatenate([clinical(score,labels,p['evaluation_groups'],p['tendencies']),reconstruct(labels,response,weights,bias)])
            recorded=primary[(primary.architecture==arch)&(primary.method==row.method)&(primary.repeat==row.repeat)].iloc[0]
            np.testing.assert_allclose(values,recorded[names].to_numpy(float),rtol=1e-10,atol=1e-9)
            max_point=max(max_point,float(np.max(np.abs(values-recorded[names].to_numpy(float)))));checked+=1
        for other in ['A','B']:
            raw=np.load(out/arch/('primary_Cminus'+other+'_bootstrap.npz'))['paired_differences']
            for draw in draws:
                index=np.repeat(np.arange(len(tm)),counts[draw])
                for repeat in range(10):
                    values=[]
                    for method in ['C',other]:
                        w,b=response_predictions[(method,repeat)]
                        values.append(np.concatenate([clinical(prediction[(method,repeat)],labels,p['evaluation_groups'],p['tendencies'],index),reconstruct(labels,response,w,b,index)]))
                    difference=values[0]-values[1]
                    np.testing.assert_allclose(difference,raw[draw,repeat],rtol=1e-7,atol=1e-8)
                    max_draw=max(max_draw,float(np.max(np.abs(difference-raw[draw,repeat]))))
    diagnostics=[]
    for file in (HERE/'fitting').rglob('solver_trial_*.json'):
        values=json.loads(file.read_text());diagnostics+=values
    if not all(v['converged'] for v in diagnostics):raise ValueError('Solver convergence failure')
    summary=pd.read_csv(out/'primary_contrasts.csv');max_ci=0.
    for row in summary.itertuples():
        contrast=row.contrast;file='primary_BminusA_bootstrap.npz' if contrast=='B-A' else 'primary_Cminus'+contrast[-1]+'_bootstrap.npz'
        raw=np.load(out/row.architecture/file)['paired_differences'];j=names.index(row.metric)
        x=raw[:,:,j].mean(1);x=x[np.isfinite(x)];ci=np.quantile(x,[.025,.975])
        np.testing.assert_allclose(ci,[row.ci95_low,row.ci95_high],rtol=1e-10,atol=1e-10)
        max_ci=max(max_ci,float(np.max(np.abs(ci-[row.ci95_low,row.ci95_high]))))
    report=dict(state='PASS',primary_method_repeat_checks=checked,independent_bootstrap_draws_per_contrast=draws,
        bootstrap_paired_repeat_checks=len(p['architectures'])*2*len(draws)*10,clinical_metrics_reference='independent top1 scoring plus sklearn F1/MCC',
        point_max_abs_error=max_point,case_score_serialization_max_abs_error=max_score,bootstrap_max_abs_error=max_draw,CI_quantile_max_abs_error=max_ci,
        regression_solver_diagnostics=len(diagnostics),all_solvers_converged=True,max_relative_KKT=max(v['max_relative_kkt'] for v in diagnostics),
        observation_unit=p['observation_unit'],patient_identity_verified=False,test_case_count=len(tm),original_splits_unchanged=True)
    dump(HERE/'verification/independent_final_verification.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
