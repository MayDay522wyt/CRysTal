"""Predeclared secondary training-weight-only exact support sensitivity. All caps retained."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from core import case_statistics,performance,reconstruction,paired_bootstrap
from run import require_inputs,cache,fitting_mask,read_mapping
from prepare import HERE,dump,sha

METRICS=['macro_feature','macro_tendency','macro_F1','macro_MCC','MSE','R2']

def trim(weights,counts):
    order=np.argsort(-weights,axis=0,kind='stable');mask=np.zeros_like(weights,dtype=bool)
    np.put_along_axis(mask,order,np.arange(len(weights))[:,None]<counts[None,:],axis=0)
    result=weights*mask
    np.testing.assert_array_equal(np.count_nonzero(result,axis=0),counts)
    return result

def boot_clinical(stats,weights):
    hit=stats['feature'];known=np.isfinite(hit);den=weights@known.astype(float)
    with np.errstate(divide='ignore',invalid='ignore'):
        feature=((weights@np.nan_to_num(hit))/den).mean(1)
        y=np.nan_to_num(stats['truth']);v=np.isfinite(stats['truth']);p=stats['pred']
        tp=weights@(v*y*p);tn=weights@(v*(1-y)*(1-p));fp=weights@(v*(1-y)*p);fn=weights@(v*y*(1-p))
        n=tp+tn+fp+fn;accuracy=((tp+tn)/n).mean(1)
        f1den=2*tp+fp+fn;f1=np.divide(2*tp,f1den,out=np.zeros_like(tp),where=f1den>0);f1[n==0]=np.nan
        md=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn));mcc=np.divide(tp*tn-fp*fn,md,out=np.zeros_like(tp),where=md>0);mcc[n==0]=np.nan
    return np.column_stack([feature,accuracy,f1.mean(1),mcc.mean(1)])

def bootstrap_mean_delta(left,right,weights):
    clinical=np.mean([boot_clinical(a,weights)-boot_clinical(b,weights) for a,b in zip(left,right)],axis=0)
    mask=left[0]['reconstruction_mask'];response=left[0]['response']
    ww=weights*mask[None,:];den=ww.sum(1);wn=np.divide(ww,den[:,None],out=np.zeros_like(ww,dtype=float),where=den[:,None]>0)
    # Center around a fixed original-cohort mean before weighted moments to
    # avoid cancellation for nearly constant neuronal responses.
    centered=response-response[mask].mean(0)
    variance=wn@(centered**2)-(wn@centered)**2;valid=variance>1e-12
    # Reconstruction differences are linear in squared errors; average the
    # ten fit-specific error differences BEFORE the expensive matrix product.
    error=np.mean([a['squared_error']-b['squared_error'] for a,b in zip(left,right)],axis=0)
    weighted=wn@error;mse=weighted.mean(1)
    ratio=np.divide(-weighted,variance,out=np.zeros_like(weighted),where=valid)
    r2=np.divide(ratio.sum(1),valid.sum(1),out=np.full(len(weights),np.nan),where=valid.sum(1)>0)
    mse[den==0]=np.nan;r2[den==0]=np.nan
    return np.column_stack([clinical,mse,r2])

def self_test():
    rng=np.random.default_rng(149);n=30;k=4
    labels=np.tile([[1.,0.],[0.,1.]],(n//2,1));response=rng.normal(size=(n,k))
    patients=np.array(['UNIT_'+str(i) for i in range(n)]);unique=np.unique(patients)
    counts=np.random.default_rng(20261106).multinomial(n,np.full(n,1/n),size=2000)[:,np.searchsorted(unique,patients)]
    left=[];right=[]
    for repeat in range(2):
        ss=[]
        for method in range(2):
            score=rng.normal(size=(n,2));stats=case_statistics(score,labels,{'g':[0,1]},[-1,1])
            stats.update(response=response,reconstruction_mask=np.ones(n,bool),squared_error=rng.uniform(0,1,(n,k)))
            ss.append(stats)
        left.append(ss[0]);right.append(ss[1])
    _,reference=paired_bootstrap(left,right,patients,draws=2000,seed=20261106)
    fast=bootstrap_mean_delta(left,right,counts)
    np.testing.assert_allclose(fast,reference.mean(1),atol=1e-11,rtol=1e-11)
    arrays=[rng.uniform(0,1,(8,9)) for _ in range(3)];arrays[1][0:4,0:3]=0
    common=np.minimum.reduce([np.count_nonzero(w,axis=0) for w in arrays])
    for cap in [1,2,4,8]:
        q=np.minimum(cap,common)
        for w in arrays:np.testing.assert_array_equal(np.count_nonzero(trim(w,q),axis=0),q)
    report=dict(state='PASS',bootstrap_draws=2000,max_abs_vectorization_error=float(np.max(np.abs(fast-reference.mean(1)))),exact_support_checks_passed=True,scope='synthetic unit fixture only')
    dump(HERE/'verification/exact_sparsity_numerical_test.json',report);print(report)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:return self_test()
    p,m,z=require_inputs();plan=json.loads((HERE/'exact_sparsity_sensitivity_plan.json').read_text())
    dest=HERE/'sensitivity_exact_support';dest.mkdir(exist_ok=False)
    selections=pd.read_csv(HERE/'selections.csv');selections=selections[selections.setting=='primary']
    test=m.split.to_numpy()=='test';train=fitting_mask(m);tm=m[test].reset_index(drop=True)
    units=tm.patient_id.astype(str).to_numpy();unique=np.unique(units)
    weights=np.random.default_rng(p['bootstrap_seed']).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=p['bootstrap_draws'])[:,np.searchsorted(unique,units)]
    rows=[];contrasts=[];repeat_differences=[];support_checks=[]
    for arch in p['architectures']:
        a,r=cache(arch,p,m);archdir=dest/arch;archdir.mkdir();original={};moments={}
        for repeat in range(10):
            frame=selections[(selections.architecture==arch)&(selections.repeat==repeat)].set_index('method')
            original[repeat]={method:read_mapping(frame.loc[method,'weights_path']) for method in ['A','B','C']}
            draw=pd.read_csv(HERE/'fitting'/('draw_'+str(repeat)+'.csv')).set_index('patient_id')
            w=draw.multiplicity.reindex(m.loc[train,'patient_id']).to_numpy(float)
            moments[repeat]=(np.average(z[train],axis=0,weights=w),np.average(a[train],axis=0,weights=w))
        for cap in plan['caps']:
            stats={method:[] for method in ['A','B','C']};point={method:[] for method in ['A','B','C']}
            for repeat in range(10):
                maps=original[repeat];counts=np.minimum(cap,np.minimum.reduce([v['nnz_per_neuron'] for v in maps.values()]))
                xm,ym=moments[repeat]
                for method in ['A','B','C']:
                    ww=trim(maps[method]['weights'],counts);bb=ym-xm@ww
                    mapping=dict(weights=ww,intercept=bb);scores=r[test]@ww.T
                    ss=case_statistics(scores,z[test],p['evaluation_groups'],p['tendencies']);pr=performance(ss);recon=reconstruction(z[test],a[test],mapping)
                    known=np.isfinite(z[test]).all(1);error=np.zeros_like(a[test]);error[known]=(z[test][known]@ww+bb-a[test][known])**2
                    ss.update(response=a[test],squared_error=error,reconstruction_mask=known);stats[method].append(ss)
                    metrics=[pr[k] for k in METRICS[:4]]+[recon['MSE'],recon['R2']];point[method].append(metrics)
                    rows.append(dict(architecture=arch,cap=cap,repeat=repeat,method=method,nnz_mean=float(counts.mean()),nnz_total=int(counts.sum()),**dict(zip(METRICS,metrics))))
                    stem=method+'_repeat'+str(repeat)+'_cap'+str(cap)
                    np.savez_compressed(archdir/(stem+'_mapping.npz'),weights=ww,intercept=bb,nnz_per_neuron=counts)
                    pd.DataFrame(scores,index=tm.image_id,columns=p['vocabulary_names']).to_csv(archdir/(stem+'_scores.csv.gz'),index_label='image_id')
                support_checks.append(dict(architecture=arch,cap=cap,repeat=repeat,identical_counts_for_every_neuron=True,nnz_mean=float(counts.mean())))
            for left,right in [('C','A'),('C','B'),('B','A')]:
                delta=np.asarray(point[left])-np.asarray(point[right]);bootstrap=bootstrap_mean_delta(stats[left],stats[right],weights)
                np.savez_compressed(archdir/('cap'+str(cap)+'_'+left+'minus'+right+'_bootstrap_mean.npz'),paired_mean_differences=bootstrap)
                for j,metric in enumerate(METRICS):
                    valid=np.isfinite(bootstrap[:,j]);ci=np.quantile(bootstrap[valid,j],[.025,.975]) if valid.mean()>=.95 else [np.nan,np.nan]
                    contrasts.append(dict(architecture=arch,cap=cap,contrast=left+'-'+right,metric=metric,paired_mean=delta[:,j].mean(),paired_SD=delta[:,j].std(ddof=1),ci95_low=ci[0],ci95_high=ci[1],valid_draws=int(valid.sum()),draws=2000,role='predeclared_secondary_exact_support_sensitivity'))
                    for repeat in range(10):repeat_differences.append(dict(architecture=arch,cap=cap,repeat=repeat,contrast=left+'-'+right,metric=metric,difference=delta[repeat,j]))
            print('exact_support',arch,'cap',cap,flush=True)
    runs=pd.DataFrame(rows);effects=pd.DataFrame(contrasts)
    runs.to_csv(dest/'per_repeat_metrics.csv',index=False);effects.to_csv(dest/'paired_contrasts.csv',index=False)
    pd.DataFrame(repeat_differences).to_csv(dest/'paired_differences_by_repeat.csv',index=False)
    pd.DataFrame(support_checks).to_csv(dest/'exact_support_checks.csv',index=False)
    runs.groupby(['architecture','cap','method'])[METRICS+['nnz_mean','nnz_total']].agg(['mean','std','count']).to_csv(dest/'method_mean_SD.csv')
    with pd.ExcelWriter(dest/'精确复杂度补充分析.xlsx',engine='openpyxl') as writer:
        runs.to_excel(writer,sheet_name='Per_repeat',index=False);effects.to_excel(writer,sheet_name='Paired_contrasts',index=False)
        pd.DataFrame(support_checks).to_excel(writer,sheet_name='Exact_support',index=False)
    dump(dest/'verification.json',dict(state='complete',all_requested_architectures=True,architecture_count=len(p['architectures']),all_caps=plan['caps'],paired_repeats=10,bootstrap_draws=2000,per_neuron_support_exactly_equal=True,source_plan_sha256=sha(HERE/'exact_sparsity_sensitivity_plan.json'),primary_analysis_unchanged=True,role='predeclared_secondary_sensitivity_historical_test_results_known'))

if __name__=='__main__':main()
