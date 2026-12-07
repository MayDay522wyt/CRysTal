"""Training/tuning-only joint search; never calculate a new test prediction."""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joint_data as d
import joint_mapping as j

SETTINGS=['raw','affine','preserve','partial','joint']


def cost(row):
    complexity=int(row.get('q',0))+int(row.get('alpha',0)>0)+int(row.get('eta',0)>0)
    strength=float(row.get('alpha',0)+row.get('eta',0)+row.get('shrink',0))
    return int(row.get('class_coefficients',0)),complexity,strength


def store_readout(row,p,train_r,labels,weight,response_sd,path):
    base=np.load(row['weights_path'],allow_pickle=False)['weights']
    if row.get('alpha',0)>0:
        raw=train_r@base.T;unit=train_r@(base/response_sd).T
        stats=j.training_fine_stats(raw,unit,labels,weight,p['fit_groups'])
        fine,bias=j.fine_mapping(base,response_sd,stats,int(row['q']),row['alpha'],row['eta'])
    else:fine,bias=base.copy(),np.zeros(len(base))
    mapping={'coarse_weights':base,'fine_weights':fine,'fine_bias':bias,'mode':np.asarray(row['mode'])}
    if row['mode']=='partial':
        bank=np.load(row['class_bank_path'],allow_pickle=False);k=int(row['class_index'])
        mapping.update({'class_'+key:bank[key][k] for key in ['a','b','mean','sd']})
        mapping['shrink']=np.asarray(row['shrink'])
    np.savez_compressed(path,**mapping)
    return mapping


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resource',required=True);args=parser.parse_args()
    dataset,architecture=args.resource.split(':');assert (dataset,architecture) in d.RESOURCES
    bank_dir=d.HERE/'bank'/dataset/architecture
    source_file=bank_dir/'source_hashes.json'
    assert source_file.exists(),'Resource bank not complete'
    d.check_hashes(source_file)
    out=d.HERE/'development'/dataset/architecture;out.mkdir(parents=True,exist_ok=True)
    if (out/'tuning_lock.json').exists():
        d.check_hashes(out/'tuning_lock.json');print('Completed tuning resource verified');return
    p,m,z,a,r,tr=d.load_resource(dataset,architecture);va=m.split.eq('tune').to_numpy()
    frames=[pd.read_csv(bank_dir/('full_pool' if repeat==-1 else f'repeat_{repeat}')/'complete_rows.csv') for repeat in [-1,*range(10)]]
    banks=pd.concat(frames,ignore_index=True)
    references=pd.DataFrame([d.baseline_choice(frame).to_dict() for _,frame in banks.groupby(['repeat','method'])])
    references.to_csv(out/'raw_reference_selections.csv',index=False)
    all_rows,selections,solver_rows=[],[],[];started=time.time()
    for repeat in [-1,*range(10)]:
        folder='full_pool' if repeat==-1 else f'repeat_{repeat}'
        dest=out/folder;dest.mkdir(exist_ok=True)
        weight,_,_=d.get_draw(dataset,m,tr,repeat)
        _,response_sd=d.stable_core.moments(a[tr],weight)
        reference=references[references['repeat'].eq(repeat)].set_index('method')
        envelope=np.max([j.metric_vector(reference.loc[method],prefix='tune_') for method in d.METHODS],axis=0)
        for method in d.METHODS:
            own=j.metric_vector(reference.loc[method],prefix='tune_')
            candidates=[];best={};feasible_count=0

            def add(row,metrics):
                nonlocal feasible_count
                row={**row,**{'tune_'+key:float(value) for key,value in metrics.items()}}
                vector=j.metric_vector(metrics);gain=vector-own
                row.update(non_degrading_all4=bool(np.all(gain>=-1e-12)),strictly_improved_count=int((gain>1e-12).sum()),
                    min_gain_vs_reference_envelope=float((vector-envelope).min()),mean_gain_vs_reference_envelope=float((vector-envelope).mean()))
                candidates.append(row)
                coefficients,complexity,strength=cost(row)
                key=j.guarded_key(metrics,own,envelope,coefficients,complexity,strength,row['candidate_id'])
                if key is None:return row
                feasible_count+=1
                for setting in [row['candidate_family'],'joint']:
                    if setting not in best or key<best[setting][0]:best[setting]=(key,row.copy())
                return row

            base_rows=banks[banks['repeat'].eq(repeat)&banks.method.eq(method)].sort_values('trial')
            for _,base_row in base_rows.iterrows():
                trial=int(base_row.trial);base=np.load(base_row.weights_path,allow_pickle=False)['weights']
                raw_train,raw_val=r[tr]@base.T,r[va]@base.T
                unit_train,unit_val=r[tr]@(base/response_sd).T,r[va]@(base/response_sd).T
                stats=j.training_fine_stats(raw_train,unit_train,z[tr],weight,p['fit_groups'])
                raw_metrics=d.raw_statistics(raw_val,z[va],p)
                for metric in d.METRICS:np.testing.assert_allclose(raw_metrics[metric],base_row['tune_'+metric],atol=1e-12,rtol=0)
                common={'dataset':dataset,'architecture':architecture,'repeat':repeat,'method':method,'trial':trial,
                    'lambda':float(base_row['lambda']),'weights_path':base_row.weights_path,'nnz_mean':base_row.nnz_mean,
                    'source_tune_normalized_MSE':float(base_row.tune_normalized_MSE)}
                identity=add({**common,'candidate_family':'raw','mode':'direct','q':0,'alpha':0.,'eta':0.,'shrink':0.,
                    'class_coefficients':0,'candidate_id':f'trial{trial}_identity'},raw_metrics)
                fine_best=( -raw_metrics['macro_feature'],0,0.,'identity',{'q':0,'alpha':0.,'eta':0.},raw_val)
                original_positive=j.binary_reference(raw_val,p['evaluation_groups'],p['tendencies'])
                for q,alpha,eta in itertools.product([0,1],[.1,.25,.5,1.],[0.,.1,.25,.5]):
                    fine=j.fine_scores(raw_val,unit_val,stats,q,alpha,eta)
                    parameters={'q':q,'alpha':alpha,'eta':eta}
                    for mode,family in [('direct','affine'),('preserve','preserve')]:
                        score=fine if mode=='direct' else j.constrain_branch(fine,original_positive,p['evaluation_groups'],p['tendencies'])
                        metrics=d.raw_statistics(score,z[va],p)
                        name=f'trial{trial}_{mode}_q{q}_a{alpha}_p{eta}'
                        add({**common,**parameters,'mode':mode,'candidate_family':family,'shrink':0.,'class_coefficients':0,'candidate_id':name},metrics)
                        if mode=='preserve':
                            for key in ['macro_tendency','macro_MCC','macro_F1']:
                                np.testing.assert_allclose(metrics[key],raw_metrics[key],atol=1e-12,rtol=0)
                            complexity=q+int(alpha>0)+int(eta>0);strength=alpha+eta
                            key=(-metrics['macro_feature'],complexity,strength,name)
                            if key<fine_best[:4]:fine_best=(*key,parameters.copy(),fine.copy())
                class_bank={key:[] for key in ['a','b','mean','sd']}
                class_meta=[]
                for index,rho in enumerate([None,.01,.1,1.]):
                    parameters,quality=j.fit_class_recipe(raw_train,z[tr],weight,p,rho)
                    for key in class_bank:class_bank[key].append(parameters[key])
                    class_meta.append({'index':index,'rho':rho,'coefficient_count':parameters['coefficient_count']})
                    for entry in quality:solver_rows.append({'dataset':dataset,'architecture':architecture,'repeat':repeat,
                        'method':method,'trial':trial,'class_index':index,'rho':rho,**entry})
                    for shrink in [.05,.1,.2,.35,.5]:
                        positive=j.partial_branch(raw_val,p,parameters,shrink)
                        score=j.constrain_branch(fine_best[5],positive,p['evaluation_groups'],p['tendencies'])
                        metrics=d.raw_statistics(score,z[va],p)
                        name=f'trial{trial}_partial_r{rho}_s{shrink}_fine{fine_best[3]}'
                        add({**common,**fine_best[4],'mode':'partial','candidate_family':'partial','shrink':shrink,
                            'class_coefficients':parameters['coefficient_count'],'class_index':index,'class_rho':rho,
                            'class_bank_path':str(dest/f'{method}_trial{trial}_class_bank.npz'),'candidate_id':name},metrics)
                np.savez_compressed(dest/f'{method}_trial{trial}_class_bank.npz',**{key:np.stack(value) for key,value in class_bank.items()})
                (dest/f'{method}_trial{trial}_class_meta.json').write_text(json.dumps(class_meta,indent=2))
            assert len(candidates)==1190
            own_path=str(reference.loc[method,'weights_path'])
            fallback=next(row for row in candidates if row['weights_path']==own_path and row['candidate_family']=='raw')
            for setting in SETTINGS:
                chosen=best.get(setting,(None,fallback))[1].copy()
                chosen['selection_setting']=setting
                chosen['selection_status']='selected' if setting in best else 'fallback_identity_no_joint_feasible'
                chosen['feasible_candidates_in_method']=feasible_count
                path=dest/(method+'_'+setting+'_readout.npz')
                mapping=store_readout(chosen,p,r[tr],z[tr],weight,response_sd,path)
                check=d.raw_statistics(j.apply_mapping(r[va],mapping,p),z[va],p)
                for metric in d.METRICS:np.testing.assert_allclose(check[metric],chosen['tune_'+metric],atol=1e-12,rtol=0)
                chosen['readout_path']=str(path);selections.append(chosen)
            all_rows.extend(candidates)
            (out/'progress.json').write_text(json.dumps({'dataset':dataset,'architecture':architecture,'repeat':repeat,
                'method':method,'candidates':len(all_rows),'elapsed_seconds':time.time()-started},indent=2))
            print('develop',dataset,architecture,repeat,method,'elapsed',round(time.time()-started,1),flush=True)
    pd.DataFrame(all_rows).to_csv(out/'all_candidates.csv.gz',index=False)
    pd.DataFrame(selections).to_csv(out/'selections.csv',index=False)
    pd.DataFrame(solver_rows).to_csv(out/'class_solver_diagnostics.csv',index=False)
    files=[d.HERE/'development_plan.json',d.HERE/'selection_plan.json',d.HERE/'joint_mapping.py',d.HERE/'test_joint_mapping.py',
        d.HERE/'develop.py',source_file,out/'all_candidates.csv.gz',out/'selections.csv',out/'class_solver_diagnostics.csv',
        out/'raw_reference_selections.csv',*out.rglob('*.npz'),*out.rglob('*_class_meta.json')]
    (out/'tuning_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
    (out/'status.json').write_text(json.dumps({'state':'training_tuning_locked','new_test_scored':False,
        'dataset':dataset,'architecture':architecture,'candidate_rows':len(all_rows),'selected_rows':len(selections)},indent=2))
    print('COMPLETE development',args.resource,len(all_rows),flush=True)


if __name__=='__main__':main()
