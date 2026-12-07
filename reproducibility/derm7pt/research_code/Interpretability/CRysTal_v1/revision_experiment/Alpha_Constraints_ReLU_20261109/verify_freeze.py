"""Independently verify all selected tuning results and lock before test evaluation."""
import importlib.util
import json
import numpy as np
import pandas as pd
from fit_tune import HERE,JOINT,PLAN,d,core,FAMILIES

spec=importlib.util.spec_from_file_location('alpha_independent_metrics',JOINT/'verify_and_lock_tuning.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sort(frame):
    value=frame.copy();value['readout_change']=(value.readout!='signed_LRP').astype(int)
    return value.sort_values(['tune_macro_tendency','tune_macro_feature','tune_macro_MCC','tune_macro_F1',
        'readout_change','strength','candidate_id'],ascending=[False,False,False,False,True,True,True],kind='stable')


def main():
    rows=[];candidates=[];files=[HERE/name for name in ['plan.json','alpha_core.py','fit_tune.py','test_alpha_core.py','verify_freeze.py']]
    checked=0
    for dataset,architecture in PLAN['resources']:
        p,m,z,_,r,_=d.load_resource(dataset,architecture);va=m.split.eq('tune').to_numpy()
        for repeat in PLAN['repeats']:
            folder=HERE/'fitting'/dataset/architecture/('full_pool' if repeat==-1 else f'repeat_{repeat}')
            lock=folder/'tuning_lock.json';d.check_hashes(lock);files.append(lock)
            selected=pd.read_csv(folder/'selections.csv');trials=pd.read_csv(folder/'tuning_candidates.csv')
            assert len(selected)==40 and len(trials)==120
            alpha=np.load(folder/'all_candidate_fusion_coefficients.npz',allow_pickle=False)['alpha']
            assert np.all(alpha>=0)
            np.testing.assert_array_equal(alpha[0],alpha[3])
            for family in ['ridge_one','variance_penalty']:
                subset=trials[trials.family.eq(family)&trials.readout.eq('signed_LRP')].sort_values('strength')
                distances=[]
                for _,row in subset.iterrows():
                    aa=alpha[int(row.alpha_index)]
                    reference=1 if family=='ridge_one' else aa.mean(0,keepdims=True)
                    distances.append(np.sum((aa-reference)**2,axis=0))
                distances=np.asarray(distances)
                assert np.all(np.diff(distances,axis=0)<=1e-5+1e-6*distances[:-1]),(dataset,architecture,repeat,family)
            ref=trials[trials.family.eq('original_NNLS')&trials.readout.eq('signed_LRP')].iloc[0]
            own=np.asarray([ref['tune_'+name] for name in d.METRICS])
            for _,row in selected.iterrows():
                model=np.load(row.readout_path,allow_pickle=False)
                scores=core.readout_scores(r[va],model['weights'])[row.readout]
                top=np.column_stack([np.asarray(ix)[scores[:,ix].argmax(1)] for ix in p['evaluation_groups'].values()])
                metrics,_=audit.independent_metrics(top,z[va],p)
                for name in d.METRICS:np.testing.assert_allclose(metrics[name],row['tune_'+name],atol=1e-12,rtol=0)
                if row.selection_rule!='fixed_control':
                    pool=trials if row.selection_family=='all_families' else trials[trials.family.eq(row.selection_family)]
                    if row.selection_family=='all_families':pool=pool[~pool.family.isin(['original_extra_L1_fusion','alpha_ReLU_identity'])]
                    if row.selection_rule=='guarded':
                        vector=pool[['tune_'+name for name in d.METRICS]].to_numpy()
                        pool=pool[(vector>=own[None,:]-1e-12).all(1)]
                    choice=sort(pool).iloc[0] if len(pool) else ref
                    assert choice.candidate_id==row.candidate_id
                    if row.selection_rule=='guarded':
                        assert all(row['tune_'+name]>=ref['tune_'+name]-1e-12 for name in d.METRICS)
                checked+=1
            rows.extend(selected.to_dict('records'));candidates.extend(trials.to_dict('records'))
        print('Independent tuning verification PASS',dataset,architecture,flush=True)
    assert len(rows)==2200 and len(candidates)==6600
    pd.DataFrame(rows).to_csv(HERE/'all_selections.csv',index=False)
    pd.DataFrame(candidates).to_csv(HERE/'all_tuning_candidates.csv',index=False)
    report=dict(status='PASS',selected_tuning_records_checked=checked,candidate_rows=len(candidates),
        coefficient_nonnegativity_checked=True,regularization_penalty_monotonicity_checked=True,
        selection_independently_rebuilt=True,new_test_scored=False,source_category_fits_verified_in_workers=True)
    (HERE/'tuning_verification.json').write_text(json.dumps(report,indent=2))
    files.extend([HERE/'all_selections.csv',HERE/'all_tuning_candidates.csv',HERE/'tuning_verification.json'])
    (HERE/'tuning_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
    print('ALL TUNING LOCKED',checked,flush=True)


if __name__=='__main__':main()
