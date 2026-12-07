"""Report every already-fitted grid strength; never change the frozen primary selection."""
import json
import numpy as np
import pandas as pd
from fit_tune import HERE,PLAN,d,core


def main():
    d.check_hashes(HERE/'tuning_lock.json')
    protocol=dict(scope='Secondary complete-grid sensitivity requested for strength/weight-similarity tradeoffs; registered after the primary locked evaluation.',
        parameters='Only the 6600 pre-existing tuning candidates from the original plan. No new strengths, fitting, winner selection or primary replacement.',
        order='Present by family/strength/readout, not by favorable test ranking',
        source_tuning_lock_sha256=d.sha(HERE/'tuning_lock.json'))
    (HERE/'grid_sensitivity_protocol.json').write_text(json.dumps(protocol,indent=2))
    source_files=[HERE/'grid_sensitivity.py',HERE/'grid_sensitivity_protocol.json',HERE/'tuning_lock.json']
    (HERE/'grid_sensitivity_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in source_files},indent=2))
    rows=[]
    for dataset,architecture in PLAN['resources']:
        p,m,z,a,r,_=d.load_resource(dataset,architecture);test=m.split.eq('test').to_numpy()
        cohorts={'original_split':np.ones(int(test.sum()),bool)}
        if dataset=='breast':cohorts['exclude_exact_cross_split_duplicates']=~m.loc[test,'sha256'].isin(set(m.loc[~test,'sha256'])).to_numpy()
        for repeat in PLAN['repeats']:
            folder=HERE/'fitting'/dataset/architecture/('full_pool' if repeat==-1 else f'repeat_{repeat}')
            stats=np.load(folder/'training_fusion_sufficient_statistics.npz',allow_pickle=False)
            alpha=np.load(folder/'all_candidate_fusion_coefficients.npz',allow_pickle=False)['alpha']
            candidates=pd.read_csv(folder/'tuning_candidates.csv')
            for index,frame in candidates.groupby('alpha_index'):
                model=core.make_mapping(stats['category_weights'],stats['category_intercepts'],alpha[int(index)],stats)
                reconstruction=d.stable_core.reconstruction(z[test],a[test],model)
                for readout,score in core.readout_scores(r[test],model['weights']).items():
                    row=frame[frame.readout.eq(readout)].iloc[0]
                    for cohort,mask in cohorts.items():
                        metrics=d.raw_statistics(score[mask],z[test][mask],p)
                        ties=np.mean([np.mean((score[mask][:,ix]==score[mask][:,ix].max(1,keepdims=True)).sum(1)>1) for ix in p['evaluation_groups'].values()])
                        rows.append(dict(dataset=dataset,architecture=architecture,repeat=repeat,cohort=cohort,
                            family=row.family,strength=row.strength,readout=readout,candidate_id=row.candidate_id,
                            alpha_CV_mean=row.alpha_CV_mean,alpha_std_between_groups_mean=row.alpha_std_between_groups_mean,
                            top1_tie_fraction=float(ties),encoder_R2=reconstruction['R2'],encoder_MSE=reconstruction['MSE'],**metrics))
        print('Complete existing-grid sensitivity',dataset,architecture,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(HERE/'results/all_fixed_grid_test_metrics.csv',index=False)
    frame[frame['repeat'].ge(0)].groupby(['dataset','architecture','cohort','family','strength','readout'])[
        d.METRICS+['alpha_CV_mean','alpha_std_between_groups_mean','top1_tie_fraction','encoder_R2','encoder_MSE']].agg(['mean','std']).to_csv(HERE/'results/all_fixed_grid_mean_SD.csv')
    d.check_hashes(HERE/'tuning_lock.json');d.check_hashes(HERE/'grid_sensitivity_lock.json')
    (HERE/'grid_sensitivity_status.json').write_text(json.dumps(dict(state='complete',metric_rows=len(frame),primary_selection_unchanged=True,no_new_parameters=True),indent=2))
    print('ALL GRID SENSITIVITY COMPLETE',len(frame),flush=True)


if __name__=='__main__':main()
