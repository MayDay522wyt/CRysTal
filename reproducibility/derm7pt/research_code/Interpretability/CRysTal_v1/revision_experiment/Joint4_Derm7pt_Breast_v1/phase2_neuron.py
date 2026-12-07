"""Very small dictionary normalization/coverage variants; validation only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joint_data as d
import joint_mapping as j


def transform(base,response_sd,q,gamma):
    value=base/response_sd if q else base.copy()
    if gamma:
        total=np.sum(np.abs(value),axis=0)
        value=value/np.where(total>0,total,1.)[None,:]**gamma
    assert np.isfinite(value).all()
    return value


def coverage_scores(scores,coverage,groups):
    result=scores.copy()
    for ix in groups.values():
        ix=np.asarray(ix);allowed=coverage[ix]
        if not allowed.any():continue
        block=scores[:,ix];floor=block.min(1)-np.maximum(np.ptp(block,axis=1),1.)
        result[:,ix]=np.where(allowed[None,:],block,floor[:,None])
    return result


def apply(relevance,mapping,p):
    if str(mapping['mode'])!='neuron_mass':return j.apply_mapping(relevance,mapping,p)
    scores=relevance@mapping['fine_weights'].T+mapping['fine_bias']
    return coverage_scores(scores,mapping['coverage'],p['evaluation_groups']) if bool(mapping['restrict_coverage']) else scores


def key(row,own,envelope):
    metrics={metric:row['tune_'+metric] for metric in d.METRICS}
    q=int(row.get('q',0));alpha=float(row.get('alpha',0));eta=float(row.get('eta',0));shrink=float(row.get('shrink',0))
    gamma=float(row.get('gamma',0));cover=bool(row.get('restrict_coverage',False))
    complexity=q+int(alpha>0)+int(eta>0)+int(gamma>0)+int(cover)
    return j.guarded_key(metrics,own,envelope,int(row.get('class_coefficients',0)),complexity,
                         alpha+eta+shrink+gamma+int(cover),row['candidate_id'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resource',required=True);args=parser.parse_args()
    dataset,architecture=args.resource.split(':')
    phase1=d.HERE/'development'/dataset/architecture
    d.check_hashes(phase1/'tuning_lock.json')
    bank=d.HERE/'bank'/dataset/architecture
    d.check_hashes(bank/'source_hashes.json')
    out=d.HERE/'phase2'/dataset/architecture;out.mkdir(parents=True,exist_ok=True)
    if (out/'tuning_lock.json').exists():d.check_hashes(out/'tuning_lock.json');print('Verified completed phase2');return
    p,m,z,a,r,tr=d.load_resource(dataset,architecture);va=m.split.eq('tune').to_numpy()
    prior=pd.read_csv(phase1/'selections.csv')
    refs=pd.read_csv(phase1/'raw_reference_selections.csv')
    extra,chosen=[],[]
    for repeat in [-1,*range(10)]:
        folder='full_pool' if repeat==-1 else f'repeat_{repeat}'
        dest=out/folder;dest.mkdir(exist_ok=True)
        rows=pd.read_csv(bank/folder/'complete_rows.csv')
        weight,_,_=d.get_draw(dataset,m,tr,repeat)
        _,sd=d.stable_core.moments(a[tr],weight)
        ref=refs[refs['repeat'].eq(repeat)].set_index('method')
        envelope=np.max([j.metric_vector(ref.loc[method],prefix='tune_') for method in d.METHODS],axis=0)
        for method in d.METHODS:
            own=j.metric_vector(ref.loc[method],prefix='tune_')
            prior_row=prior[prior['repeat'].eq(repeat)&prior.method.eq(method)&prior.selection_setting.eq('joint')].iloc[0].to_dict()
            assert key(prior_row,own,envelope) is not None
            best=(key(prior_row,own,envelope),{**prior_row,'source_phase':'phase1'})
            norm_best=None;method_rows=[]
            for _,row in rows[rows.method.eq(method)].iterrows():
                base=np.load(row.weights_path,allow_pickle=False)['weights']
                coverage=np.any(base!=0,axis=1)
                for q,gamma in [(0,0),(1,0),(0,.5),(1,.5),(0,1.)]:
                    mapping=transform(base,sd,q,gamma)
                    score=r[va]@mapping.T
                    for restrict in [False,True]:
                        if q==0 and gamma==0 and not restrict:continue
                        predicted=coverage_scores(score,coverage,p['evaluation_groups']) if restrict else score
                        metrics=d.raw_statistics(predicted,z[va],p)
                        candidate={'dataset':dataset,'architecture':architecture,'repeat':repeat,'method':method,
                            'trial':int(row.trial),'lambda':float(row['lambda']),'weights_path':row.weights_path,
                            'q':q,'gamma':gamma,'restrict_coverage':restrict,'alpha':0.,'eta':0.,'shrink':0.,
                            'mode':'neuron_mass','candidate_family':'neuron_mass','source_phase':'phase2','class_coefficients':0,
                            'candidate_id':f'trial{int(row.trial)}_neuron_q{q}_g{gamma}_coverage{int(restrict)}',
                            **{'tune_'+metric:float(value) for metric,value in metrics.items()}}
                        vector=j.metric_vector(metrics);gain=vector-own
                        candidate.update(non_degrading_all4=bool(np.all(gain>=-1e-12)),strictly_improved_count=int((gain>1e-12).sum()),
                            min_gain_vs_reference_envelope=float((vector-envelope).min()),mean_gain_vs_reference_envelope=float((vector-envelope).mean()))
                        method_rows.append(candidate)
                        ranking=key(candidate,own,envelope)
                        if ranking is not None:
                            if norm_best is None or ranking<norm_best[0]:norm_best=(ranking,candidate.copy())
                            if ranking<best[0]:best=(ranking,candidate.copy())
            assert len(method_rows)==126;extra.extend(method_rows)
            for setting,winner in [('joint_final',best),('normalization_only',norm_best)]:
                if winner is None:
                    source=ref.loc[method].to_dict()
                    row={**source,'dataset':dataset,'architecture':architecture,'method':method,'repeat':repeat,
                         'source_phase':'fallback_raw','candidate_id':'fallback_original_reference','mode':'direct',
                         'q':0,'gamma':0.,'restrict_coverage':False,'alpha':0.,'eta':0.,'shrink':0.,'class_coefficients':0}
                else:row=winner[1].copy()
                row['selection_setting']=setting
                if row['source_phase']=='phase1':pass
                else:
                    base=np.load(row['weights_path'],allow_pickle=False)['weights']
                    weights=transform(base,sd,int(row['q']),float(row['gamma']))
                    mapping={'coarse_weights':base,'fine_weights':weights,'fine_bias':np.zeros(len(base)),
                        'mode':np.asarray(row['mode']),'coverage':np.any(base!=0,axis=1),
                        'restrict_coverage':np.asarray(row['restrict_coverage'])}
                    target=dest/(method+'_'+setting+'.npz');np.savez_compressed(target,**mapping);row['readout_path']=str(target)
                check=d.raw_statistics(apply(r[va],np.load(row['readout_path'],allow_pickle=False),p),z[va],p)
                for metric in d.METRICS:np.testing.assert_allclose(check[metric],row['tune_'+metric],atol=1e-12,rtol=0)
                chosen.append(row)
        print('phase2',args.resource,repeat,flush=True)
    pd.DataFrame(extra).to_csv(out/'extra_candidates.csv.gz',index=False)
    pd.DataFrame(chosen).to_csv(out/'selections.csv',index=False)
    files=[d.HERE/'phase2_plan.json',d.HERE/'phase2_neuron.py',phase1/'tuning_lock.json',
        out/'extra_candidates.csv.gz',out/'selections.csv',*out.rglob('*.npz')]
    (out/'tuning_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
    (out/'status.json').write_text(json.dumps({'state':'phase2_training_tuning_complete','extra_candidate_rows':len(extra),
        'total_trials_per_method_per_fit':1316,'new_test_scored':False},indent=2))
    print('COMPLETE phase2',args.resource,len(extra),flush=True)


if __name__=='__main__':main()
