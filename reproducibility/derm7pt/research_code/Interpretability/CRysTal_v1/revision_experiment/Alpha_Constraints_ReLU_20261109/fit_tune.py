"""Fit fusion constraints only to training OOF predictions, select on tuning only."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
JOINT=HERE.parent/'Joint4_Derm7pt_Breast_v1'
sys.path.insert(0,str(JOINT))
spec=importlib.util.spec_from_file_location('alpha_joint_data',JOINT/'joint_data.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
spec=importlib.util.spec_from_file_location('alpha_constraints_local_core',HERE/'alpha_core.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
PLAN=json.loads((HERE/'plan.json').read_text())
FAMILIES=list(PLAN['families'])


def category_oof(plan,solver):
    q=np.zeros((len(plan['x']),len(plan['groups']),plan['y'].shape[1]));ww=[];bb=[];qa=[]
    for j,(name,members) in enumerate(plan['groups'].items()):
        section=plan['category_plans'][name]
        w,b,check=d.stable_core.solve_regression(section['full'],.001,**solver)
        full=np.zeros((plan['x'].shape[1],plan['y'].shape[1]));full[members]=w
        ww.append(full);bb.append(b);qa.append({'category':name,'stage':'full',**check})
        for fold,(hold,part) in enumerate(section['folds']):
            w,b,check=d.stable_core.solve_regression(part,.001,**solver)
            q[hold,j]=plan['x'][hold][:,members]@w+b
            qa.append({'category':name,'stage':'fold'+str(fold),**check})
    return np.stack(ww),np.stack(bb),q,qa


def worker(dataset,architecture):
    p,m,z,a,r,tr=d.load_resource(dataset,architecture);va=m.split.eq('tune').to_numpy()
    bank=pd.read_csv(JOINT/'bank_candidates.csv')
    bank=bank[bank.dataset.eq(dataset)&bank.architecture.eq(architecture)&bank['lambda'].eq(.001)]
    expected=json.loads((JOINT/'bank_lock.json').read_text())
    out=HERE/'fitting'/dataset/architecture;out.mkdir(parents=True,exist_ok=True)
    for repeat in PLAN['repeats']:
        dest=out/('full_pool' if repeat==-1 else f'repeat_{repeat}');dest.mkdir(exist_ok=True)
        lock=dest/'tuning_lock.json'
        if lock.exists():d.check_hashes(lock);print('Verified completed',dataset,architecture,repeat,flush=True);continue
        subset=bank[bank['repeat'].eq(repeat)].set_index('method')
        for path in subset.weights_path:
            assert d.sha(path)==expected[str(path)]
        archived=np.load(subset.loc['CRysTal_NNLS_fusion','weights_path'],allow_pickle=False)
        extra=np.load(subset.loc['CRysTal_L1_fusion','weights_path'],allow_pickle=False)
        weight,fold,draw=d.get_draw(dataset,m,tr,repeat)
        prep=d.stable_core.prepare_three(z[tr],a[tr],weight,fold,p['fit_groups'])
        gw,gb,oof,qa=category_oof(prep,p['solver'])
        np.testing.assert_allclose(gw,archived['category_weights'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(gb,archived['category_intercepts'],atol=1e-10,rtol=0)
        stats=core.fusion_statistics(oof,prep['y'],prep['weights']);del oof
        np.savez_compressed(dest/'training_fusion_sufficient_statistics.npz',category_weights=gw,
            category_intercepts=gb,**stats)
        pd.DataFrame({'patient_id':m.loc[tr,'patient_id'],'multiplicity':weight,'fold':fold}).to_csv(dest/'training_draw.csv',index=False)
        models=[];diagnostics=[]
        def append(family,strength,alpha,metadata=None):
            assert np.isfinite(alpha).all() and np.all(alpha>=0)
            models.append((family,float(strength),alpha,metadata or {}))
        append('original_NNLS',0.,archived['fusion'])
        append('original_extra_L1_fusion',0.,extra['fusion'])
        append('equal_one',1.,np.ones_like(archived['fusion']))
        append('alpha_ReLU_identity',0.,np.maximum(archived['fusion'],0.))
        np.testing.assert_array_equal(models[0][2],models[-1][2])
        for strength in PLAN['shrink_grid']:
            base=archived['fusion']
            append('shrink_one',strength,(1-strength)*base+strength)
            append('shrink_mean',strength,(1-strength)*base+strength*base.mean(0,keepdims=True))
        for family in ['ridge_one','variance_penalty','ridge_ReLU_alpha','bounded_one']:
            grid=PLAN['box_grid'] if family=='bounded_one' else PLAN['tau_grid']
            for strength in grid:
                alpha,check=core.constrained(stats,family,strength)
                append(family,strength,alpha,check)
                diagnostics.append({'family':family,'strength':strength,**check})
        rows=[];saved={};alpha_bank=[]
        for number,(family,strength,alpha,check) in enumerate(models):
            mapping=core.make_mapping(gw,gb,alpha,stats)
            if family in ['original_NNLS','original_extra_L1_fusion']:
                original=archived if family=='original_NNLS' else extra
                np.testing.assert_allclose(mapping['weights'],original['weights'],atol=1e-10,rtol=0)
                np.testing.assert_allclose(mapping['intercept'],original['intercept'],atol=1e-9,rtol=0)
            scores=core.readout_scores(r[va],mapping['weights'])
            alpha_bank.append(alpha)
            for readout,score in scores.items():
                performance=d.raw_statistics(score,z[va],p)
                group_ties=np.mean([np.mean(np.max(score[:,members],axis=1)<=0) for members in p['evaluation_groups'].values()])
                candidate=f'{family}_{strength:g}_{readout}'
                row=dict(dataset=dataset,architecture=architecture,repeat=repeat,family=family,strength=strength,
                    readout=readout,candidate_id=candidate,alpha_index=number,source_weights=str(subset.loc['CRysTal_NNLS_fusion','weights_path']),
                    lambda_fixed=.001,readout_nnz_per_neuron=float(np.count_nonzero(mapping['weights'],axis=0).mean()),
                    tune_all_nonpositive_group_fraction=float(group_ties),**core.similarity(alpha),
                    **{'tune_'+name:float(value) for name,value in performance.items()})
                rows.append(row)
        np.savez_compressed(dest/'all_candidate_fusion_coefficients.npz',alpha=np.stack(alpha_bank))
        candidates=pd.DataFrame(rows);candidates.to_csv(dest/'tuning_candidates.csv',index=False)
        pd.DataFrame(qa).to_csv(dest/'category_solver_checks.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(dest/'fusion_solver_checks.csv',index=False)
        original=candidates[candidates.family.eq('original_NNLS')&candidates.readout.eq('signed_LRP')].iloc[0].to_dict()
        reference={name:original['tune_'+name] for name in d.METRICS}
        selections=[]
        for family in [*FAMILIES,'all_families','equal_one']:
            pool=rows if family=='all_families' else [row for row in rows if row['family']==family]
            if family=='all_families':pool=[row for row in pool if row['family'] not in ['original_extra_L1_fusion','alpha_ReLU_identity']]
            for setting in ['guarded','tendency_best']:
                if setting=='guarded':
                    options=[row for row in pool if core.guard_key(row,reference) is not None]
                    chosen=min(options,key=core.priority_key).copy() if options else original.copy()
                    fallback=not bool(options)
                else:chosen=min(pool,key=core.priority_key).copy();fallback=False
                chosen.update(selection_family=family,selection_rule=setting,fallback_original=fallback)
                name=f'{family}_{setting}.npz';target=dest/name
                index=int(chosen['alpha_index']);mapping=core.make_mapping(gw,gb,models[index][2],stats)
                np.savez_compressed(target,**mapping,readout=np.asarray(chosen['readout']))
                chosen['readout_path']=str(target);selections.append(chosen)
        # Fixed baselines and matched ReLU controls are never selected using C outcomes.
        for method in d.METHODS:
            value=np.load(subset.loc[method,'weights_path'],allow_pickle=False)
            for readout,score in core.readout_scores(r[va],value['weights']).items():
                performance=d.raw_statistics(score,z[va],p)
                selections.append(dict(dataset=dataset,architecture=architecture,repeat=repeat,
                    selection_family=method,selection_rule='fixed_control',candidate_id=method+'_'+readout,
                    family=method,readout=readout,readout_path=str(subset.loc[method,'weights_path']),strength=0.,
                    **{'tune_'+name:float(val) for name,val in performance.items()}))
        # Save fixed one and original NNLS, independent of the guarded selections.
        for family in ['equal_one','original_NNLS','original_extra_L1_fusion','alpha_ReLU_identity']:
            for row in [row for row in rows if row['family']==family]:
                target=dest/(row['candidate_id']+'.npz')
                mapping=core.make_mapping(gw,gb,models[int(row['alpha_index'])][2],stats)
                np.savez_compressed(target,**mapping,readout=np.asarray(row['readout']))
                selections.append({**row,'selection_family':family,'selection_rule':'fixed_control','readout_path':str(target)})
        pd.DataFrame(selections).to_csv(dest/'selections.csv',index=False)
        files=[HERE/'plan.json',HERE/'alpha_core.py',HERE/'fit_tune.py',
               *dest.glob('*.npz'),*dest.glob('*.csv'),*[Path(path) for path in subset.weights_path]]
        lock.write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
        (dest/'status.json').write_text(json.dumps({'state':'fit_tune_complete','test_scored':False,
            'candidates':len(candidates),'selections':len(selections)},indent=2))
        print('COMPLETE fit/tune',dataset,architecture,repeat,len(candidates),len(selections),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--resource',required=True);args=parser.parse_args()
    worker(*args.resource.split(':'))
