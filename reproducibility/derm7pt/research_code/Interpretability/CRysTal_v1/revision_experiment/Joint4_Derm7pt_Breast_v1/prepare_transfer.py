"""Transfer the Derm7pt full-pool recipe, fitting only breast training statistics."""
import argparse
import json
import numpy as np
import pandas as pd
import joint_data as d
import joint_mapping as j
import phase2_neuron as neuron


def number(row,name,default=0.):
    value=row.get(name,default)
    return default if pd.isna(value) else float(value)


def boolean(row,name):
    value=row.get(name,False)
    if pd.isna(value):return False
    return value.lower()=='true' if isinstance(value,str) else bool(value)


def recipe(row):
    return {'method':row['method'],'lambda':float(row['lambda']),'mode':row['mode'],
        'q':int(number(row,'q')),'alpha':number(row,'alpha'),'eta':number(row,'eta'),'gamma':number(row,'gamma'),
        'restrict_coverage':boolean(row,'restrict_coverage'),'shrink':number(row,'shrink'),
        'class_rho':None if pd.isna(row.get('class_rho',np.nan)) else float(row['class_rho']),
        'source_recipe_id':row['candidate_id'],'source_phase':row['source_phase']}


def fit_recipe(base,response_sd,train_r,labels,weight,p,configuration):
    config=configuration
    model={'coarse_weights':base,'mode':np.asarray(config['mode'])}
    qa=[];coefficients=0
    if config['mode']=='neuron_mass':
        model.update(fine_weights=neuron.transform(base,response_sd,config['q'],config['gamma']),
            fine_bias=np.zeros(len(base)),coverage=np.any(base!=0,axis=1),restrict_coverage=np.asarray(config['restrict_coverage']))
    else:
        raw=train_r@base.T
        if config['alpha']:
            unit=train_r@(base/response_sd).T
            stats=j.training_fine_stats(raw,unit,labels,weight,p['fit_groups'])
            fine,bias=j.fine_mapping(base,response_sd,stats,config['q'],config['alpha'],config['eta'])
        else:fine,bias=base.copy(),np.zeros(len(base))
        model.update(fine_weights=fine,fine_bias=bias)
        if config['mode']=='partial':
            fitted,qa=j.fit_class_recipe(raw,labels,weight,p,config['class_rho'])
            model.update({'class_'+key:fitted[key] for key in ['a','b','mean','sd']})
            model['shrink']=np.asarray(config['shrink']);coefficients=fitted['coefficient_count']
    return model,qa,coefficients


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resource',required=True);args=parser.parse_args()
    dataset,architecture=args.resource.split(':');assert dataset=='breast'
    source=d.HERE/'phase2/Derm7pt/resnet50'
    d.check_hashes(source/'tuning_lock.json')
    selected=pd.read_csv(source/'selections.csv')
    selected=selected[selected['repeat'].eq(-1)&selected.selection_setting.eq('joint_final')]
    configurations={row['method']:recipe(row) for _,row in selected.iterrows()}
    assert set(configurations)==set(d.METHODS)
    bank=d.HERE/'bank'/dataset/architecture;d.check_hashes(bank/'source_hashes.json')
    out=d.HERE/'transfer'/dataset/architecture;out.mkdir(parents=True,exist_ok=True)
    if (out/'tuning_lock.json').exists():d.check_hashes(out/'tuning_lock.json');print('Verified completed transfer');return
    (out/'frozen_Derm7pt_recipes.json').write_text(json.dumps(configurations,indent=2))
    p,m,z,a,r,tr=d.load_resource(dataset,architecture);va=m.split.eq('tune').to_numpy()
    rows,qualities=[],[]
    for repeat in [-1,*range(10)]:
        folder='full_pool' if repeat==-1 else f'repeat_{repeat}'
        dest=out/folder;dest.mkdir(exist_ok=True)
        candidates=pd.read_csv(bank/folder/'complete_rows.csv')
        weight,_,_=d.get_draw(dataset,m,tr,repeat);_,sd=d.stable_core.moments(a[tr],weight)
        for method,config in configurations.items():
            base_row=candidates[candidates.method.eq(method)&candidates['lambda'].eq(config['lambda'])].iloc[0]
            base=np.load(base_row.weights_path,allow_pickle=False)['weights']
            mapping,qa,count=fit_recipe(base,sd,r[tr],z[tr],weight,p,config)
            target=dest/(method+'_strict_transfer.npz');np.savez_compressed(target,**mapping)
            metrics=d.raw_statistics(neuron.apply(r[va],mapping,p),z[va],p)
            rows.append({'dataset':dataset,'architecture':architecture,'repeat':repeat,'method':method,
                'selection_setting':'strict_transfer','weights_path':base_row.weights_path,'readout_path':str(target),
                'class_coefficients':count,**config,**{'tune_'+key:float(value) for key,value in metrics.items()}})
            qualities.extend({'repeat':repeat,'method':method,**entry} for entry in qa)
    pd.DataFrame(rows).to_csv(out/'selections.csv',index=False)
    pd.DataFrame(qualities).to_csv(out/'class_solver_diagnostics.csv',index=False)
    files=[d.HERE/'prepare_transfer.py',source/'tuning_lock.json',bank/'source_hashes.json',out/'frozen_Derm7pt_recipes.json',
           out/'selections.csv',out/'class_solver_diagnostics.csv',*out.rglob('*.npz')]
    (out/'tuning_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
    (out/'status.json').write_text(json.dumps({'state':'strict_recipe_transfer_fit_on_training_only',
        'rows':len(rows),'breast_hyperparameter_selection':False,'new_test_scored':False},indent=2))
    print('COMPLETE strict transfer',args.resource,len(rows),flush=True)


if __name__=='__main__':main()
