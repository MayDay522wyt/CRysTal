"""Reuse original maps; fill missing signed-LE and NNLS-fusion breast maps."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joint_data as d


def combine(category_weights,category_bias,fusion,bias,response_sd):
    weights = np.sum(category_weights * fusion[:,None,:],axis=0)
    weights[weights / response_sd <= 1e-8] = 0
    intercept = bias + np.sum(category_bias*fusion,axis=0)
    return {'weights':weights,'intercept':intercept,'fusion':fusion,
            'category_weights':category_weights,'category_intercepts':category_bias,'fusion_intercept':bias}


def category_oof(plan,alpha,solver):
    solve = d.breast_core['solve_regression']
    n,neurons = plan['y'].shape;concepts = plan['x'].shape[1]
    oof = np.zeros((n,len(plan['groups']),neurons));ww=[];bb=[];qa=[]
    for g,(name,ix) in enumerate(plan['groups'].items()):
        group = plan['category_plans'][name]
        w,b,quality = solve(group['full'],alpha,**solver)
        full = np.zeros((concepts,neurons));full[ix] = w;ww.append(full);bb.append(b)
        qa.append({'stage':'full_'+name,**quality})
        for f,(hold,fold) in enumerate(group['folds']):
            w,b,quality = solve(fold,alpha,**solver)
            oof[hold,g] = plan['x'][hold][:,ix]@w+b
            qa.append({'stage':name+'_fold'+str(f),**quality})
    return np.stack(ww),np.stack(bb),oof,qa


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resource');parser.add_argument('--assemble-only',action='store_true');args=parser.parse_args()
    if (d.HERE/'bank_lock.json').exists():
        d.check_hashes(d.HERE/'bank_lock.json');print('Existing complete bank verified; no restart');return
    output=d.HERE/'bank';output.mkdir(exist_ok=True)
    all_rows,resource_rows,source_hashes=[],[],{}
    started=time.time()
    breast_source_lock=json.loads((d.BREAST/'fit_lock.json').read_text())['hashes']
    resources=[(dataset,arch) for dataset,arch in d.RESOURCES if args.resource in [None,dataset+':'+arch]]
    assert resources,'Unknown resource'
    for dataset,architecture in resources:
        p,m,z,a,r,tr=d.load_resource(dataset,architecture);va=m.split.eq('tune').to_numpy()
        archival=d.archive_rows(dataset,architecture)
        resource=output/dataset/architecture;resource.mkdir(parents=True,exist_ok=True)
        resource_rows.append({'dataset':dataset,'architecture':architecture,'neurons':a.shape[1],
            'concepts':z.shape[1],'train_images':int(m.split.eq('train').sum()),'fit_images':int(tr.sum()),
            'tune_images':int(va.sum()),'test_images':int(m.split.eq('test').sum()),
            'evaluation_categories':len(p['evaluation_groups']),'fit_categories':len(p['fit_groups'])})
        model=p['model'] if dataset=='Derm7pt' else p['models'][architecture]
        source_hashes[model['weight']]=model['sha256']
        for repeat in [-1,*range(10)]:
            dest=resource/('full_pool' if repeat==-1 else f'repeat_{repeat}');dest.mkdir(exist_ok=True)
            finished=dest/'complete_rows.csv'
            if finished.exists():
                cached=pd.read_csv(finished)
                cache_lock=json.loads((dest/'complete_hashes.json').read_text())
                for path,digest in cache_lock.items():assert d.sha(path)==digest
                all_rows.extend(cached.to_dict('records'));print('Verified completed bank segment',dataset,architecture,repeat,flush=True);continue
            if args.assemble_only:raise RuntimeError('Missing completed bank segment: '+str(dest))
            weight,fold,draw=d.get_draw(dataset,m,tr,repeat)
            if draw:source_hashes[str(draw)]=d.sha(draw)
            pd.DataFrame({'patient_id':m.loc[tr,'patient_id'],'multiplicity':weight,'fold':fold}).to_csv(dest/'draw.csv',index=False)
            _,sd=d.stable_core.moments(a[tr],weight)
            np.savez_compressed(dest/'response_statistics.npz',response_sd=sd)
            plan=d.breast_run.prepare_three(z[tr],a[tr],weight,fold,p['fit_groups']) if dataset=='breast' else None
            rows=[]
            for trial,alpha in enumerate(sorted(p['lambda_grid'],reverse=True)):
                old=archival[archival['repeat'].eq(repeat)&archival['lambda'].eq(alpha)]
                maps={};diagnostics=[]
                for _,row in old.iterrows():
                    path=Path(row.weights_path)
                    digest=d.sha(path)
                    if dataset=='breast':assert digest==breast_source_lock[str(path)]
                    source_hashes[str(path)]=digest
                    maps[row['method']] = (path,np.load(path,allow_pickle=False))
                if dataset=='breast':
                    signed,qa=d.signed_mapping(plan,alpha,1e-8,**p['solver'])
                    path=dest/f'LE_L1_trial_{trial}.npz';np.savez_compressed(path,**signed)
                    maps['LE_L1']=(path,signed);diagnostics.append({'stage':'signed_LE',**qa})
                    if repeat==-1:
                        w,b,qa=d.stable_core.solve_regression(plan['joint'],alpha,**p['solver'])
                        w[w/sd<=1e-8]=0
                        path=dest/f'nonnegative_LE_trial_{trial}.npz';np.savez_compressed(path,weights=w,intercept=b)
                        maps['nonnegative_LE']=(path,{'weights':w,'intercept':b});diagnostics.append({'stage':'nonnegative_LE',**qa})
                    gw,gb,oof,qa=category_oof(plan,alpha,p['solver']);diagnostics.extend(qa)
                    # Reproducing the archived L1-fusion dictionary verifies category fits.
                    if repeat>=0:
                        original=maps['CRysTal_L1_fusion'][1]
                        predicted=np.sum(gw*original['fusion'][:,None,:],axis=0)
                        predicted[predicted/sd<=1e-8]=0
                        np.testing.assert_allclose(predicted,original['weights'],atol=1e-10,rtol=0)
                    else:
                        fusion,bias,qa=d.stable_core.fusion_regression(oof,plan['y'],plan['weights'],alpha,**p['solver'])
                        mapping=combine(gw,gb,fusion,bias,sd)
                        path=dest/f'CRysTal_L1_fusion_trial_{trial}.npz';np.savez_compressed(path,**mapping)
                        maps['CRysTal_L1_fusion']=(path,mapping);diagnostics.append({'stage':'L1_fusion_fullpool',**qa})
                    fusion,bias,qa=d.stable_core.fusion_regression(oof,plan['y'],plan['weights'],0.,**p['solver'])
                    mapping=combine(gw,gb,fusion,bias,sd)
                    path=dest/f'CRysTal_NNLS_fusion_trial_{trial}.npz';np.savez_compressed(path,**mapping)
                    maps['CRysTal_NNLS_fusion']=(path,mapping);diagnostics.append({'stage':'NNLS_fusion',**qa})
                assert set(maps)==set(d.METHODS)
                for method,(path,mapping) in maps.items():
                    perf=d.raw_statistics(r[va]@mapping['weights'].T,z[va],p)
                    recon=d.stable_core.reconstruction(z[va],a[va],mapping)
                    rows.append({'dataset':dataset,'architecture':architecture,'repeat':repeat,'method':method,'trial':trial,
                        'lambda':alpha,'weights_path':str(path),'nnz_mean':np.count_nonzero(mapping['weights'],axis=0).mean(),
                        'tune_normalized_MSE':float(np.mean(recon['MSE_by_neuron']/sd**2)),
                        **{'tune_'+key:value for key,value in perf.items()}})
                if diagnostics:(dest/f'diagnostics_trial_{trial}.json').write_text(json.dumps(diagnostics,indent=2))
                (resource/'progress.json').write_text(json.dumps({'dataset':dataset,'architecture':architecture,
                    'repeat':repeat,'trial':trial,'elapsed_seconds':time.time()-started},indent=2))
                print('bank',dataset,architecture,repeat,trial,'elapsed',round(time.time()-started,1),flush=True)
            pd.DataFrame(rows).to_csv(finished,index=False)
            segment_files=[finished,*dest.glob('*.npz'),dest/'draw.csv',*[Path(row['weights_path']) for row in rows]]
            segment={str(path):d.sha(path) for path in segment_files}
            (dest/'complete_hashes.json').write_text(json.dumps(segment,indent=2))
            all_rows.extend(rows)
        manifest_path=d.DERM/'inputs/manifest.csv' if dataset=='Derm7pt' else d.BREAST/'inputs/manifest.csv'
        source_hashes[str(manifest_path)]=d.sha(manifest_path)
    # Revalidate every referenced archived map even when resuming complete segments.
    expected={**json.loads((d.DERM/'fit_lock.json').read_text()),
              **json.loads((d.DERM_NNLS/'tuning_lock.json').read_text()),**breast_source_lock}
    for path in {row['weights_path'] for row in all_rows}:
        digest=d.sha(path)
        if path in expected:assert digest==expected[path],path
        source_hashes[path]=digest
    if args.resource:
        (resource/'resource_inventory.json').write_text(json.dumps(resource_rows[0],indent=2))
        (resource/'source_hashes.json').write_text(json.dumps(source_hashes,indent=2))
        print('WORKER COMPLETE',args.resource,len(all_rows),flush=True);return
    for dataset,architecture in d.RESOURCES:
        file=output/dataset/architecture/'source_hashes.json'
        if file.exists():
            for path,digest in json.loads(file.read_text()).items():assert d.sha(path)==digest;source_hashes[path]=digest
    bank=pd.DataFrame(all_rows);assert len(bank)==3080
    bank.to_csv(d.HERE/'bank_candidates.csv',index=False)
    pd.DataFrame(resource_rows).to_csv(d.HERE/'resource_inventory.csv',index=False)
    baselines=[]
    for _,group in bank.groupby(['dataset','architecture','repeat','method']):
        assert len(group)==14;baselines.append(d.baseline_choice(group).to_dict())
    pd.DataFrame(baselines).to_csv(d.HERE/'raw_reference_selections.csv',index=False)
    source_hashes.update({str(path):d.sha(path) for path in [d.HERE/'development_plan.json',d.HERE/'joint_data.py',
        d.HERE/'prepare_banks.py',d.HERE/'parallel_banks.py',d.HERE/'bank_candidates.csv',d.HERE/'raw_reference_selections.csv',d.HERE/'resource_inventory.csv',
        d.DERM/'shared_core.py',d.DERM/'search.py',d.BREAST/'core.py',d.BREAST/'run.py',
        *output.rglob('*.npz'),*output.rglob('complete_rows.csv'),*output.rglob('draw.csv')]})
    (d.HERE/'bank_lock.json').write_text(json.dumps(source_hashes,indent=2))
    (d.HERE/'bank_status.json').write_text(json.dumps({'state':'five_frozen_resources_four_methods_bank_complete',
        'rows':len(bank),'new_diagnostic_training':False,'test_predictions_computed':False},indent=2))
    print('COMPLETE bank rows',len(bank),flush=True)


if __name__=='__main__':main()
