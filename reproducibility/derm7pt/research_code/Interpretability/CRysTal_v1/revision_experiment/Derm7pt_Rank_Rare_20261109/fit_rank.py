"""Fit clinical ranking auxiliary fusion; choose parameters on tuning only."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from common import HERE,PLAN,d,folder,mapping,scores,rank_key
from rank_optimizer import solve


def main(view,repeats,device):
    p,m,z,_,r,_=d.load_resource('Derm7pt','resnet50');va=m.split.eq('tune').to_numpy()
    if device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(.1,0)
    for repeat in repeats:
        dest=folder(view,repeat)
        while not (dest/'preparation_lock.json').exists():
            print('Waiting for prepared training inputs',view,repeat,flush=True);time.sleep(5)
        d.check_hashes(dest/'preparation_lock.json')
        if (dest/'tuning_lock.json').exists():d.check_hashes(dest/'tuning_lock.json');print('Verified completed rank fit',view,repeat,flush=True);continue
        data=np.load(dest/'training_design.npz',allow_pickle=False)
        arrays={key:data[key] for key in data.files}
        positive=[value for value in PLAN['mu_grid'] if value>0]
        target_names=list(PLAN['ranking_targets']);mus=positive*len(target_names)
        targets=np.repeat(np.arange(len(target_names)),len(positive)).tolist()
        start=time.monotonic()
        alpha,qa=solve(arrays,mus,targets,.01,device)
        qa['wall_seconds']=time.monotonic()-start
        (dest/'optimizer_diagnostics.json').write_text(json.dumps(qa,indent=2))
        if qa['max_projected_KKT']>3e-5:
            np.savez_compressed(dest/'optimizer_unfinished.npz',alpha=alpha)
            raise RuntimeError('Ranking optimizer needs further convergence; no candidate discarded: '+str(qa))
        np.savez_compressed(dest/'all_auxiliary_alpha.npz',alpha=alpha,mu=np.asarray(mus),target_index=np.asarray(targets))
        definitions=[('response_only',0.,arrays['alpha_reference'],str(dest/'response_only_C.npz'))]
        for index,(mu,target,aa) in enumerate(zip(mus,targets,alpha)):
            model=mapping(arrays['category_weights'],arrays['category_intercepts'],aa,arrays)
            model['keep_concepts']=arrays['keep_concepts']
            path=dest/(target_names[target]+'_mu'+str(mu)+'.npz');np.savez_compressed(path,**model)
            definitions.append((target_names[target],mu,aa,str(path)))
        fullbase=np.load(folder(0,repeat)/'response_only_C.npz',allow_pickle=False)
        fullle=np.load(folder(0,repeat)/'fixed_LE_same_vocabulary.npz',allow_pickle=False)
        base_metrics=d.raw_statistics(scores(r[va],fullbase,p),z[va],p)
        le_metrics=d.raw_statistics(scores(r[va],fullle,p),z[va],p)
        envelope=np.maximum([base_metrics[name] for name in d.METRICS],[le_metrics[name] for name in d.METRICS])
        rows=[]
        for family,mu,aa,path in definitions:
            model=np.load(path,allow_pickle=False);score=scores(r[va],model,p)
            metrics=d.raw_statistics(score,z[va],p)
            rows.append(dict(view=view,repeat=repeat,family=family,mu=mu,candidate_id=family+'_mu'+str(mu),
                readout_path=path,**{'tune_'+name:float(value) for name,value in metrics.items()}))
        frame=pd.DataFrame(rows);frame.to_csv(dest/'tuning_candidates.csv',index=False)
        reference=np.array([rows[0]['tune_'+name] for name in d.METRICS]);chosen=[]
        for family in [*target_names,'all_rank']:
            pool=rows if family=='all_rank' else [row for row in rows if row['family'] in [family,'response_only']]
            for rule in ['balanced','preserve_C','tendency_first']:
                work=pool
                if rule=='preserve_C':work=[row for row in work if np.all(np.array([row['tune_'+name] for name in d.METRICS])>=reference-1e-12)]
                selected=min(work,key=lambda row:rank_key(row,envelope,rule)).copy()
                selected.update(selection_family=family,selection_rule=rule)
                chosen.append(selected)
        for method,path in [('CR_response_only',dest/'response_only_C.npz'),('LE_same_vocab',dest/'fixed_LE_same_vocabulary.npz')]:
            model=np.load(path,allow_pickle=False);metrics=d.raw_statistics(scores(r[va],model,p),z[va],p)
            chosen.append(dict(view=view,repeat=repeat,family=method,mu=0.,candidate_id=method,
                selection_family=method,selection_rule='fixed_control',readout_path=str(path),
                **{'tune_'+name:float(value) for name,value in metrics.items()}))
        pd.DataFrame(chosen).to_csv(dest/'selections.csv',index=False)
        files=[HERE/'fit_rank.py',HERE/'rank_optimizer.py',HERE/'test_rank.py',dest/'preparation_lock.json',
               *dest.glob('*.npz'),*dest.glob('*.csv'),dest/'optimizer_diagnostics.json']
        (dest/'tuning_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
        print('RANK FIT COMPLETE',view,repeat,'KKT',qa['max_projected_KKT'],'seconds',qa['wall_seconds'],flush=True)
        del arrays,data,alpha
        if device.startswith('cuda'):torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--view',type=int,required=True)
    parser.add_argument('--repeat',type=int);parser.add_argument('--device',default='cpu');args=parser.parse_args()
    main(args.view,PLAN['repeats'] if args.repeat is None else [args.repeat],args.device)
