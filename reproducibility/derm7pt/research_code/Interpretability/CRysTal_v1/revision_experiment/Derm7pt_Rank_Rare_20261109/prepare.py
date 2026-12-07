"""Prepare category OOF maps and clinical ranking pairs from the training pool only."""
import argparse
import json
import numpy as np
import pandas as pd
from common import HERE,JOINT,PLAN,d,alpha_core,folder


def ranking_design(x,r,weights,folds,fw,alpha,groups,tendencies,keep):
    g=len(groups);k=r.shape[1];records=[];scale=[];counts=[]
    for j,(name,members) in enumerate(groups.items()):
        members=np.asarray(members);available=members[keep[members]];phi=[];feature_weight=[];tendency_weight=[]
        feature_cases=0.;tendency_cases=0.;excluded=0
        for i in range(len(x)):
            positive=members[x[i,members]>.5]
            assert len(positive)==1,'Derm7pt training categories must be one-hot'
            true=int(positive[0])
            if not keep[true]:excluded+=1;continue
            opponents=available[available!=true]
            if not len(opponents):continue
            opposite=opponents[np.asarray(tendencies)[opponents]!=tendencies[true]]
            feature_cases+=weights[i]
            if len(opposite):tendency_cases+=weights[i]
            for other in opponents:
                value=r[i]*(fw[folds[i],j,true]-fw[folds[i],j,other])
                phi.append(value)
                feature_weight.append(weights[i]/len(opponents))
                tendency_weight.append(weights[i]/len(opposite) if other in opposite else 0.)
        matrix=np.asarray(phi).reshape(-1,k);wf=np.asarray(feature_weight);wt=np.asarray(tendency_weight)
        wf=wf/(feature_cases*g) if feature_cases else wf
        wt=wt/(tendency_cases*g) if tendency_cases else wt
        baseline=matrix@alpha[j] if len(matrix) else np.array([])
        rms=np.sqrt(np.sum(wf*baseline**2)/wf.sum()) if wf.sum()>0 else 0.
        rms=float(rms) if rms>1e-8 else 1.
        records.append((matrix/rms,wf,wt));scale.append(rms)
        counts.append(dict(category=name,pairs=len(matrix),feature_case_weight=feature_cases,
            tendency_case_weight=tendency_cases,excluded_true_concept_active_cases=excluded,margin_RMS=rms))
    maximum=max(len(v[0]) for v in records)
    design=np.zeros((g,maximum,k));pw=np.zeros((2,g,maximum))
    for j,(matrix,wf,wt) in enumerate(records):
        design[j,:len(matrix)]=matrix;pw[0,j,:len(matrix)]=wt;pw[1,j,:len(matrix)]=wf
    return design,pw,np.asarray(scale),counts


def main(view):
    p,m,z,a,r,tr=d.load_resource('Derm7pt','resnet50')
    frequency=z[tr].sum(0);keep=frequency>=view
    out=HERE/'inputs';out.mkdir(exist_ok=True)
    pd.DataFrame(dict(concept=p['vocabulary_names'],train_positive_count=frequency,retained=keep)).to_csv(out/f'concept_mask_{view}.csv',index=False)
    global_rows=pd.read_csv(JOINT/'bank_candidates.csv')
    for repeat in PLAN['repeats']:
        dest=folder(view,repeat);dest.mkdir(parents=True,exist_ok=True)
        lock=dest/'preparation_lock.json'
        if lock.exists():d.check_hashes(lock);print('Verified prepared',view,repeat,flush=True);continue
        weight,fold,draw=d.get_draw('Derm7pt',m,tr,repeat);active=weight>0
        original=z[tr][active];x=z[tr].copy();x[:,~keep]=0
        prep=d.stable_core.prepare_three(x,a[tr],weight,fold,p['fit_groups'])
        gw=[];gb=[];fw=np.zeros((5,len(p['fit_groups']),z.shape[1],a.shape[1]));q=np.zeros((int(active.sum()),len(p['fit_groups']),a.shape[1]));qa=[]
        for j,(name,members) in enumerate(p['fit_groups'].items()):
            part=prep['category_plans'][name]
            w,b,check=d.stable_core.solve_regression(part['full'],PLAN['lambda_fixed'],**p['solver'])
            full=np.zeros((z.shape[1],a.shape[1]));full[members]=w;gw.append(full);gb.append(b)
            qa.append(dict(stage=name+'_full',**check))
            for f,(hold,plan) in enumerate(part['folds']):
                w,b,check=d.stable_core.solve_regression(plan,PLAN['lambda_fixed'],**p['solver'])
                fw[f,j,members]=w
                q[hold,j]=prep['x'][hold][:,members]@w+b;qa.append(dict(stage=name+'_fold'+str(f),**check))
        gw=np.stack(gw);gb=np.stack(gb)
        alpha,bias,check=d.stable_core.fusion_regression(q,prep['y'],prep['weights'],0.,**p['solver'])
        stats=alpha_core.fusion_statistics(q,prep['y'],prep['weights']);del q
        base=alpha_core.make_mapping(gw,gb,alpha,stats)
        le,leqa=d.signed_mapping(prep,PLAN['lambda_fixed'],1e-8,**p['solver'])
        if view==0:
            old=global_rows[global_rows.dataset.eq('Derm7pt')&global_rows.architecture.eq('resnet50')&global_rows['repeat'].eq(repeat)&global_rows['lambda'].eq(.001)]
            for name,value in [('CRysTal_NNLS_fusion',base),('LE_L1',le)]:
                archived=np.load(old[old.method.eq(name)].iloc[0].weights_path,allow_pickle=False)
                np.testing.assert_allclose(value['weights'],archived['weights'],atol=1e-9,rtol=0)
                np.testing.assert_allclose(value['intercept'],archived['intercept'],atol=1e-9,rtol=0)
        base.update(keep_concepts=keep);le.update(keep_concepts=keep)
        np.savez_compressed(dest/'response_only_C.npz',**base)
        np.savez_compressed(dest/'fixed_LE_same_vocabulary.npz',**le)
        design,pair_weight,scales,pairs=ranking_design(original,r[tr][active],weight[active],fold[active],fw,
            alpha,p['fit_groups'],p['tendencies'],keep)
        np.savez_compressed(dest/'training_design.npz',category_weights=gw,category_intercepts=gb,
            fold_category_weights=fw,alpha_reference=alpha,keep_concepts=keep,ranking_features=design,
            ranking_pair_weights=pair_weight,margin_scales=scales,**stats)
        pd.DataFrame(pairs).to_csv(dest/'ranking_pair_counts.csv',index=False)
        pd.DataFrame(qa+[dict(stage='NNLS_fusion',**check),dict(stage='signed_LE',**leqa)]).to_csv(dest/'solver_checks.csv',index=False)
        pd.DataFrame(dict(patient_id=m.loc[tr,'patient_id'],multiplicity=weight,fold=fold)).to_csv(dest/'training_draw.csv',index=False)
        files=[HERE/'plan.json',HERE/'common.py',HERE/'prepare.py',*dest.glob('*.npz'),*dest.glob('*.csv'),out/f'concept_mask_{view}.csv']
        lock.write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
        print('PREPARED',view,repeat,'pairs',sum(row['pairs'] for row in pairs),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--view',type=int,required=True);args=parser.parse_args();main(args.view)
