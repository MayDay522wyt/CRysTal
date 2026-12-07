"""Independently verify training-only masks, OOF ranking pairs and tuning selections."""
import importlib.util
import json
import numpy as np
import pandas as pd
from common import HERE,JOINT,PLAN,VIEWS,d,folder

spec=importlib.util.spec_from_file_location('rank_rare_independent_metrics',JOINT/'verify_and_lock_tuning.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def main():
    p,m,z,_,r,tr=d.load_resource('Derm7pt','resnet50');va=m.split.eq('tune').to_numpy()
    counts=z[tr].sum(0);np.testing.assert_array_equal(counts>=5,counts>=10)
    pd.DataFrame(dict(concept=p['vocabulary_names'],train_positive_count=counts,retained=counts>=10)).to_csv(HERE/'inputs/concept_mask_10.csv',index=False)
    selections=[];candidates=[];pairs_checked=0;metrics_checked=0;files=[];solver=[]
    for view in VIEWS:
        keep=counts>=view
        for repeat in PLAN['repeats']:
            dest=folder(view,repeat);lock=dest/'tuning_lock.json';d.check_hashes(lock);files.append(lock)
            selected=pd.read_csv(dest/'selections.csv');trial=pd.read_csv(dest/'tuning_candidates.csv')
            assert len(selected)==11 and len(trial)==11
            design=np.load(dest/'training_design.npz',allow_pickle=False)
            fw=design['fold_category_weights'];phi=design['ranking_features'];scales=design['margin_scales'];pw=design['ranking_pair_weights']
            np.testing.assert_array_equal(design['keep_concepts'],keep)
            assert np.all(fw[:,:,~keep,:]==0) and np.all(design['category_weights'][:,~keep,:]==0)
            weight,fold,_=d.get_draw('Derm7pt',m,tr,repeat);active=weight>0
            labels=z[tr][active];relevance=r[tr][active];fold=fold[active];weight=weight[active]
            for g,members in enumerate(p['fit_groups'].values()):
                members=np.asarray(members);available=members[keep[members]];j=0;feature_total=0.;tendency_total=0.
                for i in range(len(labels)):
                    true=members[labels[i,members].argmax()]
                    if not keep[true]:continue
                    opponents=available[available!=true]
                    if not len(opponents):continue
                    feature_total+=weight[i]
                    if any(p['tendencies'][c]!=p['tendencies'][true] for c in opponents):tendency_total+=weight[i]
                for i in range(len(labels)):
                    true=members[labels[i,members].argmax()]
                    if not keep[true]:continue
                    opponents=available[available!=true]
                    opposite=[c for c in opponents if p['tendencies'][c]!=p['tendencies'][true]]
                    for other in opponents:
                        expected=relevance[i]*(fw[fold[i],g,true]-fw[fold[i],g,other])/scales[g]
                        np.testing.assert_allclose(phi[g,j],expected,atol=1e-12,rtol=1e-12)
                        expected_f=weight[i]/len(opponents)/feature_total/len(p['fit_groups'])
                        expected_t=weight[i]/len(opposite)/tendency_total/len(p['fit_groups']) if other in opposite else 0.
                        np.testing.assert_allclose([pw[0,g,j],pw[1,g,j]],[expected_t,expected_f],atol=1e-14,rtol=1e-12)
                        j+=1;pairs_checked+=1
                assert np.all(phi[g,j:]==0) and np.all(pw[:,g,j:]==0)
            cache={}
            for path in pd.concat([trial.readout_path,selected.readout_path]).unique():
                model=np.load(path,allow_pickle=False);raw=r[va]@model['weights'].T
                top=np.column_stack([np.asarray(ix)[np.where(keep[np.asarray(ix)][None,:],raw[:,ix],-np.inf).argmax(1)] for ix in p['evaluation_groups'].values()])
                values,_=audit.independent_metrics(top,z[va],p);cache[path]=values
                assert np.all(model['weights'][~keep]==0)
                if 'mu' not in path and 'fixed_LE' in path:pass
                elif 'mu' in path:
                    assert np.all(model['weights']>=0) and np.all((model['fusion']>=0)&(model['fusion']<=2))
            for _,row in pd.concat([trial,selected],ignore_index=True).iterrows():
                for metric in d.METRICS:np.testing.assert_allclose(row['tune_'+metric],cache[row.readout_path][metric],atol=1e-12,rtol=0)
                metrics_checked+=1
            global_reference=[]
            for name in ['response_only_C.npz','fixed_LE_same_vocabulary.npz']:
                model=np.load(folder(0,repeat)/name,allow_pickle=False);raw=r[va]@model['weights'].T
                top=np.column_stack([np.asarray(ix)[raw[:,ix].argmax(1)] for ix in p['evaluation_groups'].values()])
                value,_=audit.independent_metrics(top,z[va],p);global_reference.append([value[name] for name in d.METRICS])
            envelope=np.max(global_reference,axis=0);own=trial[trial.family.eq('response_only')].iloc[0]
            for _,row in selected[~selected.selection_rule.eq('fixed_control')].iterrows():
                pool=trial if row.selection_family=='all_rank' else trial[trial.family.isin(['response_only',row.selection_family])]
                work=pool.copy();vector=work[['tune_'+name for name in d.METRICS]].to_numpy()
                if row.selection_rule=='preserve_C':
                    work=work[(vector>=own[['tune_'+name for name in d.METRICS]].to_numpy(float)[None,:]-1e-12).all(1)]
                columns=['tune_'+name for name in d.METRICS];ascending=[False]*4
                if row.selection_rule=='balanced':
                    delta=vector-envelope;work['minimum_gain']=delta.min(1);work['mean_gain']=delta.mean(1)
                    columns=['minimum_gain','mean_gain',*columns];ascending=[False,False,*ascending]
                expected=work.sort_values(columns+['mu','candidate_id'],ascending=ascending+[True,True],kind='stable').iloc[0]
                assert expected.candidate_id==row.candidate_id
            qa=json.loads((dest/'optimizer_diagnostics.json').read_text());assert qa['max_projected_KKT']<=3e-5
            solver.append(dict(view=view,repeat=repeat,max_projected_KKT=qa['max_projected_KKT']))
            selections.extend(selected.to_dict('records'));candidates.extend(trial.to_dict('records'))
            del design,fw,phi,pw
        print('Independent OOF pair and tuning verification PASS',view,flush=True)
    pd.DataFrame(selections).to_csv(HERE/'all_selections.csv',index=False)
    pd.DataFrame(candidates).to_csv(HERE/'all_tuning_candidates.csv',index=False)
    pd.DataFrame(solver).to_csv(HERE/'optimizer_KKT_summary.csv',index=False)
    report=dict(status='PASS',ranking_pairs_independently_checked=pairs_checked,tuning_metric_records_checked=metrics_checked,
        rarity_counts_from_training_only=True,all_same_draws_and_folds=True,no_rare_images_removed_from_response_fitting=True,
        full_vocab_primary=True,threshold10_alias_of5=True,test_scored=False)
    (HERE/'tuning_verification.json').write_text(json.dumps(report,indent=2))
    files.extend([HERE/name for name in ['plan.json','common.py','verify_freeze.py','all_selections.csv','all_tuning_candidates.csv',
        'optimizer_KKT_summary.csv','tuning_verification.json','inputs/concept_mask_10.csv']])
    (HERE/'tuning_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
    print('ALL RANK/RARE TUNING LOCKED',pairs_checked,metrics_checked,flush=True)


if __name__=='__main__':main()
