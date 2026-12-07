"""Independently audit validation predictions, guards, selection and provenance."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,matthews_corrcoef
import joint_data as d


def independent_top(relevance,model,p):
    fine=relevance@model['fine_weights'].T+model['fine_bias']
    mode=str(model['mode']);tend=np.asarray(p['tendencies']);columns=[]
    raw=relevance@model['coarse_weights'].T if mode in ['preserve','partial'] else None
    for j,members in enumerate(p['evaluation_groups'].values()):
        members=np.asarray(members);allowed=np.ones((len(fine),len(members)),bool)
        if mode=='neuron_mass' and bool(model['restrict_coverage']):
            covered=model['coverage'][members]
            if covered.any():allowed[:]=covered[None,:]
        if mode in ['preserve','partial']:
            original=tend[members[raw[:,members].argmax(1)]]==1
            positive=original
            if mode=='partial':
                plus=members[tend[members]==1];minus=members[tend[members]!=1]
                margin=raw[:,plus].max(1)-raw[:,minus].max(1)
                sd,mean=model['class_sd'][j],model['class_mean'][j]
                a,b=model['class_a'][j],model['class_b'][j];strength=float(model['shrink'])
                value=(1-strength)*margin/sd+strength*(a*(margin-mean)/sd+b)
                positive=np.where(value>0,True,np.where(value<0,False,original))
            allowed=(tend[members][None,:]==1)==positive[:,None]
        value=np.where(allowed,fine[:,members],-np.inf)
        columns.append(members[value.argmax(1)])
    return np.column_stack(columns)


def independent_metrics(top,labels,p):
    tend=np.asarray(p['tendencies']);feature=[];accuracy=[];f1=[];mcc=[];denominators=[]
    for j,(name,members) in enumerate(p['evaluation_groups'].items()):
        members=np.asarray(members);reference=labels[:,members]
        known=np.isfinite(reference).all(1);positive=np.nan_to_num(reference)>.5
        fe=known&positive.any(1)
        feature.append(float(np.mean(labels[np.flatnonzero(fe),top[fe,j]]>.5)))
        benign=(positive&(tend[members]==-1)).any(1);malignant=(positive&(tend[members]==1)).any(1)
        valid=known&(benign^malignant)
        yy=malignant[valid];pp=tend[top[valid,j]]==1
        assert len(yy)>0
        accuracy.append(float(np.mean(yy==pp)));f1.append(f1_score(yy,pp,zero_division=0));mcc.append(matthews_corrcoef(yy,pp))
        denominators.append({'category':name,'feature_n':int(fe.sum()),'tendency_n':int(valid.sum())})
    return {'macro_tendency':float(np.mean(accuracy)),'macro_feature':float(np.mean(feature)),
            'macro_MCC':float(np.mean(mcc)),'macro_F1':float(np.mean(f1))},denominators


def canonical(row):
    return {key:value for key,value in row.items() if not pd.isna(value)}


def ranking(frame,own,envelope,phase2=False):
    frame=frame.copy();values=frame[['tune_'+key for key in d.METRICS]].to_numpy(float)
    valid=(values>=own[None,:]-1e-12).all(1)
    work=frame.loc[valid].copy();gain=values[valid]-envelope
    work['audit_min']=-gain.min(1);work['audit_mean']=-gain.mean(1)
    q=work['q'].fillna(0) if 'q' in work else pd.Series(0,index=work.index)
    alpha=work['alpha'].fillna(0) if 'alpha' in work else pd.Series(0,index=work.index)
    eta=work['eta'].fillna(0) if 'eta' in work else pd.Series(0,index=work.index)
    shrink=work['shrink'].fillna(0) if 'shrink' in work else pd.Series(0,index=work.index)
    gamma=work['gamma'].fillna(0) if phase2 and 'gamma' in work else pd.Series(0,index=work.index)
    cover=work['restrict_coverage'].fillna(False).astype(bool) if phase2 and 'restrict_coverage' in work else pd.Series(False,index=work.index)
    work['audit_complexity']=q+(alpha>0).astype(int)+(eta>0).astype(int)+(gamma>0).astype(int)+cover.astype(int)
    work['audit_strength']=alpha+eta+shrink+gamma+cover.astype(int)
    work['class_coefficients']=work.class_coefficients.fillna(0)
    return work.sort_values(['audit_min','audit_mean','class_coefficients','audit_complexity','audit_strength','candidate_id'],kind='stable').iloc[0]


def main():
    d.check_hashes(d.HERE/'bank_lock.json')
    bank=pd.read_csv(d.HERE/'bank_candidates.csv');assert len(bank)==3080
    output=d.HERE/'verification';output.mkdir(exist_ok=True)
    selections=[];references=[];transfer=[];coverage=[];count=0;candidate_total=0;reproduced=0
    lock_files=[d.HERE/'development_plan.json',d.HERE/'selection_plan.json',d.HERE/'phase2_plan.json',
        d.HERE/'bank_lock.json',d.HERE/'verify_and_lock_tuning.py',d.HERE/'test_joint_mapping.py',d.HERE/'test_phase2.py']
    legacy=pd.read_csv(d.BREAST/'selections.csv')
    for dataset,architecture in d.RESOURCES:
        first=d.HERE/'development'/dataset/architecture;second=d.HERE/'phase2'/dataset/architecture
        for folder in [first,second]:d.check_hashes(folder/'tuning_lock.json');lock_files.append(folder/'tuning_lock.json')
        s1=pd.read_csv(first/'selections.csv');s2=pd.read_csv(second/'selections.csv')
        raw=pd.read_csv(first/'raw_reference_selections.csv')
        c1=pd.read_csv(first/'all_candidates.csv.gz');c2=pd.read_csv(second/'extra_candidates.csv.gz')
        assert len(s1)==220 and len(s2)==88 and len(c1)==52360 and len(c2)==5544
        candidate_total+=len(c1)+len(c2)
        for repeat in [-1,*range(10)]:
            rr=raw[raw['repeat'].eq(repeat)].set_index('method')
            envelope=np.max([rr.loc[method,['tune_'+metric for metric in d.METRICS]].to_numpy(float) for method in d.METHODS],axis=0)
            for method in d.METHODS:
                own=rr.loc[method,['tune_'+metric for metric in d.METRICS]].to_numpy(float)
                group=c1[c1['repeat'].eq(repeat)&c1.method.eq(method)]
                assert len(group)==1190
                best=ranking(group,own,envelope)
                selected=s1[s1['repeat'].eq(repeat)&s1.method.eq(method)&s1.selection_setting.eq('joint')].iloc[0]
                assert best.candidate_id==selected.candidate_id
                extra=c2[c2['repeat'].eq(repeat)&c2.method.eq(method)]
                assert len(extra)==126
                pool=pd.concat([pd.DataFrame([selected]),extra],ignore_index=True)
                final=ranking(pool,own,envelope,phase2=True)
                chosen=s2[s2['repeat'].eq(repeat)&s2.method.eq(method)&s2.selection_setting.eq('joint_final')].iloc[0]
                assert final.candidate_id==chosen.candidate_id
                vector=chosen[['tune_'+metric for metric in d.METRICS]].to_numpy(float)
                assert np.all(vector>=own-1e-12)
                if dataset=='breast' and repeat>=0 and method in ['nonnegative_LE','CRysTal_L1_fusion']:
                    original='A' if method=='nonnegative_LE' else 'C'
                    old=legacy[legacy.architecture.eq(architecture)&legacy['repeat'].eq(repeat)&legacy.method.eq(original)&legacy.setting.eq('primary')].iloc[0]
                    assert rr.loc[method,'weights_path']==old.weights_path
        p,m,z,a,r,tr=d.load_resource(dataset,architecture);va=m.split.eq('tune').to_numpy()
        if dataset=='breast':
            direct=d.HERE/'transfer'/dataset/architecture;d.check_hashes(direct/'tuning_lock.json');lock_files.append(direct/'tuning_lock.json')
            st=pd.read_csv(direct/'selections.csv');assert len(st)==44;transfer.append(st)
        else:st=pd.DataFrame()
        combined=pd.concat([s1,s2,st],ignore_index=True)
        for path,rows in combined.groupby('readout_path'):
            model=np.load(path,allow_pickle=False)
            top=independent_top(r[va],model,p)
            values,den=independent_metrics(top,z[va],p)
            for metric,value in values.items():np.testing.assert_allclose(rows['tune_'+metric].to_numpy(float),value,atol=1e-12,rtol=0)
            count+=len(rows)
        for item in den:coverage.append({'dataset':dataset,'architecture':architecture,'split':'tune',**item})
        diag=pd.read_csv(first/'class_solver_diagnostics.csv')
        assert diag.KKT.max()<=1e-7
        # Rebuild every archived C dictionary from the exact category fits used by NNLS.
        if dataset=='breast':
            for repeat in range(10):
                group=bank[bank.dataset.eq(dataset)&bank.architecture.eq(architecture)&bank['repeat'].eq(repeat)]
                sd=np.load(d.HERE/'bank'/dataset/architecture/f'repeat_{repeat}'/'response_statistics.npz')['response_sd']
                for alpha in group['lambda'].unique():
                    nn=group[group.method.eq('CRysTal_NNLS_fusion')&group['lambda'].eq(alpha)].iloc[0]
                    old=group[group.method.eq('CRysTal_L1_fusion')&group['lambda'].eq(alpha)].iloc[0]
                    category=np.load(nn.weights_path,allow_pickle=False)['category_weights'];original=np.load(old.weights_path,allow_pickle=False)
                    rebuilt=np.sum(category*original['fusion'][:,None,:],axis=0);rebuilt[rebuilt/sd<=1e-8]=0
                    np.testing.assert_allclose(rebuilt,original['weights'],atol=1e-10,rtol=0);reproduced+=1
        selections.extend([s1,s2]);references.append(raw)
        print('Verified tuning',dataset,architecture,flush=True)
    all_selected=pd.concat(selections,ignore_index=True);all_ref=pd.concat(references,ignore_index=True)
    all_transfer=pd.concat(transfer,ignore_index=True)
    assert candidate_total==289520 and reproduced==560 and count==1716
    all_selected.to_csv(d.HERE/'all_local_selections.csv',index=False)
    all_ref.to_csv(d.HERE/'all_raw_references.csv',index=False)
    all_transfer.to_csv(d.HERE/'all_transfer_selections.csv',index=False)
    pd.DataFrame(coverage).to_csv(output/'fixed_tuning_denominators.csv',index=False)
    report={'status':'PASS','all_candidate_rows':candidate_total,'all_selected_validation_records_checked':count,
        'original_breast_C_dictionaries_reproduced':reproduced,'all_joint_choices_guarded_in_four_metrics':True,
        'selection_ranking_independently_rebuilt':True,'new_test_predictions_computed':False,
        'statistical_scope':'exploratory; validation performance is selection evidence, not confirmation'}
    (output/'tuning_verification.json').write_text(json.dumps(report,indent=2))
    lock_files += [d.HERE/'all_local_selections.csv',d.HERE/'all_raw_references.csv',d.HERE/'all_transfer_selections.csv',output/'tuning_verification.json']
    (d.HERE/'tuning_lock.json').write_text(json.dumps({str(path):d.sha(path) for path in lock_files},indent=2))
    (d.HERE/'status.json').write_text(json.dumps({'state':'all_resources_methods_and_transfer_locked_before_test',
        'candidate_rows':candidate_total,'selected_local_rows':len(all_selected),'strict_transfer_rows':len(all_transfer),
        'new_test_scored':False,'goal_status':'active'},indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
