"""Independent primary CI checks, earlier-LE comparator, and complete deliverables."""
import gzip
import json
import numpy as np
import pandas as pd
from fit_tune import HERE,JOINT,PLAN,d,core

# Round, prespecified representatives for a readable strength comparison.
# All strengths remain in the full-grid table; these are never test-selected winners.
REPRESENTATIVES={'ridge_one':.1,'variance_penalty':.1,'bounded_one':.1,
                 'shrink_one':.5,'shrink_mean':.5,'ridge_ReLU_alpha':.1}


def state(scores,labels,p):
    top=np.column_stack([np.asarray(ix)[scores[:,ix].argmax(1)] for ix in p['evaluation_groups'].values()])
    feature=np.full(top.shape,np.nan);truth=np.full(top.shape,np.nan);prediction=np.zeros(top.shape)
    tendency=np.asarray(p['tendencies'])
    for j,ix in enumerate(p['evaluation_groups'].values()):
        ix=np.asarray(ix);reference=labels[:,ix];known=np.isfinite(reference).all(1);pos=np.nan_to_num(reference)>.5
        valid=known&pos.any(1);feature[valid,j]=labels[np.flatnonzero(valid),top[valid,j]]>.5
        benign=(pos&(tendency[ix]==-1)).any(1);malignant=(pos&(tendency[ix]==1)).any(1)
        valid=known&(benign^malignant);truth[valid,j]=malignant[valid];prediction[:,j]=tendency[top[:,j]]==1
    return dict(feature=feature,truth=truth,pred=prediction,top=top)


def independent_boot(states,counts):
    values={name:[] for name in d.METRICS}
    for s in states:
        feature=s['feature'];truth=s['truth'];valid=np.isfinite(truth);y=np.nan_to_num(truth);p=s['pred']
        n=counts@np.isfinite(feature).astype(float);hit=counts@np.nan_to_num(feature)
        tp=counts@(valid*y*p);tn=counts@(valid*(1-y)*(1-p));fp=counts@(valid*(1-y)*p);fn=counts@(valid*y*(1-p))
        total=tp+tn+fp+fn;den=2*tp+fp+fn
        f1=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)
        den=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn));mcc=np.divide(tp*tn-fp*fn,den,out=np.zeros_like(tp),where=den>0)
        f1[total==0]=np.nan;mcc[total==0]=np.nan
        values['macro_feature'].append((hit/n).mean(1));values['macro_tendency'].append(((tp+tn)/total).mean(1))
        values['macro_MCC'].append(mcc.mean(1));values['macro_F1'].append(f1.mean(1))
    return {name:np.mean(value,axis=0) for name,value in values.items()}


def intervals(value):
    value=value[np.isfinite(value)]
    a,b,c,e=np.quantile(value,[.025,.975,.00625,.99375])
    return dict(CI95_low=a,CI95_high=b,simultaneous4_low=c,simultaneous4_high=e)


def write_workbook(path,tables):
    from openpyxl.styles import Font,PatternFill,Alignment
    with pd.ExcelWriter(path,engine='openpyxl') as writer:
        for name,frame in tables.items():
            frame.to_excel(writer,sheet_name=name,index=False);ws=writer.sheets[name]
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
            for column in ws.iter_cols():
                header=column[0];header.font=Font(bold=True,color='FFFFFF');header.fill=PatternFill('solid',fgColor='274C77')
                header.alignment=Alignment(wrap_text=True);ws.row_dimensions[1].height=32
                ws.column_dimensions[header.column_letter].width=min(50,max(14,max(len(str(cell.value or '')) for cell in column[:60])+2))
                for cell in column[1:]:
                    if isinstance(cell.value,float):cell.number_format='0.000000'


def main():
    assert json.loads((HERE/'test_verification.json').read_text())['status']=='PASS'
    assert json.loads((HERE/'grid_sensitivity_status.json').read_text())['state']=='complete'
    out=HERE/'results';runs=pd.read_csv(out/'per_repeat_metrics.csv');summary=pd.read_csv(out/'summary_flat.csv')
    pairs=pd.read_csv(out/'paired_differences_CI.csv');selections=pd.read_csv(HERE/'all_selections.csv')
    grid=pd.read_csv(out/'all_fixed_grid_test_metrics.csv');legacy=pd.read_csv(HERE/'legacy_sensitivity/per_seed_metrics.csv')
    checked=0;prior_pairs=[];case_frames=[]
    for dataset,architecture in PLAN['resources']:
        p,m,z,_,_,_=d.load_resource(dataset,architecture);te=m.split.eq('test').to_numpy();labels=z[te]
        manifest=m.loc[te].reset_index(drop=True);dest=out/dataset/architecture
        data=np.load(dest/'all_selected_case_predictions.npz',allow_pickle=False)
        names=data['variants'].tolist();lookup={name:j for j,name in enumerate(names)}
        np.testing.assert_array_equal(data['image_id'],manifest.image_id.to_numpy(str))
        np.testing.assert_array_equal(data['concepts'],np.asarray(p['vocabulary_names']))
        # ReLU on an already nonnegative fusion must remain an exact identity.
        for readout in PLAN['readouts']:
            np.testing.assert_array_equal(data['ranking_scores'][:,lookup['original_NNLS__fixed_control__'+readout]],
                data['ranking_scores'][:,lookup['alpha_ReLU_identity__fixed_control__'+readout]])
        reference=[]
        for repeat in range(10):
            path=JOINT/'results/predictions'/dataset/architecture/'original_reference/LE_L1'/f'repeat_{repeat}.npz'
            pred=np.load(path,allow_pickle=False);np.testing.assert_array_equal(pred['image_id'],data['image_id'])
            np.testing.assert_array_equal(pred['concepts'],data['concepts']);reference.append(state(pred['ranking_scores'],labels,p))
        cohorts={'original_split':np.ones(len(manifest),bool)}
        if dataset=='breast':cohorts['exclude_exact_cross_split_duplicates']=~manifest.sha256.isin(set(m.loc[~te,'sha256'])).to_numpy()
        for cohort,mask in cohorts.items():
            counts=np.load(dest/(cohort+'_bootstrap_draws.npz'),allow_pickle=False)['counts']
            def subset(st):return {key:value[mask] for key,value in st.items()}
            def list_for(keys):
                return [subset(state(data['ranking_scores'][i+1,lookup[key]],labels,p)) for i,key in enumerate(keys)]
            key='all_families__guarded';primary=list_for([key]*10);c=independent_boot(primary,counts)
            fixed={
                'original_NNLS':['original_NNLS__fixed_control__signed_LRP']*10,
                'original_LE_L1':['LE_L1__fixed_control__signed_LRP']*10,
                'original_nonnegative_LE':['nonnegative_LE__fixed_control__signed_LRP']*10,
                'equal_one':['equal_one__fixed_control__signed_LRP']*10}
            actual=runs[runs.dataset.eq(dataset)&runs.architecture.eq(architecture)&runs.cohort.eq(cohort)&runs.variant.eq(key)&runs['repeat'].ge(0)].set_index('repeat')
            fixed['matched_ReLU_LE_L1']=['LE_L1__fixed_control__'+actual.loc[i,'readout'] for i in range(10)]
            for baseline,keys in fixed.items():
                b=independent_boot(list_for(keys),counts)
                for metric in d.METRICS:
                    result=intervals(c[metric]-b[metric])
                    old=pairs[pairs.dataset.eq(dataset)&pairs.architecture.eq(architecture)&pairs.cohort.eq(cohort)&pairs.variant.eq(key)&pairs.baseline.eq(baseline)&pairs.metric.eq(metric)].iloc[0]
                    for field,value in result.items():np.testing.assert_allclose(value,old[field],atol=1e-12,rtol=0)
                    checked+=1
            previous=[subset(st) for st in reference];b=independent_boot(previous,counts)
            cpoint=independent_boot(primary,np.ones((1,int(mask.sum()))));bpoint=independent_boot(previous,np.ones((1,int(mask.sum()))))
            for metric in d.METRICS:
                prior_pairs.append(dict(dataset=dataset,architecture=architecture,cohort=cohort,variant=key,
                    baseline='earlier independently feature-tuned raw signed LE; lambda is not fixed0.001',metric=metric,
                    paired_mean=float(cpoint[metric][0]-bpoint[metric][0]),**intervals(c[metric]-b[metric])))
        # Human-readable case decisions for primary algorithms and all raw controls.
        wanted=['all_families__guarded','all_families__tendency_best',
            'original_NNLS__fixed_control__signed_LRP','LE_L1__fixed_control__signed_LRP',
            'nonnegative_LE__fixed_control__signed_LRP','equal_one__fixed_control__signed_LRP']
        tendencies=np.asarray(p['tendencies'])
        for repeat_position,repeat in enumerate(PLAN['repeats']):
            for name in wanted:
                st=state(data['ranking_scores'][repeat_position,lookup[name]],labels,p)
                for j,category in enumerate(p['evaluation_groups']):
                    top=st['top'][:,j]
                    case_frames.append(pd.DataFrame(dict(dataset=dataset,architecture=architecture,repeat=repeat,variant=name,
                        image_id=manifest.image_id,patient_unit=manifest.patient_id,category=category,
                        top_concept=np.asarray(p['vocabulary_names'])[top],feature_hit=st['feature'][:,j],
                        reference_tendency=st['truth'][:,j],predicted_tendency=st['pred'][:,j],neutral_prediction=tendencies[top]==0)))
        print('Independent primary CIs and prior-LE comparison verified',dataset,architecture,flush=True)
    pd.DataFrame(prior_pairs).to_csv(out/'comparison_with_earlier_feature_tuned_LE.csv',index=False)
    cases=pd.concat(case_frames,ignore_index=True);cases.to_csv(out/'primary_case_decisions.csv.gz',index=False)
    outcomes=[]
    for key,frame in pairs.groupby(['dataset','architecture','cohort','variant','baseline']):
        outcomes.append(dict(zip(['dataset','architecture','cohort','variant','baseline'],key),
            positive_mean_metrics=int((frame.paired_mean>1e-12).sum()),negative_mean_metrics=int((frame.paired_mean<-1e-12).sum()),
            positive_marginal_CIs=int((frame.CI95_low>0).sum()),positive_simultaneous4_CIs=int((frame.simultaneous4_low>0).sum())))
    outcomes=pd.DataFrame(outcomes);outcomes.to_csv(out/'four_metric_outcomes.csv',index=False)
    representatives=grid[[bool(row.family in REPRESENTATIVES and row.strength==REPRESENTATIVES[row.family]) for _,row in grid.iterrows()]].copy()
    reps=representatives[representatives['repeat'].ge(0)].groupby(['dataset','architecture','cohort','family','strength','readout'])
    rep_rows=[]
    for key,frame in reps:
        row=dict(zip(['dataset','architecture','cohort','family','strength','readout'],key))
        for metric in d.METRICS+['alpha_CV_mean']:row[metric+'_mean']=frame[metric].mean();row[metric+'_SD']=frame[metric].std(ddof=1)
        rep_rows.append(row)
    reps=pd.DataFrame(rep_rows);reps.to_csv(out/'prespecified_round_strength_representatives.csv',index=False)
    notes=[
      ('范围','5个冻结资源：Derm7pt RN50及乳腺四骨干。55次拟合=10次原配对训练重采样+单列全训练池。未训练诊断网络、未改原始数据或LRP缓存。'),
      ('本轮lambda','所有类别回归与LE固定lambda=0.001；沿用规范化X6实现。约束只改变跨类别融合。此数值不能与旧softplus迭代的未标准化响应目标直接等同，也不是联合调lambda后的最佳结果。'),
      ('拟合位置','融合只使用训练池五折折外预测；独立调参集选强度和ReLU位置；全部资源选择锁定后才统一评估。'),
      ('比较规模','6类约束，每类6个预设强度，3种读出，加固定控制；共6600调参候选，2200冻结选择记录。'),
      ('非负约束','ridge_one、variance_penalty、bounded_one均在拟合时约束alpha>=0；ridge_ReLU_alpha先无约束岭拟合，再裁掉负系数，不等于约束最优解。'),
      ('相似性','variance_penalty惩罚每个神经元内各类别alpha偏离其均值；ridge_one惩罚偏离1；bounded_one硬性限制[1-delta,1+delta]。'),
      ('选择与回退','guarded要求调参四项都不低于原固定lambda NNLS；不满足时回退原映射，故某家族行并不保证每次真正使用该约束。tendency_best另列全部折中结果。'),
      ('ReLU三位置','已非负alpha再ReLU严格不变；ReLU_LRP截断神经元负相关性，保持原归一化分母；ReLU_concept截断最后概念分数，可能制造零分并列，须查看tie_fraction。'),
      ('指标','主要均为按类别宏平均的feature、tendency、MCC、F1；旧表pooled MCC/F1单列，不能与macro混用。乳腺30输入概念、6个固定评估类别。'),
      ('参考分母','所有方法保持原多阳性、缺失、中性及混合倾向掩膜。没有为了结果筛选病例、神经元、层、种子或检查点。'),
      ('完整强度表','完整预设强度测试表是在主评估后补充的敏感性分析；没有新增参数、没有选择测试最佳方案、没有替换已冻结主要选择。'),
      ('旧乳腺','3个旧softplus FULL模型只做固定系数变换和ReLU，属于回顾性验证集敏感性。新约束重拟合使用规范划分资源，不以旧验证标签拟合新参数。'),
      ('旧配置恢复','旧shape评估包含Regular shape，当前feature_data.json已不列此项。只在副本恢复后逐病例复现旧记录，未改原文件。'),
      ('不确定性','2000次相同图像单位配对bootstrap，条件于10个固定拟合；SD另报。simultaneous4只校正给定比较的4指标，不对全部家族和骨干统一校正。'),
      ('划分限制','一图一病人按作者要求，真实患者身份未核实。乳腺原划分字节重复保留主分析，同一剔重掩膜另报；此前测试多次被查看，本轮仍属探索性。'),
      ('旧LE补充比较','另与此前独立调lambda选出的原始LE比较，避免把固定lambda下的优势误写成优于充分调参LE。该比较lambda不同，单独解释。'),
      ('可复用资源','fitting/<数据>/<骨干>/<repeat>/保存训练折、充分统计量、全部alpha、选中映射及配置；results/<数据>/<骨干>/保存全部选中逐病例概念分数。')]
    note=pd.DataFrame(notes,columns=['项目','说明'])
    full=selections[selections['repeat'].eq(-1)&~selections.selection_rule.eq('fixed_control')]
    display=summary.copy()
    for metric in d.METRICS:display[metric+' mean ± SD']=[f'{a:.6f} ± {b:.6f}' for a,b in zip(display[metric+'_mean'],display[metric+'_SD'])]
    display=display[['dataset','architecture','cohort','variant',*[m+' mean ± SD' for m in d.METRICS],
        'alpha_CV_mean','ReLU_LRP_selected_repeats','ReLU_concept_selected_repeats','fallback_repeats']]
    grid_means=[]
    for key,frame in grid[grid['repeat'].ge(0)].groupby(['dataset','architecture','cohort','family','strength','readout']):
        row=dict(zip(['dataset','architecture','cohort','family','strength','readout'],key))
        for metric in d.METRICS+['alpha_CV_mean','top1_tie_fraction']:row[metric+'_mean']=frame[metric].mean();row[metric+'_SD']=frame[metric].std(ddof=1)
        grid_means.append(row)
    legacy_summary=legacy.groupby(['family','strength','readout'])[['macro_feature_acc','macro_tendency_acc','macro_MCC','macro_F1','pooled_MCC','pooled_F1','alpha_CV_mean']].mean().reset_index()
    tables={'说明与限制':note,'主要及各家族均值SD':display,'全部选中数值':summary,
        '四指标共同改善':outcomes,'配对差值与CI':pairs,'与先前调参LE比较':pd.DataFrame(prior_pairs),
        '预设代表强度':reps,'全部预设强度均值SD':pd.DataFrame(grid_means),
        '全部强度逐次结果':grid,'选中方法逐次结果':runs,'全训练池选择':full,
        '全部冻结选择':selections,'全部调参候选':pd.read_csv(HERE/'all_tuning_candidates.csv'),
        '逐类别混淆矩阵':pd.read_csv(out/'per_category_confusions.csv'),
        '旧乳腺全部变换均值':legacy_summary,'旧乳腺逐种子结果':legacy,
        '旧乳腺全部配对区间':pd.read_csv(HERE/'legacy_sensitivity/all_prespecified_pairwise_CI.csv')}
    write_workbook(out/'group_alpha约束与ReLU_完整比较.xlsx',tables)
    (out/'实验说明.txt').write_text('\n\n'.join(k+'：'+v for k,v in notes),encoding='utf-8')
    report=dict(status='PASS',independent_primary_metric_CIs_rebuilt=checked,
        alpha_ReLU_identity_all_fits_and_resources_checked=True,primary_case_rows=len(cases),
        no_new_fits_or_selection=True,source_locks_unchanged=True)
    d.check_hashes(HERE/'tuning_lock.json');d.check_hashes(HERE/'evaluation_lock.json');d.check_hashes(HERE/'grid_sensitivity_lock.json')
    (HERE/'final_verification.json').write_text(json.dumps(report,indent=2))
    files=[HERE/'plan.json',HERE/'alpha_core.py',HERE/'fit_tune.py',HERE/'verify_freeze.py',HERE/'evaluate.py',
        HERE/'legacy_sensitivity.py',HERE/'grid_sensitivity.py',HERE/'post_analysis.py',HERE/'final_verification.json',
        *out.glob('*.csv'),*out.glob('*.xlsx'),*out.glob('*.txt')]
    (HERE/'delivery_sha256.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
    print('DELIVERABLES COMPLETE',checked,len(cases),flush=True)


if __name__=='__main__':main()
