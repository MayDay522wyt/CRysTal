"""Independently rebuild all test metrics/CIs and report rarity coverage separately."""
import importlib.util
import json
import numpy as np
import pandas as pd
from common import HERE,JOINT,PLAN,VIEWS,d,folder

spec=importlib.util.spec_from_file_location('rank_rare_independent_test',JOINT/'verify_and_lock_tuning.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def independent_state(top,labels,p):
    tendency=np.asarray(p['tendencies']);feature=np.full(top.shape,np.nan);truth=np.full(top.shape,np.nan)
    pred=(tendency[top]==1).astype(float)
    for j,members in enumerate(p['evaluation_groups'].values()):
        ix=np.asarray(members);ref=labels[:,ix];known=np.isfinite(ref).all(1);pos=np.nan_to_num(ref)>.5
        valid=known&pos.any(1);feature[valid,j]=labels[np.flatnonzero(valid),top[valid,j]]>.5
        benign=(pos&(tendency[ix]==-1)).any(1);malignant=(pos&(tendency[ix]==1)).any(1)
        valid=known&(benign^malignant);truth[valid,j]=malignant[valid]
    return dict(feature=feature,truth=truth,pred=pred,top=top)


def independent_boot(states,counts):
    result={name:[] for name in d.METRICS}
    for s in states:
        valid=np.isfinite(s['truth']);y=np.nan_to_num(s['truth']);pred=s['pred']
        tp=counts@(valid*y*pred);tn=counts@(valid*(1-y)*(1-pred));fp=counts@(valid*(1-y)*pred);fn=counts@(valid*y*(1-pred))
        den=counts@np.isfinite(s['feature']).astype(float);hits=counts@np.nan_to_num(s['feature'])
        total=tp+tn+fp+fn;fden=2*tp+fp+fn;mden=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        f1=np.divide(2*tp,fden,out=np.zeros_like(tp),where=fden>0)
        mcc=np.divide(tp*tn-fp*fn,mden,out=np.zeros_like(tp),where=mden>0)
        f1[total==0]=np.nan;mcc[total==0]=np.nan
        result['macro_feature'].append((hits/den).mean(1));result['macro_tendency'].append(((tp+tn)/total).mean(1))
        result['macro_F1'].append(f1.mean(1));result['macro_MCC'].append(mcc.mean(1))
    return {key:np.mean(value,axis=0) for key,value in result.items()}


def bounds(values):
    values=values[np.isfinite(values)]
    a,b,c,e=np.quantile(values,[.025,.975,.00625,.99375])
    return dict(CI95_low=a,CI95_high=b,simultaneous4_low=c,simultaneous4_high=e)


def workbook(path,tables):
    from openpyxl.styles import Font,PatternFill,Alignment
    with pd.ExcelWriter(path,engine='openpyxl') as writer:
        for title,frame in tables.items():
            frame.to_excel(writer,sheet_name=title,index=False);ws=writer.sheets[title]
            ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions;ws.row_dimensions[1].height=30
            for column in ws.iter_cols():
                header=column[0];header.font=Font(bold=True,color='FFFFFF');header.fill=PatternFill('solid',fgColor='274C77')
                header.alignment=Alignment(wrap_text=True)
                ws.column_dimensions[header.column_letter].width=min(55,max(14,max(len(str(cell.value or '')) for cell in column[:50])+2))
                for cell in column[1:]:
                    if isinstance(cell.value,float):cell.number_format='0.000000'


def main():
    out=HERE/'results';assert json.loads((HERE/'evaluation_status.json').read_text())['state']=='complete'
    runs=pd.read_csv(out/'per_repeat_metrics.csv');pairs=pd.read_csv(out/'paired_differences_CI.csv')
    p,m,z,a,r,tr=d.load_resource('Derm7pt','resnet50');test=m.split.eq('test').to_numpy();labels=z[test]
    counts=np.load(out/'bootstrap_draws.npz',allow_pickle=False)['counts']
    state_bank={};originals={};records=[];metrics_checked=0
    for view in VIEWS:
        data=np.load(out/f'view_{view}_all_selected_predictions.npz',allow_pickle=False)
        score=data['ranking_scores'];top=data['top_concept_index'];keys=data['variants'].tolist();keep=data['keep_concepts'];removed=data['removed_reference']
        np.testing.assert_array_equal(data['image_id'],m.loc[test,'image_id'].to_numpy(str))
        for ri,repeat in enumerate(PLAN['repeats']):
            for vi,name in enumerate(keys):
                raw=score[ri,vi];chosen=np.column_stack([np.asarray(ix)[np.where(keep[np.asarray(ix)][None,:],raw[:,ix],-np.inf).argmax(1)] for ix in p['evaluation_groups'].values()])
                np.testing.assert_array_equal(chosen,top[ri,vi]);assert np.all(keep[chosen])
                for scope in ['full_reference','retained_concept_scope']:
                    target=labels.copy()
                    if scope=='retained_concept_scope':
                        for j,members in enumerate(p['evaluation_groups'].values()):target[np.ix_(removed[:,j],members)]=np.nan
                    expected,_=audit.independent_metrics(chosen,target,p)
                    row=runs[runs.view.eq(view)&runs.scope.eq(scope)&runs['repeat'].eq(repeat)&runs.variant.eq(name)].iloc[0]
                    for metric in d.METRICS:np.testing.assert_allclose(row[metric],expected[metric],atol=1e-12,rtol=0)
                    st=independent_state(chosen,target,p);state_bank[(view,name,repeat,scope)]=st;metrics_checked+=1
                if name in ['all_rank__balanced','all_rank__preserve_C','all_rank__tendency_first','CR_response_only__fixed_control','LE_same_vocab__fixed_control']:
                    st=state_bank[(view,name,repeat,'full_reference')]
                    for j,category in enumerate(p['evaluation_groups']):
                        cc=chosen[:,j]
                        records.append(pd.DataFrame(dict(view=view,repeat=repeat,variant=name,image_id=data['image_id'],category=category,
                            top_concept=np.asarray(p['vocabulary_names'])[cc],feature_hit=st['feature'][:,j],reference_tendency=st['truth'][:,j],
                            predicted_tendency=st['pred'][:,j],reference_concept_excluded=removed[:,j])))
        print('Independent test metric reconstruction PASS',view,flush=True)
    boot_cache={};ci_checked=0
    def boot(view,name,scope):
        key=(view,name,scope)
        if key not in boot_cache:boot_cache[key]=independent_boot([state_bank[(view,name,i,scope)] for i in range(10)],counts)
        return boot_cache[key]
    for view in VIEWS:
        data=np.load(out/f'view_{view}_all_selected_predictions.npz',allow_pickle=False);removed=data['removed_reference']
        for scope in ['full_reference','retained_concept_scope']:
            original_boot={}
            for label,name in [('original_fixed_LE','LE_same_vocab__fixed_control'),('original_full_C','CR_response_only__fixed_control')]:
                states=[]
                for repeat in range(10):
                    base=state_bank[(0,name,repeat,'full_reference')]
                    st={key:value.copy() for key,value in base.items()}
                    if scope=='retained_concept_scope':st['feature'][removed]=np.nan;st['truth'][removed]=np.nan
                    states.append(st)
                original_boot[label]=independent_boot(states,counts)
            block=pairs[pairs.view.eq(view)&pairs.scope.eq(scope)]
            for (name,baseline),frame in block.groupby(['variant','baseline']):
                c=boot(view,name,scope)
                if baseline in original_boot:b=original_boot[baseline]
                else:b=boot(view,'LE_same_vocab__fixed_control' if baseline=='LE_same_vocabulary' else 'CR_response_only__fixed_control',scope)
                for _,row in frame.iterrows():
                    limits=bounds(c[row.metric]-b[row.metric])
                    for field,value in limits.items():np.testing.assert_allclose(value,row[field],atol=1e-12,rtol=0)
                    ci_checked+=1
        print('Independent paired CI reconstruction PASS',view,flush=True)
    cases=pd.concat(records,ignore_index=True);cases.to_csv(out/'primary_case_decisions.csv.gz',index=False)
    summary=pd.read_csv(out/'mean_SD.csv');coverage=pd.read_csv(out/'reference_coverage.csv')
    masks=[]
    frequency=z[tr].sum(0)
    for threshold in PLAN['thresholds']:
        for i,name in enumerate(p['vocabulary_names']):masks.append(dict(threshold=threshold,concept=name,train_positives=int(frequency[i]),retained=bool(frequency[i]>=threshold)))
    mask_table=pd.DataFrame(masks);mask_table.to_csv(out/'all_training_frequency_masks.csv',index=False)
    outcomes=[]
    for key,frame in pairs.groupby(['view','scope','variant','baseline']):
        outcomes.append(dict(zip(['view','scope','variant','baseline'],key),positive_mean_metrics=int((frame.paired_mean>1e-12).sum()),
            negative_mean_metrics=int((frame.paired_mean<-1e-12).sum()),positive_marginal_CIs=int((frame.CI95_low>0).sum()),
            positive_simultaneous4_CIs=int((frame.simultaneous4_low>0).sum())))
    outcome=pd.DataFrame(outcomes);outcome.to_csv(out/'four_metric_outcomes.csv',index=False)
    primary=summary[summary.scope.eq('full_reference')&summary.variant.isin(['all_rank__balanced','CR_response_only__fixed_control','LE_same_vocab__fixed_control'])]
    notes=[
        ('范围','Derm7pt RN50冻结诊断模型，原413/203/395划分、全部2048神经元和原signed LRP。只训练融合系数，不训练诊断网络。'),
        ('原方法改动','辅助损失是有监督训练目标的修改：原神经元响应重建+临床概念/倾向排序+到原NNLS系数的稳定项。推理仍为非负映射乘原LRP，没有额外分类器或概率校准；Methods必须说明新增目标。'),
        ('稀有度','只按原训练池413张图计数。<5和<10都只排除focal regular pigmentation(2例)；<20还排除white regression areas(13例)、focal irregular pigmentation(15例)。'),
        ('主分析','完整23概念是主分析；删稀有概念为预设独立消融，不按测试结果选择阈值。<10与<5同一拟合，不当作独立证据。'),
        ('full_reference','完整原测试病例及原参考标注全部保留。被排除的真实概念仍计入feature分母；因此这是原任务上的可比评估，不会靠删除难例抬高分数。'),
        ('retained_concept_scope','只评保留概念的附加任务：排除参考真实概念被删的病例×类别条目，所有对照同一掩膜。覆盖率单列，不能将此结果当作原完整任务的提升。'),
        ('折外训练','每个训练病例的排序特征由其未参与拟合的折模型生成；响应融合和排序损失均在训练池内完成。类别回归再用整个实际训练重采样重拟合。'),
        ('LE','固定lambda=0.001、有符号L1、无校准/非负/ReLU/新增超参搜索。原完整词表LE保留；另有各减词表下相同lambda重拟合的匹配LE。'),
        ('调参','每种词表、每次拟合都保留2类排序目标×5个非零mu和mu0。balanced为预设主策略；preserve_C和tendency_first单列所有折中。测试前锁定全部选择。'),
        ('复现','33个拟合(3种实际词表×11)，含10次原配对重采样和单列全训练池。132021个折外排序对、全部调参选择及全部测试指标/区间独立核验。'),
        ('保真度限制','临床一致率提高不自动等同于决策忠实性提高。神经元响应重建R2/MSE和非零概念数同时报告，避免掩盖辅助目标带来的权衡。'),
        ('统计限制','2000次共享图像单位配对bootstrap，条件于十个固定拟合；SD另报。simultaneous4只校正给定比较的四指标。此前测试集已被多次查看，整体仍属探索性；真实患者ID未证实。'),
        ('原始文件','原数据、权重、LRP、既往结果、论文和方法图均未修改。所有新文件在本独立目录。')]
    selections=pd.read_csv(HERE/'all_selections.csv')
    tables={'说明与限制':pd.DataFrame(notes,columns=['项目','说明']),'原完整任务主要对照':primary,
        '全部均值SD与覆盖':summary,'全部配对差值CI':pairs,'四指标改善判定':outcome,
        '频次与删除概念':mask_table,'测试参考覆盖率':coverage,'所有重复指标含重建':runs,
        '全训练池单列':runs[runs['repeat'].eq(-1)],'冻结最优参数':selections,
        '全部调参候选':pd.read_csv(HERE/'all_tuning_candidates.csv'),
        '原始对照各参考范围':pd.read_csv(out/'original_controls_on_each_reference_scope.csv'),
        '逐类别混淆矩阵':pd.read_csv(out/'per_category_confusions.csv'),
        '优化器KKT':pd.read_csv(HERE/'optimizer_KKT_summary.csv')}
    workbook(out/'Derm7pt_排序辅助损失与稀有概念消融.xlsx',tables)
    (out/'实验说明.txt').write_text('\n\n'.join(key+'：'+value for key,value in notes),encoding='utf-8')
    d.check_hashes(HERE/'tuning_lock.json');d.check_hashes(HERE/'evaluation_lock.json')
    (HERE/'final_verification.json').write_text(json.dumps(dict(status='PASS',independent_test_metric_rows=metrics_checked,
        independent_metric_CIs=ci_checked,primary_case_decision_rows=len(cases),full_reference_denominators_unchanged=True,
        rare_threshold_not_test_selected=True,source_locks_unchanged=True),indent=2))
    files=[HERE/'verify_report.py',HERE/'final_verification.json',*out.glob('*.csv'),*out.glob('*.xlsx'),*out.glob('*.txt')]
    (HERE/'delivery_sha256.json').write_text(json.dumps({str(path):d.sha(path) for path in files},indent=2))
    print('ALL RANK/RARE VERIFICATION AND REPORT COMPLETE',metrics_checked,ci_checked,len(cases),flush=True)


if __name__=='__main__':main()
