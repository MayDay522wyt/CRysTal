"""Summaries of all new Derm7pt A/B/C runs; never select on test effects."""
import json
import numpy as np
import pandas as pd
from prepare import HERE,dump

METRICS=['macro_feature','macro_tendency','macro_F1','macro_MCC','MSE','R2']

def main():
    out=HERE/'results';p=json.loads((HERE/'protocol.json').read_text())
    runs=pd.read_csv(out/'per_repeat_metrics.csv');primary=runs[runs.setting=='primary']
    assert len(primary)==30 and not primary.duplicated(['method','repeat']).any()
    contrasts=pd.read_csv(out/'paired_CminusA_CminusB.csv');extra=[];signs=[];differences=[]
    arch='resnet50';dest=out/arch
    ca=np.load(dest/'primary_CminusA_bootstrap.npz')['paired_differences']
    cb=np.load(dest/'primary_CminusB_bootstrap.npz')['paired_differences']
    assert ca.shape==cb.shape==(2000,10,6)
    np.savez_compressed(dest/'primary_BminusA_bootstrap.npz',paired_differences=ca-cb)
    for contrast in ['C-A','C-B','B-A']:
        for j,metric in enumerate(METRICS):
            table=primary.pivot(index='repeat',columns='method',values=metric).sort_index()
            diff=table[contrast[0]]-table[contrast[-1]]
            for repeat,value in diff.items():differences.append(dict(architecture=arch,contrast=contrast,metric=metric,repeat=repeat,difference=value))
            if metric=='macro_feature':signs.append(dict(architecture=arch,contrast=contrast,positive=int((diff>1e-12).sum()),zero=int((diff.abs()<=1e-12).sum()),negative=int((diff<-1e-12).sum()),mean=diff.mean(),SD=diff.std(ddof=1)))
            if contrast=='B-A':
                x=(ca-cb)[:,:,j].mean(1);valid=np.isfinite(x);ci=np.quantile(x[valid],[.025,.975])
                extra.append(dict(architecture=arch,setting='primary',contrast=contrast,status='computed',paired_repeats=10,metric=metric,
                    paired_mean=diff.mean(),paired_SD=diff.std(ddof=1),ci95_low=ci[0],ci95_high=ci[1],valid_draws=int(valid.sum()),draws=2000,
                    scope='test_image_as_patient_bootstrap_conditional_on_ten_fixed_fits',multiplicity_adjusted=False))
    contrasts=pd.concat([contrasts,pd.DataFrame(extra)],ignore_index=True)
    contrasts.to_csv(out/'all_paired_contrasts.csv',index=False)
    primary_effects=contrasts[contrasts.setting=='primary'].copy();primary_effects.to_csv(out/'primary_contrasts.csv',index=False)
    pd.DataFrame(signs).to_csv(out/'primary_difference_signs_across_resamples.csv',index=False)
    pd.DataFrame(differences).to_csv(out/'primary_paired_differences_by_repeat.csv',index=False)
    rows=[]
    for method,part in primary.groupby('method'):
        row=dict(architecture=arch,method=method,repeats=len(part))
        for metric in METRICS+['nnz_mean','nnz_total']:
            row[metric+'_mean']=part[metric].mean();row[metric+'_SD']=part[metric].std(ddof=1)
        rows.append(row)
    summary=pd.DataFrame(rows);summary.to_csv(out/'primary_method_summary.csv',index=False)
    selected=pd.read_csv(HERE/'selections.csv');coverage=[]
    for target in p['complexity_targets']:
        for method in ['A','B','C']:
            frame=selected[(selected.method==method)&(selected.setting=='complexity_'+str(target))]
            good=frame[frame.status=='selected']
            coverage.append(dict(target=target,method=method,matched_repeats=len(good),total_repeats=10,
                actual_nnz_mean=good.nnz_mean.mean(),tolerance=max(.25,.05*target)))
    pd.DataFrame(coverage).to_csv(out/'complexity_match_coverage.csv',index=False)
    support=HERE/'sensitivity_exact_support';supp_runs=pd.read_csv(support/'per_repeat_metrics.csv');supp_effects=pd.read_csv(support/'paired_contrasts.csv')
    tables={'Primary_methods':summary,'Primary_contrasts':primary_effects,'Primary_signs':pd.DataFrame(signs),
        'Paired_repeat_differences':pd.DataFrame(differences),'All_grid_contrasts':contrasts,'All_run_metrics':runs,
        'All_lambda_curve_points':pd.read_csv(out/'performance_complexity_all_trials.csv'),
        'Tuning_selections':selected,'Grid_match_coverage':pd.DataFrame(coverage),
        'Exact_support_runs':supp_runs,'Exact_support_contrasts':supp_effects,
        'Exact_support_checks':pd.read_csv(support/'exact_support_checks.csv'),
        'Category_denominators':pd.read_csv(out/'sample_sizes_by_category.csv'),
        'Legacy_resources':pd.read_csv(HERE/'existing_results_search/可制图数据资源对应表.csv')}
    notes=pd.DataFrame([
        ['Scope','Original Derm7pt RN50/BCE only. Other breast-model weights are not Derm7pt models.'],
        ['Split','Historical case_num lookup retained: 413/203/395; 670 assignments differ from official row-index split.'],
        ['Vocabulary','Fixed original 23 project concepts, all seven categories; no method-dependent reference filtering.'],
        ['Unit','One dermoscopic image per assumed patient, per author instruction; real patient identity unverified.'],
        ['Test awareness','Historical test results were already known; all NEW A/B/C selections locked before NEW mapping-derived test scoring.'],
        ['Uncertainty','2000 paired test-image-unit draws; conditional on ten fixed fitting resamples; unadjusted pointwise CIs.'],
        ['Exact support','Secondary training-weight pruning planned before new fitting/scoring; not reoptimized L1; all eight caps retained.'],
        ['Historical comparisons','Old hier-vs-LE activation results and new LRP regression protocol are not pooled.']
    ],columns=['Item','Note']);tables['Analysis_notes']=notes
    with pd.ExcelWriter(out/'Derm7pt_X6_完整结果.xlsx',engine='openpyxl') as writer:
        for name,frame in tables.items():frame.to_excel(writer,sheet_name=name,index=False)
        for sheet in writer.book:
            sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
    text=['Derm7pt / X6 / R2.1 完整消融结果与方法',
        '原RN50/BCE冻结；目标层base.layer4（原layer4），全部2048神经元；同一1011图像池、23概念、7类及LRP。仅改变映射。',
        'A为全部概念联合非负L1；B为类别回归后等权平均；C为训练池内5折OOF非负融合，再全训练池重拟合。三组同14个预设lambda与预算、预处理/截距/损失规则，各自独立在原valid上选优；B/C类别共享lambda，C融合也用同lambda。',
        '10次训练图像患者单位配对重采样；原train413、tune203、test395不变。原23词每类恰好一个观测状态；本次三组共同保留全部概念列，每类测试分母395，无方法依赖参考过滤。',
        '分析单位采用作者一图一患者假设，真实患者身份未验证。本次未发现字节相同跨集合图像。旧case_num索引与官方metadata行索引有670例划分不同，本次按作者指示沿用旧划分，不重写原始文件。',
        'BCE单logit z表示成[-z/2,z/2]后取预测类logit做LRP，保持sigmoid概率与诊断预测不变；所有组共用同一LRP缓存。区别于旧activation/prod协议，不能把差别都归因于映射或直接拼接旧成绩。',
        '历史测试结果此前已被查看；本次全部NEW A/B/C调参选择锁定后才计算NEW映射测试性能，不能声称该测试集从未被使用或完全独立外部验证。',
        '主指标七类别feature命中等权macro；倾向、F1、MCC按七类分别计算再macro。原生无...描述符是观测状态；沿用项目提供的良恶性倾向映射，非新增临床诊断主张。',
        '差值区间使用2000次共同测试图像单位bootstrap，条件于固定十次拟合，未校正多重性；不包含训练总体不确定性，配对SD与符号次数单列。',
        '',summary.to_string(index=False),'',primary_effects.to_string(index=False),'',pd.DataFrame(signs).to_string(index=False),
        '', '相近复杂度：原lambda网格按预设目标/容差匹配，所有失败和不完整重复均报告，不拓宽容差。另有本次新评分前预先声明的逐神经元精确支持裁剪敏感性：q=min(cap,A/B/C原支持数)，按各自训练系数top-q保留，只在加权训练池重设响应截距，不重优化L1。所有8个cap均保留，cap30为最大共同可用支持；不能取代主比较。',
        '', '最大共同支持cap30：',supp_effects[(supp_effects.cap==30)&(supp_effects.metric=='macro_feature')].to_string(index=False),
        '', '制图搜索：existing_results_search含全部候选文件、逐历史profile实际集合核查和资源对应表；历史值、旧错表及不同分母的限制独立保存，不按正向提升或显著性选批次。',
        '配置、输入/拟合锁、全部14lambda逐病例分数、逐神经元权重/重建、每次采样与折号、主/辅助指标和原始bootstrap数组均归档。未训练新的诊断骨干，未修改原始图像、标签、划分或原模型。']
    (HERE/'Derm7pt_X6_结果与方法说明.txt').write_text('\n'.join(text)+'\n')
    dump(out/'delivery_verification.json',dict(state='tables_complete',primary_runs=len(primary),all_lambda_points=420,
        primary_contrast_rows=len(primary_effects),support_runs=len(supp_runs),support_contrast_rows=len(supp_effects),all_results_retained=True))
    print(summary.to_string(index=False));print(primary_effects[primary_effects.metric=='macro_feature'].to_string(index=False))

if __name__=='__main__':main()
