"""Assemble complete X6 results, including the pre-test B-A addendum."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment,Font,PatternFill
from prepare import HERE,dump,sha

METRICS=['macro_feature','macro_tendency','macro_F1','macro_MCC','MSE','R2']
DISPLAY={'resnet50':'ResNet-50','efficientnet_b0':'EfficientNet-B0','vgg19_bn':'VGG19-BN','vit_b':'ViT-B'}

def meaning(low,high,higher=True):
    if not np.isfinite([low,high]).all():return '区间不可估计'
    if higher:
        if low>0:return '逐项区间支持正向差异'
        if high<0:return '逐项区间支持负向差异'
    else:
        if high<0:return '逐项区间支持较低MSE'
        if low>0:return '逐项区间支持较高MSE'
    return '区间触及或包含0，未得到明确差异证据；不能据此声称等效'

def main():
    p=json.loads((HERE/'protocol.json').read_text());out=HERE/'results'
    runs=pd.read_csv(out/'per_repeat_metrics.csv');contrasts=pd.read_csv(out/'paired_CminusA_CminusB.csv')
    selections=pd.read_csv(HERE/'selections.csv');curve=pd.read_csv(out/'performance_complexity_all_trials.csv')
    primary=runs[runs.setting=='primary'];expected=len(p['architectures'])*10*3
    if len(primary)!=expected or primary.duplicated(['architecture','repeat','method']).any():raise ValueError('Incomplete primary paired runs')
    if len(curve)!=len(p['architectures'])*10*3*len(p['lambda_grid']):raise ValueError('Incomplete prespecified curve grid')
    # B-A was specified before any test scoring. Paired draw IDs are shared,
    # so subtracting the two C contrasts yields the exact B-A draw effects.
    extra=[];max_identity_error=0.
    for arch in p['architectures']:
        dest=out/arch
        ca=np.load(dest/'primary_CminusA_bootstrap.npz')['paired_differences']
        cb=np.load(dest/'primary_CminusB_bootstrap.npz')['paired_differences']
        if ca.shape!=cb.shape or ca.shape!=(2000,10,6):raise ValueError('Unexpected paired draw shape')
        ba=ca-cb;np.savez_compressed(dest/'primary_BminusA_bootstrap.npz',paired_differences=ba)
        for j,metric in enumerate(METRICS):
            tab=primary[primary.architecture==arch].pivot(index='repeat',columns='method',values=metric).sort_index()
            diff=(tab.B-tab.A).to_numpy();identity=(tab.C-tab.A)-(tab.C-tab.B)
            max_identity_error=max(max_identity_error,float(np.max(np.abs(diff-identity))))
            values=ba[:,:,j].mean(1);valid=np.isfinite(values)
            ci=np.quantile(values[valid],[.025,.975]) if valid.mean()>=.95 else [np.nan,np.nan]
            extra.append(dict(architecture=arch,setting='primary',contrast='B-A',status='computed',paired_repeats=10,metric=metric,
                paired_mean=float(diff.mean()),paired_SD=float(diff.std(ddof=1)),ci95_low=ci[0],ci95_high=ci[1],valid_draws=int(valid.sum()),draws=2000,
                scope='shared_test_image_as_patient_draws_conditional_on_ten_fits',multiplicity_adjusted=False))
    contrasts=pd.concat([contrasts,pd.DataFrame(extra)],ignore_index=True)
    contrasts['observation_unit']='image-as-patient under author assumption'
    contrasts.to_csv(out/'all_paired_contrasts_including_BminusA.csv',index=False)
    primary_contrasts=contrasts[(contrasts.setting=='primary')&(contrasts.status=='computed')].copy()
    primary_contrasts['interpretation_cn']=[meaning(a,b,m!='MSE') for a,b,m in zip(primary_contrasts.ci95_low,primary_contrasts.ci95_high,primary_contrasts.metric)]
    primary_contrasts.to_csv(out/'primary_contrasts.csv',index=False)
    rows=[]
    for arch in p['architectures']:
        for method in ['A','B','C']:
            frame=primary[(primary.architecture==arch)&(primary.method==method)]
            row=dict(architecture=arch,method=method,repeats=len(frame))
            for metric in METRICS+['macro_feature_all_groups','nnz_mean','nnz_total']:
                row[metric+'_mean']=float(frame[metric].mean());row[metric+'_SD']=float(frame[metric].std(ddof=1))
            rows.append(row)
    summary=pd.DataFrame(rows);summary.to_csv(out/'primary_method_summary.csv',index=False)
    comp=[]
    for arch in p['architectures']:
        for target in p['complexity_targets']:
            setting='complexity_'+str(target)
            for method in ['A','B','C']:
                s=selections[(selections.architecture==arch)&(selections.setting==setting)&(selections.method==method)]
                ok=s[s.status=='selected']
                comp.append(dict(architecture=arch,target=target,method=method,matched_repeats=len(ok),total_repeats=10,
                    actual_nnz_mean=ok.nnz_mean.mean(),actual_nnz_min=ok.nnz_mean.min(),actual_nnz_max=ok.nnz_mean.max(),
                    tolerance=max(p['complexity_tolerance_absolute'],p['complexity_tolerance_relative']*target)))
    complexity=pd.DataFrame(comp);complexity.to_csv(out/'complexity_match_coverage.csv',index=False)
    categories=[]
    for row in selections[(selections.setting=='primary')&(selections.status=='selected')].itertuples():
        file=out/row.architecture/(row.method+'_repeat'+str(row.repeat)+'_trial'+str(int(row.trial))+'_decisions.csv.gz')
        d=pd.read_csv(file)
        for cat,part in d.groupby('category'):
            categories.append(dict(architecture=row.architecture,method=row.method,repeat=row.repeat,category=cat,
                evaluable_cases=int(part.feature_hit.notna().sum()),feature_agreement=part.feature_hit.mean()))
    categories=pd.DataFrame(categories);categories.to_csv(out/'primary_category_agreement_by_repeat.csv',index=False)
    with pd.ExcelWriter(out/'X6_完整结果.xlsx',engine='openpyxl') as writer:
        tables={'Primary_methods':summary,'Primary_contrasts':primary_contrasts,'All_contrasts':contrasts,'Per_repeat':runs,
            'Complexity_coverage':complexity,'Tuning_selections':selections,'Curve_points':curve,'Category_details':categories,
            'Sample_sizes':pd.read_csv(out/'sample_sizes_by_category.csv'),'Known_duplicates':pd.read_csv(HERE/'inputs/cross_split_duplicate_summary.csv')}
        for name,table in tables.items():table.to_excel(writer,sheet_name=name,index=False)
        for sheet in writer.book:
            sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
            for cell in sheet[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='244A64')
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width=23
                for cell in column:cell.alignment=Alignment(vertical='top',wrap_text=True)
    text=['X6 / R2.1：原划分、一图一患者假设下的A/B/C消融结果\n\n',
        '作者指示：按照之前的数据划分，按照一个图一个病人划分。原train2340/tune293/test297保持不变；22张训练图像缺整条概念记录，三组共同用2318张标注完整训练图像拟合。固定测试297张均生成解释，未知参考标注不补零，仅不进入对应指标分母。\n',
        '分析单位为作者假定的图像患者单位，未独立验证真实患者身份。train-tune与train-test各6对相同字节图像按原划分保留。区间不构成患者独立或原分类器未接触测试资料的证据。\n\n',
        'A：全部30概念联合非负L1回归；B：类别分别回归、等权平均融合；C：类别回归后以训练池内5折折外预测学习非负融合，再在全部采样训练池重拟合类别回归。\n',
        '每组每次同14个lambda、相同损失归一化/截距/预处理并独立调参；C类别与融合共享lambda。折外融合没有使用独立调参集或测试集拟合。四原诊断模型、层、神经元、LRP和病例读出均固定。\n',
        '主指标等权平均六类BI-RADS feature agreement；30词全部拟合，含composition的七类分数另报。每骨干10次配对训练病例重采样；均值/样本SD描述解释拟合样本变异，不是10次独立骨干训练。\n',
        '差值CI来自2000次配对测试图像患者单位bootstrap，同一测试抽样同时用于所有方法、骨干和十次拟合。CI条件于这些固定拟合，为未作多重性校正的逐项95%百分位区间。神经元重建R2/MSE也用相同抽样；MSE越低越好，其他主要性能越高越好。\n\n']
    for arch in p['architectures']:
        text.append(DISPLAY[arch]+('（预先指定主要分析）' if arch=='resnet50' else '（次要架构分析）')+'\n')
        for method in ['A','B','C']:
            row=summary[(summary.architecture==arch)&(summary.method==method)].iloc[0]
            text.append(f"{method}：macro feature={row.macro_feature_mean:.6f} ± {row.macro_feature_SD:.6f}；倾向={row.macro_tendency_mean:.6f}；F1={row.macro_F1_mean:.6f}；MCC={row.macro_MCC_mean:.6f}；R2={row.R2_mean:.6f}；MSE={row.MSE_mean:.6g}；非零概念/神经元={row.nnz_mean_mean:.3f} ± {row.nnz_mean_SD:.3f}。\n")
        for contrast in ['C-A','C-B','B-A']:
            row=primary_contrasts[(primary_contrasts.architecture==arch)&(primary_contrasts.contrast==contrast)&(primary_contrasts.metric=='macro_feature')].iloc[0]
            text.append(f"{contrast}：{row.paired_mean*100:+.3f}个百分点；配对SD={row.paired_SD*100:.3f}个百分点；95%CI [{row.ci95_low*100:+.3f}, {row.ci95_high*100:+.3f}]；{row.interpretation_cn}。\n")
        text.append('\n')
    text.append('相近复杂度：目标1/2/4/8/12/16/24/30概念每神经元，容差max(.25,目标×5%)。只在预设lambda候选内按训练复杂度匹配，再按调参指标选择；没有候选则报告不可用，不插值或拓宽容差。不足完整10个配对重复的条件不输出主CI。所有成功/失败覆盖见complexity_match_coverage.csv和完整All_contrasts。\n')
    complete=contrasts[(contrasts.setting!='primary')&(contrasts.status=='computed')&(contrasts.metric=='macro_feature')]
    text.append('完整10次配对、可估计的相近复杂度macro feature比较数：'+str(len(complete))+'。\n')
    for row in complete.itertuples():text.append(f"{DISPLAY[row.architecture]} / {row.setting} / {row.contrast}：差值{row.paired_mean*100:+.3f}个百分点，95%CI [{row.ci95_low*100:+.3f}, {row.ci95_high*100:+.3f}]。\n")
    text.append('\n性能—复杂度曲线保留全部预设lambda和全部10次拟合；粗线/点为均值，横/纵误差棒为样本SD，细线为各次拟合。该图不代表按测试集选取的最优前沿。\n')
    text.append('解释范围：本实验量化固定模型、给定数据/词表及预定调参预算下的映射设计贡献，不证明因果推理机制或跨独立诊断训练种子的稳健性。相同图像跨集合与患者假设限制必须随结果报告。所有负向、跨零和不可匹配结果均保留。\n')
    (HERE/'X6_结果与方法说明.txt').write_text(''.join(text))
    dump(out/'delivery_verification.json',dict(primary_rows=len(primary),curve_rows=len(curve),primary_contrast_rows=len(primary_contrasts),
        B_A_identity_max_abs_error=max_identity_error,all_four_architectures=list(p['architectures']),case_resamples=10,bootstrap_draws=2000,
        all_results_retained=True,observation_unit=p['observation_unit'],patient_identity_verified=False))
    print(summary[['architecture','method','macro_feature_mean','macro_feature_SD','nnz_mean_mean']].to_string(index=False))

if __name__=='__main__':main()
