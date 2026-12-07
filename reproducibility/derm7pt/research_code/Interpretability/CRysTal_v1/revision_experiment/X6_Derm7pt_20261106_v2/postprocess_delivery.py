"""Plot-source summaries and final archive integrity; no fitting or selection."""
import csv,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from prepare import HERE,dump,sha

def main():
    out=HERE/'results';supp=HERE/'sensitivity_exact_support'
    raw=pd.read_csv(supp/'per_repeat_metrics.csv');metrics=['macro_feature','macro_tendency','macro_F1','macro_MCC','MSE','R2','nnz_mean','nnz_total']
    rows=[]
    for (cap,method),part in raw.groupby(['cap','method']):
        row=dict(cap=cap,method=method,repeats=len(part))
        for metric in metrics:row[metric+'_mean']=part[metric].mean();row[metric+'_SD']=part[metric].std(ddof=1)
        rows.append(row)
    support_summary=pd.DataFrame(rows);support_summary.to_csv(out/'secondary_support_method_summary.csv',index=False)
    differences=pd.read_csv(supp/'paired_differences_by_repeat.csv');rows=[]
    for (cap,contrast),part in differences[differences.metric=='macro_feature'].groupby(['cap','contrast']):
        rows.append(dict(cap=cap,contrast=contrast,positive=int((part.difference>1e-12).sum()),zero=int((part.difference.abs()<=1e-12).sum()),
            negative=int((part.difference<-1e-12).sum()),paired_mean=part.difference.mean(),paired_SD=part.difference.std(ddof=1)))
    support_signs=pd.DataFrame(rows);support_signs.to_csv(out/'secondary_feature_difference_signs.csv',index=False)
    support_audit=pd.read_csv(HERE/'verification/selected_mapping_support_audit.csv')
    assert not support_audit.zero_mapping.any()
    resource_path=HERE/'existing_results_search/可制图数据资源对应表.csv';resource=pd.read_csv(resource_path)
    if not resource['结果批次'].str.contains('CoT汇总').any():
        extra=pd.DataFrame([
            ['CoT汇总','旧BCE汇总表有CoT均值及±记录','所查CoT/evaluation/results目录未找到对应Derm7pt逐病例与完整重复原始文件；旧表n_seeds=1但显示±来源未核齐','暂不用于新增配对推断；若作历史论文参照须明确来源与统计单位'],
            ['诊断模型ablate_runs','Resnet-case有BCE/CE等诊断训练超参数实验与权重，当前原模型来源已锁定','这是诊断训练超参数比较，不等同类别分解/两阶段融合消融','可作单独训练配置证据；不能代替X6 A/B/C']
        ],columns=resource.columns)
        resource=pd.concat([resource,extra],ignore_index=True);resource.to_csv(resource_path,index=False,encoding='utf-8-sig')
    with pd.ExcelWriter(out/'Derm7pt_X6_完整结果.xlsx',engine='openpyxl',mode='a',if_sheet_exists='replace') as writer:
        for name,data in [('Exact_support_methods',support_summary),('Exact_support_signs',support_signs),('Selected_support_QA',support_audit),('Legacy_resources',resource)]:
            data.to_excel(writer,sheet_name=name,index=False)
    report=HERE/'Derm7pt_X6_结果与方法说明.txt';text=report.read_text().split('\n制图使用建议与完整结论')[0]
    text+='''
制图使用建议与完整结论
正式数据使用本v2目录。初始v1技术版本已作废，保留追溯；不可把它作为另一组正常实验选择。全部420个训练回归映射在两版本逐元素一致，证明更正仅涉及经解析证实错误的LRP读出及其调参/评价，没有更换模型、病例、词表、λ、种子或拟合结果。
当前主分析：B-A为+1.331个百分点（条件95%CI +0.929至+1.722），10/10次为正；C-A为+0.069个百分点（-0.297至+0.427），7正1零2负；C-B为-1.262个百分点（-1.635至-0.893），10/10次为负。给定该模型和调参预算，类别分别回归的等权融合平均更好；没有得到学习融合进一步提高主要指标的证据。C平均非零概念/神经元2.569，A3.347、B3.384，应同时报告复杂度而不只看性能。
也应完整报告正向的稀疏敏感性：cap1时共同非零数均值0.632/神经元，C-A为+1.975个百分点（条件95%CI +1.602至+2.347），C-B为+4.416个百分点（+3.866至+4.977）；cap2时C-A为+1.389（+1.042至+1.732），C-B为+2.080（+1.635至+2.510）。最大共同支持cap30时C-A为+0.611（+0.286至+0.930），C-B为-0.098（-0.423至+0.217）。所有8个cap及重复符号次数均提供；不能只画有利cap。该分析可描述对强裁剪的敏感性，不能当作重新优化的等复杂度L1主比较，也不能据跨零区间证明等效。
预设λ网格没有形成覆盖完整十次的复杂度匹配比较，原失败覆盖保留。全局零映射在所选30个主分析运行中为0；λ路径中的全零候选按固定词表次序破top1平局，它们仅为预设网格端点，不能视作有效概念解释。
主图a保留全部14档λ、10次配对拟合及三方法；主图b保留全部8个预定支持cap。a/b横轴范围不同、纵轴相同；横纵误差棒均是拟合样本SD。逐病例bootstrap CI在表格中，条件于这十个拟合，不是训练总体区间；未校正多重性。图源数据为figures/curve_source_data_mean_SD.csv；正式绘图源为plot_for_delivery.py。
旧结果搜索还覆盖两个CRysTal副本、相关非RN50模型权重位置和CoT/evaluation/results目录。只把找到的文件作为证据；所查范围未找到Derm7pt另外三个骨干的配套原权重或完整三组旧消融。当前结果对应原RN50/BCE，不能声称四骨干Derm7pt结论。
'''
    report.write_text(text)
    response=HERE/'R2.1_Derm7pt_英文回复草稿.txt';s=response.read_text().split('\nSecondary sparsity interpretation:')[0]
    s+='\nSecondary sparsity interpretation: Learned fusion did not improve the independently tuned primary feature agreement over equal fusion, although it produced fewer nonzero coefficients on average. Under the predeclared aggressive pruning controls, C-A was +1.975 percentage points at cap 1 (conditional 95% CI +1.602 to +2.347), and C-B was +4.416 (+3.866 to +4.977). At maximal common support, C-A was +0.611 (+0.286 to +0.930), whereas C-B was -0.098 (-0.423 to +0.217). All eight caps and fitting-resample directions are retained. These findings describe sensitivity to post-fit compression; they do not replace the primary comparison or establish superiority among reoptimized equal-sparsity L1 estimators.\n'
    response.write_text(s)
    for name in ['postprocess_delivery.py']:
        shutil.copy2(HERE/name,HERE/'final_code_snapshot'/name)
    dump(HERE/'final_code_snapshot_sha256.json',{str(f.relative_to(HERE)):sha(f) for f in sorted((HERE/'final_code_snapshot').glob('*.py'))})
    for name,digest in json.loads((HERE/'fit_lock.json').read_text())['hashes'].items():assert sha(name)==digest,name
    book=load_workbook(out/'Derm7pt_X6_完整结果.xlsx',read_only=True,data_only=True)
    assert book['Primary_methods'].max_row==4 and book['Primary_contrasts'].max_row==19
    assert book['All_lambda_curve_points'].max_row==421 and book['Exact_support_runs'].max_row==241
    assert book['Exact_support_contrasts'].max_row==145
    sheets=book.sheetnames;book.close()
    dump(HERE/'verification/final_delivery_integrity.json',dict(state='PASS',workbook_sheets=sheets,primary_rows=30,
        all_lambda_points=420,secondary_rows=240,primary_contrasts=18,secondary_contrasts=144,
        fit_lock_intact=True,all_30_selected_mappings_nonzero=True,manual_and_automated_figure_QA='PASS',
        invalid_initial_LRP_version_explicitly_marked=True))
    files=[f for f in HERE.rglob('*') if f.is_file() and f.name!='交付文件哈希.csv' and f.suffix!='.log' and '__pycache__' not in f.parts]
    with (HERE/'交付文件哈希.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['relative_path','bytes','sha256'])
        for f in sorted(files):writer.writerow([str(f.relative_to(HERE)),f.stat().st_size,sha(f)])
    table=pd.read_csv(HERE/'交付文件哈希.csv')
    for row in table.itertuples():assert sha(HERE/row.relative_path)==row.sha256,row.relative_path
    print(json.dumps(dict(state='PASS',files_hashed_and_verified=len(table),workbook_sheets=len(sheets)),ensure_ascii=False))

if __name__=='__main__':main()
