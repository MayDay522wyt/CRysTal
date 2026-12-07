"""Final packaging after independent numerical and rendered QA."""
import csv,json,shutil
from datetime import datetime
from pathlib import Path
import pandas as pd
from prepare import HERE,dump,sha

def main():
    for name in ['independent_final_verification','independent_supplement_verification']:
        assert json.loads((HERE/'verification'/(name+'.json')).read_text())['state']=='PASS'
    assert json.loads((HERE/'verification/all_case_LRP_head_analytic_check.json').read_text())['state']=='PASS'
    assert json.loads((HERE/'figures/manual_panel_review.json').read_text())['state']=='PASS'
    for name,digest in json.loads((HERE/'fit_lock.json').read_text())['hashes'].items():assert sha(name)==digest,name
    out=HERE/'results';summary=pd.read_csv(out/'primary_method_summary.csv')
    effects=pd.read_csv(out/'primary_contrasts.csv');signs=pd.read_csv(out/'primary_difference_signs_across_resamples.csv')
    support=pd.read_csv(HERE/'sensitivity_exact_support/paired_contrasts.csv')
    current=summary.set_index('method');feature=effects[effects.metric=='macro_feature'].set_index('contrast')
    text=['\n最终核查与结论',
        '本次结果只针对原Derm7pt RN50/BCE、旧划分和原23词七类别；未找到其他三个Derm7pt骨干的配套原模型，不用乳腺模型代替。',
        'A/B/C七类别feature测试均值±样本SD：'+'；'.join(f'{m}={current.loc[m,"macro_feature_mean"]:.6f} ± {current.loc[m,"macro_feature_SD"]:.6f}' for m in ['A','B','C'])]
    for contrast in ['C-A','C-B','B-A']:
        r=feature.loc[contrast];s=signs[signs.contrast==contrast].iloc[0]
        text.append(f'{contrast}：{r.paired_mean*100:+.3f}个百分点，配对SD={r.paired_SD*100:.3f}个百分点；条件95%CI [{r.ci95_low*100:+.3f}, {r.ci95_high*100:+.3f}]；10次中正/零/负={s.positive}/{s.zero}/{s.negative}。')
    text += ['这些是固定十次解释拟合的平均测试效应，不是十个独立诊断模型训练，不推断所有骨干、患者群体或训练种子总体均获益。辅助指标、全部lambda曲线、失败匹配条件、所有cap下的反向/跨零结果均保留。',
        '数值修复在新测试评分前完成：保留第一次lambda1e-6未通过KKT的技术尝试；同一目标、tol1e-7与lambda/病例/种子不变，使用坐标下降加确定性活跃集抛光，随后重新执行全部预设运行。独立sklearn目标函数核对和12项测试通过。',
        'LRP技术更正：初始v1适配用未附相关性规则的标量负号/拼接，良性预测的末层相关性与解析有符号贡献反向（cos=-1），整批标为INVALID并保留，不能用于科学图表。v2改成显式两输出Linear头，保持同一数学logits和诊断概率；先验证两预测类别，再对全部1011缓存逐例核对解析相关性。原λ、病例、词表、层和种子不变，全预算重新执行。更正由解析实现错误触发；v1已查看的失效分数不用于选择v2配置或筛选数据。',
        '原始BCE分类概率的等价表达为softmax([-z/2,z/2])[:,1]=sigmoid(z)。冻结状态哈希未变化。与旧预测导出存在最大0.005569概率差、验证AUC0.852941与0.853050的微小差异，旧导出的精确内核/数值选项未确认；不能称为历史预测逐bit复现。此差异没有用于改权重或挑选模型，三组共用本次同一缓存。',
        '历史制图检索共记录356个候选文件、154个profile（实际数量以search_verification.json为准）；旧val目录中的CR有6个profile实际属于训练集，CD与bioCD也用了训练集。种子与参考词列不齐的旧输出不直接拼成公平验证/测试柱形图。',
        '图a使用全部14个lambda×10次×3方法=420个结果；图b使用全部8个cap×10次×3方法=240个结果。点及横纵误差棒为拟合均值/样本SD，细线为每次拟合，未按测试值删点或选择最优前沿。',
        '独立验证通过：主分析30条方法×重复结果逐项复算，抽取原始bootstrap重复验证及全部CI分位数核对；补充240个映射/分数文件、逐神经元相等非零数、训练截距及指标独立复算。详见verification目录。',
        '图源、对齐、PDF字号、碰撞与逐面板目视检查均完成；最小渲染文字7pt，图形QA记录与源数据一并归档。']
    # Exact audited counts, not constants inferred from file naming.
    search=json.loads((HERE/'existing_results_search/search_verification.json').read_text())
    text=[line.replace('154个profile',str(search['historical_profiles_checked'])+'个profile') for line in text]
    report=HERE/'Derm7pt_X6_结果与方法说明.txt'
    report.write_text(report.read_text().split('\n最终核查与结论')[0]+'\n'.join(text)+'\n')
    response=['Draft response to R2.1 — additional Derm7pt ablation',
        'We performed a controlled A/B/C comparison on the fixed historical Derm7pt ResNet-50/BCE model. A jointly regresses all 23 project concepts with nonnegative L1; B performs the same category-specific regressions with equal-average fusion; C learns nonnegative fusion exclusively from five-fold out-of-fold predictions within each resampled training pool and then refits the category regressions on that pool. All groups share cases, vocabulary, layer, neurons, cached LRP and readout. The original 413/203/395 split is retained. Fourteen shared lambda values are independently tuned for each method; ten paired training-image resamples and 2000 shared paired test-image bootstrap draws are retained without selecting favorable runs.']
    for m in ['A','B','C']:
        r=current.loc[m];response.append(f'{m}: test seven-category macro feature agreement {r.macro_feature_mean:.6f} (sample SD {r.macro_feature_SD:.6f}).')
    for contrast in ['C-A','C-B','B-A']:
        r=feature.loc[contrast];s=signs[signs.contrast==contrast].iloc[0]
        response.append(f'{contrast}: {r.paired_mean*100:+.3f} percentage points, paired SD {r.paired_SD*100:.3f}; pointwise conditional 95% CI {r.ci95_low*100:+.3f} to {r.ci95_high*100:+.3f}; positive/zero/negative across ten fits {s.positive}/{s.zero}/{s.negative}.')
    response += ['Intervals condition on the ten fixed explanation fits and do not include population-level training variation or multiplicity adjustment. All auxiliary metrics and support budgets are supplied. Exact support pruning was predeclared for this new run as a secondary training-weight-only sensitivity; it is not a newly optimized L1 estimator and does not replace primary results.',
        'One image is treated as one patient by author instruction; true patient identity is unverified. The preserved legacy case_num split differs from official metadata-row indexing for 670 cases. Historical test results were already known before this new protocol; new A/B/C tuning choices were locked before new mapping-derived scoring. This is a controlled new analysis rather than numerical reproduction of the historical activation-based pipeline. The original project concept encoding and tendency mapping are retained and are not redefined as validated clinical scoring rules.',
        'This supplementary dataset analysis concerns the available original RN50/BCE checkpoint. It does not establish four-backbone robustness on Derm7pt. Final manuscript/table/figure references should be inserted after author review.']
    (HERE/'R2.1_Derm7pt_英文回复草稿.txt').write_text('\n\n'.join(response)+'\n')
    snap=HERE/'final_code_snapshot';snap.mkdir(exist_ok=True)
    for file in HERE.glob('*.py'):shutil.copy2(file,snap/file.name)
    dump(HERE/'final_code_snapshot_sha256.json',{str(f.relative_to(HERE)):sha(f) for f in sorted(snap.glob('*.py'))})
    contract=json.loads((HERE/'figure_contract.json').read_text());contract.update(data_ready=True,
        conclusion='All measured paired effects reported; conclusions limited to the frozen original RN50/BCE and preserved legacy split.',QA='PASS')
    dump(HERE/'figure_contract.json',contract)
    dump(HERE/'status.json',dict(state='complete_under_author_original_split_image_unit_assumption',completed_at=datetime.now().astimezone().isoformat(),
        dataset='Derm7pt',architecture='original ResNet50/BCE',primary_method_repeat_rows=30,all_lambda_points=420,
        secondary_support_rows=240,test_bootstrap_draws=2000,training_resamples=10,
        diagnostic_models_trained=False,original_data_modified=False,real_patient_identity_verified=False,
        historical_results_search_complete=True,independent_numerical_verification='PASS',figure_QA='PASS',
        historical_prediction_export_numerical_identity='not exact; small difference disclosed',
        other_Derm7pt_backbones='not found in inspected registered weight locations; breast checkpoints not substituted'))
    files=[f for f in HERE.rglob('*') if f.is_file() and f.name!='交付文件哈希.csv' and f.suffix!='.log' and '__pycache__' not in f.parts]
    with (HERE/'交付文件哈希.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['relative_path','bytes','sha256'])
        for f in sorted(files):writer.writerow([str(f.relative_to(HERE)),f.stat().st_size,sha(f)])
    print(json.dumps(dict(state='complete',files_hashed=len(files)),ensure_ascii=False))

if __name__=='__main__':main()
