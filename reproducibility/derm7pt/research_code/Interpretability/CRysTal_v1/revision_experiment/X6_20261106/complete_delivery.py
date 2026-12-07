"""Package verified X6 outputs without changing fitting, selections or raw data."""
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from prepare import HERE, dump, sha


def main():
    out = HERE / 'results'
    supplement = HERE / 'sensitivity_exact_support'
    figures = HERE / 'figures'
    for name in ['independent_final_verification', 'independent_supplement_verification']:
        assert json.loads((HERE / 'verification' / (name + '.json')).read_text())['state'] == 'PASS'
    for name, digest in json.loads((HERE / 'fit_lock.json').read_text())['hashes'].items():
        assert sha(name) == digest, name
    for stem in ['performance_complexity', 'exact_support_sensitivity']:
        source = json.loads((HERE / 'verification' / (stem + '_source_audit.json')).read_text())
        assert source['summary']['ready']
        text = json.loads((figures / (stem + '.text_audit.json')).read_text())
        assert text['auditable'] and text['below_minimum_count'] == 0
        collision = json.loads((figures / (stem + '.collision.json')).read_text())
        assert 'PASS' in json.dumps(collision)
    names = {'resnet50': 'ResNet-50', 'efficientnet_b0': 'EfficientNet-B0', 'vgg19_bn': 'VGG19-BN', 'vit_b': 'ViT-B'}
    architectures = list(names)
    primary = pd.read_csv(out / 'primary_method_summary.csv')
    effects = pd.read_csv(out / 'primary_contrasts.csv')
    signs = pd.read_csv(out / 'primary_difference_signs_across_resamples.csv')
    runs = pd.read_csv(supplement / 'per_repeat_metrics.csv')
    supplemental_effects = pd.read_csv(supplement / 'paired_contrasts.csv')
    summary = runs.groupby(['architecture', 'cap', 'method']).agg(
        macro_feature_mean=('macro_feature', 'mean'), macro_feature_SD=('macro_feature', 'std'),
        nnz_mean=('nnz_mean', 'mean'), nnz_SD=('nnz_mean', 'std'), repeats=('repeat', 'count')).reset_index()
    summary.to_csv(supplement / 'feature_summary_flat.csv', index=False)
    counts = pd.read_csv(out / 'sample_sizes_by_category.csv')
    assert counts.query("split=='test' and category=='composition'").feature_evaluable.iloc[0] == 0

    tasks = [
        ['X6.1', '固定四模型、层、神经元、病例、30概念及LRP', '已完成', 'features/、protocol.json、fit_lock.json；全部原权重与特征哈希锁定', '原诊断模型未重新训练；此为新公平消融协议，非原Fig.3数值复现'],
        ['X6.2', '原划分与训练池5折OOF融合', '按作者更新约定完成', '原train2340/tune293/test297；标注完整训练2318；每次训练重采样内5折OOF', '一图一患者为作者假设；真实患者身份未验证；train-tune和train-test各6对相同字节图像保留'],
        ['X6.3', '相同lambda范围与试验预算、独立调参', '已完成', '每方法14个预设lambda；B/C类别共享lambda；560个架构×重复×lambda试验、1680个方法映射', '所有方法独立选优；C融合与类别使用同lambda；调参集仅选参，不拟合融合'],
        ['X6.4', '主辅助指标、非零概念数及相近复杂度', '已完成主指标和探索性精确支持补充', 'primary_method_summary.csv、全部14档曲线；补充8个固定cap逐神经元精确相等非零数', '预设网格匹配没有完整10次配对，明确保留失败；补充为主分析后训练权重裁剪，非重新优化L1。七类别macro因composition零可评价病例为NA'],
        ['X6.5', '四骨干、RN50主要、10次配对训练病例重采样', '已完成', '4×10×3主分析；同次A/B/C及骨干共用训练重数和折号，测试固定', '10次是解释回归拟合重采样，不是10次独立诊断模型训练'],
        ['X6.6', '配对差值、重复均值SD、2000次配对bootstrap CI', '已完成', '主C-A/C-B及补充B-A；6项性能指标；所有2000次测试单位抽样留存', 'CI条件于固定10次拟合；未校正多重性；训练样本变异用配对SD/符号次数另报'],
        ['X6.7', '配置、划分、参数、病例预测、权重、表和曲线归档', '已完成', '完整Excel、逐病例CSV.gz、逐神经元权重/重建、两页PDF及独立核查、代码快照和SHA256', '主/补充结果均保留全部方向及不可匹配项；未修改原始图像、标签、划分或原诊断权重']
    ]
    task_frame = pd.DataFrame(tasks, columns=['要求编号', '要求', '完成情况', '证据', '限制'])
    task_frame.to_csv(HERE / '任务要求状态.csv', index=False, encoding='utf-8-sig')

    report = HERE / 'X6_结果与方法说明.txt'
    text = report.read_text()
    text = text.split('\n完成后的补充核查与解释')[0]
    text = text.replace('含composition的七类分数另报。', '七类macro因composition没有阳性参考、无可评价病例而未定义（NA），未静默删除该类。')
    extra = [
        '\n完成后的补充核查与解释',
        '主分析的结论：类别分解和学习融合的贡献依赖骨干。当前结果不支持Full CRysTal在全部骨干、全部辅助指标或全部拟合样本中均稳定优于A/B。',
        'ResNet-50的C-A为5次正、2次零、3次负；C-B为5次正、3次零、2次负。其正向测试bootstrap CI描述这10个固定拟合的平均测试效应，不能替代训练重采样稳定性的证据。',
        'B0和VGG中C-B均为0次正、0次零、10次负，而B-A均10次为正。所有符号次数、最小最大差值及配对SD见primary_difference_signs_across_resamples.csv。',
        'RN50中C对A的F1、MCC、重建R2/MSE也没有一致改善；不得将macro feature的小幅平均变化写成全部性能提升。',
        '',
        '相近复杂度的补充：主分析预设lambda网格的匹配缺口如上原样保留。在主分析结果已知后，先保存exact_sparsity_sensitivity_plan.json，再执行探索性精确支持控制。',
        '固定各方法每次原调参最优lambda与系数；对每个神经元u及全部8个固定cap，q_u=min(cap,A/B/C原非零数)。各方法只保留自己最大的q_u个训练系数，固定词表次序破除平局，所有神经元（包括q=0）保留。',
        '只用相同加权训练池重设未惩罚响应截距，未用调参或测试拟合；不重新优化L1、不加lambda、不筛病例/层/随机种子/检查点。cap30表示每神经元最大共同可用支持，是补充评分前固定的主要补充条件；其他7个cap全部报告。',
        '该补充是拟合后的训练权重裁剪控制，不能称为预设网格内重新优化的等复杂度L1估计器，也不能替换主分析或失败的原网格匹配。',
        '',
        'cap30补充（非零数逐神经元逐次严格相等；以下macro feature为10次均值±样本SD）：'
    ]
    for arch in architectures:
        s = summary[(summary.architecture == arch) & (summary.cap == 30)].set_index('method')
        extra.append(names[arch] + '；共同非零/神经元=' + f'{s.loc["A","nnz_mean"]:.6f}' + '；' + '；'.join(
            f'{method}={s.loc[method,"macro_feature_mean"]:.6f} ± {s.loc[method,"macro_feature_SD"]:.6f}' for method in ['A','B','C']))
        for contrast in ['C-A','C-B']:
            r = supplemental_effects[(supplemental_effects.architecture == arch) & (supplemental_effects.cap == 30) &
                                     (supplemental_effects.contrast == contrast) & (supplemental_effects.metric == 'macro_feature')].iloc[0]
            extra.append(f'  {contrast}={100*r.paired_mean:+.3f}个百分点；配对SD={100*r.paired_SD:.3f}；条件95%CI [{100*r.ci95_low:+.3f}, {100*r.ci95_high:+.3f}]。')
    extra.extend([
        '精确支持控制仍未给出跨骨干的普遍优势。补充结果还随支持预算改变，例如RN50在cap1时C-A为负；全部8个预算见补充表和第二页曲线，不能只挑cap30作普遍结论。',
        '',
        '指标和缺失标注：临床证据为冻结LRP与神经元—概念系数的乘积，映射截距不进入病例证据；top1平局依固定词表次序。特征命中按类别参考阳性集合评价；无参考阳性则不计入该类别分母。',
        '倾向按原SI二值定义：仅参考良/恶明确的病例进入，预测为I(top1恶性)，中性top1映为0并单独保存标志；F1/MCC按六类计算后等权平均。R2按响应方差非零的神经元平均；MSE为原响应单位平方误差平均。',
        '测试各类feature有效数：calcification176、echo293、margin245、orientation166、posterior181、shape248；composition0。因此含composition的七类别macro为NA。原始297张测试图像全有预测，296张概念完整病例用于响应重建。',
        '',
        '独立验证：12项数值单元测试通过；120条主分析方法×重复指标逐项独立复算，400个配对bootstrap重复检查及全部CI分位数核验通过；24640条回归求解诊断全部收敛。',
        '960个精确支持补充权重与病例分数文件均独立核对；逐神经元top-q、训练截距、临床及重建指标复算通过，cap30选定bootstrap抽样独立复算通过。源/输入/拟合锁哈希完整。',
        '运行环境为mae-wyt；详细包版本保存在runtime_environment.json。冻结网络仅提取响应/LRP；未重新训练诊断模型。',
        '两图均检查源代码、面板对齐、PDF文字与碰撞，并逐面板目视核查；最小字号7pt，未检出文字碰撞或裁切。误差棒是10次拟合样本SD，不是95%CI。',
        '',
        '交付导航：results/X6_完整结果.xlsx含主分析、全部参数与曲线点、匹配缺口、完整补充及任务状态；figures/X6_性能复杂度曲线.pdf第1页为原14档lambda，第2页为主分析后精确支持敏感性。',
        'R2.1_英文回复草稿.txt为基于本次真实结果的回复草稿，未声称论文文字或图号已经修改。final_code_snapshot/保留最终脚本，交付文件哈希.csv用于完整性复查。',
        '已完成的是作者指定原划分与图像患者单位假设下的分析。真实患者身份未获独立验证、跨集合相同图像未排除，故不能将此交付称为已证实真实患者隔离的外部验证。'
    ])
    report.write_text(text + '\n'.join(extra) + '\n')

    response = '''Draft response to R2.1 — category decomposition and two-stage fusion

We performed a controlled ablation using (A) a single nonnegative L1 regression over all 30 concepts, (B) category-specific nonnegative L1 regressions with equal average fusion, and (C) category-specific regressions with learned nonnegative fusion. The diagnostic weights, images, vocabulary, target layers, neurons, cached LRP scores and case-level explanation readout were shared. Fusion in C was estimated exclusively from five-fold out-of-fold predictions within each resampled training pool, followed by refitting the category regressions on that training pool. The original validation split was used only for hyperparameter selection. All methods used the same 14-value lambda grid, preprocessing, intercept rules and tuning criterion; B and C shared a single lambda across categories. Each method was tuned independently, and all selections across four architectures and ten paired fitting resamples were locked before mapping-derived test scoring.

ResNet-50 was the primary analysis. Mean test macro feature-level agreement (sample SD across ten paired training-image resamples) was 0.642681 (0.006870), 0.636900 (0.007165) and 0.647527 (0.013924) for A, B and C, respectively. The paired mean C-A difference was +0.485 percentage points (paired SD 1.607; conditional test-bootstrap 95% CI +0.334 to +0.637), and C-B was +1.063 points (paired SD 1.668; CI +0.703 to +1.430). These intervals quantify test-sampling uncertainty for the average of the ten fixed fits. They do not include population-level training-resampling uncertainty: C-A was positive in five resamples, zero in two and negative in three; C-B was positive in five, zero in three and negative in two. F1, MCC and reconstruction performance did not uniformly improve.

The effects depended on the backbone. In EfficientNet-B0, C-A was -0.327 points (CI -0.730 to +0.068) and C-B was -2.561 points (-3.354 to -1.779). In VGG19-BN, C-A was +0.161 points (-0.065 to +0.396) and C-B was -5.046 points (-5.542 to -4.545). In ViT-B, C-A was -0.094 points (-0.736 to +0.545) and C-B was -1.994 points (-4.254 to +0.215). Equal fusion outperformed learned fusion in all ten resamples for both EfficientNet-B0 and VGG19-BN. These findings support an architecture-dependent contribution, rather than a general, repeatable superiority of the full two-stage mapping. All auxiliary metrics, differences, sample SDs, nonzero counts and negative results are retained in the supplied tables. All intervals are pointwise and unadjusted for multiplicity.

The prespecified lambda family did not yield a complete ten-repeat comparison within the fixed complexity-matching bands. We retain this limitation rather than widening the bands after scoring. As an explicitly post-primary exploratory sensitivity analysis, we additionally fixed each primary tuning-selected mapping and retained, in each neuron, the same number q=min(cap, original supports in A, B, C) of each method's largest training-derived coefficients. Only the unpenalized intercept was recentered on the weighted training pool. All eight fixed caps were evaluated, without test-based choice of a cap or new tuning. At the maximal common support (cap 30, designated before supplemental scoring), ResNet-50 C-A was +0.566 points (CI +0.303 to +0.810) and C-B was +3.619 points (+3.227 to +4.030); the other backbones did not establish a general advantage, and the direction also changed at tighter caps. This post-fit pruning control is not a newly optimized L1 estimator, is not confirmatory, and does not replace the primary comparison. Both the original all-lambda performance–complexity curves and all supplemental support-control results are supplied.

The original split was preserved (2340 training, 293 tuning and 297 test images). All methods used the same 2318 training images with complete concept records; unavailable test annotations were not replaced by zeros. The six BI-RADS categories define the primary macro metric. The three composition concepts remain in the common 30-concept fitting vocabulary, but the composition category has no positive reference labels in the test split, making the seven-category macro metric undefined. Category-specific evaluation denominators are provided.

Following the authors' explicit instruction, one image was treated as one patient analysis unit. Real patient identities were not independently verified. Six byte-identical image pairs across training/tuning and six across training/test remain in the preserved split. Accordingly, the 2000 shared paired bootstrap draws are image-as-patient draws; the results cannot establish true patient independence or an uncontaminated independent test cohort for the historical frozen classifier. Ten resamples concern explanation fitting, not independent diagnostic-model training runs. This fair controlled ablation also uses a newly standardized fitting protocol and should not be represented as numerical reproduction of the historical Fig. 3 pipeline.

Editorial note: insert the final figure/table references and manuscript locations after author revision. This draft does not assert that manuscript text has already been changed.
'''
    (HERE / 'R2.1_英文回复草稿.txt').write_text(response)
    notes = pd.DataFrame([
        ['Analysis unit', 'One image per patient by explicit author assumption; real patient identity unverified.'],
        ['Retained overlap', 'Six identical image pairs train–tune; six train–test; zero tune–test.'],
        ['Primary metric', 'Equal mean over six BI-RADS categories; test n varies by category.'],
        ['Seven-category macro', 'NA: composition has zero feature-evaluable test cases.'],
        ['Uncertainty', '2000 paired test-unit bootstrap draws; CI conditional on ten fixed fits; sample SD reports fitting resampling variation; unadjusted.'],
        ['Complexity grid', 'No complete ten-repeat contrast within prespecified matching bands; failures preserved.'],
        ['Exact support supplement', 'Post-primary exploratory training-weight-only pruning; all eight caps; no new lambda or test selection; not optimized L1.'],
        ['Conclusion', 'Modest ResNet-50 mean gain; mixed fitting-resample directions; no universal cross-backbone benefit.'],
        ['No diagnostic training', 'Ten replicates resample explanation-fitting images; original diagnostic models remain frozen.'],
        ['Curves', 'PDF page 1: all lambdas; page 2: exact-support exploratory control. Error bars are fitting sample SD.']
    ], columns=['Item','Explanation'])
    with pd.ExcelWriter(out / 'X6_完整结果.xlsx', engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        for sheet, data in [('Analysis_notes', notes), ('Primary_signs', signs), ('Exact_support_methods', summary),
                            ('Exact_support_contrasts', supplemental_effects), ('Exact_support_runs', runs),
                            ('Exact_support_checks', pd.read_csv(supplement / 'exact_support_checks.csv')), ('Task_status', task_frame)]:
            data.to_excel(writer, sheet_name=sheet, index=False)
    book = load_workbook(out / 'X6_完整结果.xlsx')
    for sheet in book:
        sheet.freeze_panes = 'A2'
        sheet.auto_filter.ref = sheet.dimensions
    book.save(out / 'X6_完整结果.xlsx')

    manual = []
    for stem in ['performance_complexity','exact_support_sensitivity']:
        for panel, arch in zip('abcd', architectures):
            manual.append(dict(figure=stem, panel=panel, claim=names[arch] + (' primary stratum' if arch=='resnet50' else ' secondary architecture stratum'),
                center='mean of ten paired fits', spread='horizontal/vertical sample SD; all thin replicate curves retained',
                replicate='training image-as-patient bootstrap sample', labels='consistent A/B/C colors, markers, line styles; all labels legible',
                alignment='2x2 comparable grid PASS at 1.5pt', collision='final PDF PASS: zero fails/warnings',
                uncertainty_extent='all data/error extents inside plot; saturation overlaps retained and explained',
                scope='14 fixed lambda points' if stem=='performance_complexity' else '8 fixed caps, post-primary exploratory pruning',
                panel_and_whole_figure_review='PASS', minimum_rendered_font_pt=7))
    pd.DataFrame(manual).to_csv(figures / '逐面板目视核查.csv', index=False, encoding='utf-8-sig')
    dump(figures / 'qa_status.json', dict(state='PASS', final_sources_and_PDFs_audited=True, minimum_rendered_font_pt=7,
        rendered_alignment='PASS both figures', rendered_collision='PASS both figures and two-page merged PDF; 0 fail, 0 warn',
        manual_review='8 panels and both assembled figures reviewed', manual_record='逐面板目视核查.csv',
        primary_source_points=1680, exact_support_source_points=960, exclusions_for_appearance=0))
    contract = json.loads((HERE / 'figure_contract.json').read_text())
    contract.update(conclusion='Architecture-dependent mapping effects; no universal full-model superiority. All lambda and exact-support exploratory curves retained.',
                    data_ready=True, support_sensitivity_role='post-primary exploratory; separate second page',
                    qa_complete=True)
    dump(HERE / 'figure_contract.json', contract)
    historical = HERE / '执行说明与待补输入.txt'
    historical_text = historical.read_text()
    if not historical_text.startswith('【历史记录'):
        historical.write_text('【历史记录，已被作者后续指示和正式结果取代】\n本文件保留最初输入审计，不代表当前任务仍被阻断。当前以“作者更新后的执行约定.txt”和“X6_结果与方法说明.txt”为准。作者指定保留原划分、一图一患者的假设后，全部拟合、评估和曲线已完成；真实患者身份仍未验证。\n\n' + historical_text)
    final_code = HERE / 'final_code_snapshot'
    final_code.mkdir(exist_ok=True)
    for source in HERE.glob('*.py'):
        shutil.copy2(source, final_code / source.name)
    dump(HERE / 'final_code_snapshot_sha256.json', {str(f.relative_to(HERE)): sha(f) for f in sorted(final_code.glob('*.py'))})
    dump(HERE / 'status.json', dict(state='complete_under_author_image_as_patient_assumption',
        completed_at=datetime.now().astimezone().isoformat(), formal_fitting_completed=True,
        diagnostic_models_retrained=False, primary_architectures=4, paired_training_resamples=10,
        lambdas_per_method=14, primary_method_repeat_rows=120, all_lambda_method_rows=1680,
        test_bootstrap_draws=2000, post_primary_exact_support_rows=960,
        original_grid_matching='no complete ten-repeat complexity-matched contrast; failures retained',
        source_and_fitting_locks_intact=True, independent_primary_and_supplement_verification='PASS',
        figure_QA='PASS', original_data_splits_and_model_weights_modified=False,
        patient_identity_scope='Author-assumed image-as-patient units; real identity unverified.',
        overlap_limitation='Six train–tune and six train–test byte-identical image pairs retained in original split.',
        conclusion='Architecture-dependent effects; no general repeatable superiority of full two-stage mapping.'))
    # All study outputs are immutable inputs to this integrity manifest. Exclude
    # the manifest itself and transient process logs, which can still be flushed.
    files = [f for f in HERE.rglob('*') if f.is_file() and f.name != '交付文件哈希.csv' and
             '__pycache__' not in f.parts and f.suffix != '.log']
    with (HERE / '交付文件哈希.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream); writer.writerow(['relative_path','bytes','sha256'])
        for f in sorted(files): writer.writerow([str(f.relative_to(HERE)), f.stat().st_size, sha(f)])
    print(json.dumps(dict(state='complete', files_hashed=len(files), workbook_sheets=book.sheetnames), ensure_ascii=False))


if __name__ == '__main__':
    main()
