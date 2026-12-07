"""Package all frozen outcomes and portable full-pool readouts; never fit or select."""
import importlib.util
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joint_data as d
import phase2_neuron as original

_spec = importlib.util.spec_from_file_location('portable_joint_local', d.HERE/'portable_joint_readout.py')
portable = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(portable)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_excel(path, tables):
    from openpyxl.styles import Alignment, Font, PatternFill
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for sheet, frame in tables.items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
            ws.row_dimensions[1].height = 32
            for col in ws.iter_cols():
                header = col[0]
                header.font = Font(bold=True, color='FFFFFF')
                header.fill = PatternFill('solid', fgColor='274C77')
                header.alignment = Alignment(wrap_text=True, vertical='center')
                longest = max(len(str(cell.value or '')) for cell in col[:80])
                ws.column_dimensions[header.column_letter].width = min(max(longest+2, 14), 55)
                for cell in col[1:]:
                    if isinstance(cell.value, float):
                        cell.number_format = '0.000000'


def main():
    d.check_hashes(d.HERE/'tuning_lock.json')
    d.check_hashes(d.HERE/'evaluation_lock.json')
    verification = {}
    for name in ['tuning_verification', 'test_verification', 'decision_fields_verification']:
        verification[name] = json.loads((d.HERE/'verification'/(name+'.json')).read_text())
        assert verification[name]['status'] == 'PASS'
    out = d.HERE/'deliverables'
    out.mkdir(exist_ok=True)
    model_dir = out/'full_pool_readouts'
    model_dir.mkdir(exist_ok=True)
    local = pd.read_csv(d.HERE/'all_local_selections.csv')
    refs = pd.read_csv(d.HERE/'all_raw_references.csv')
    transfers = pd.read_csv(d.HERE/'all_transfer_selections.csv')
    local = local[local.selection_setting.isin(['joint_final','affine','preserve','partial','normalization_only'])].copy()
    local['setting'] = local.selection_setting
    refs['setting'] = 'original_reference'
    transfers['setting'] = 'strict_transfer'
    selected = pd.concat([refs, local, transfers], ignore_index=True)
    selected = selected[selected['repeat'].eq(-1)].copy()
    summary = pd.read_csv(d.HERE/'results/summary_flat.csv')
    runs = pd.read_csv(d.HERE/'results/per_repeat_metrics.csv')
    paired = pd.read_csv(d.HERE/'results/paired_differences_and_CI.csv')
    export_rows = []
    checked = 0
    modes = set()
    for dataset, architecture in d.RESOURCES:
        p, m, _, _, relevance, _ = d.load_resource(dataset, architecture)
        tune = m.split.eq('tune').to_numpy()
        descriptor = p['model'] if dataset == 'Derm7pt' else p['models'][architecture]
        descriptor = clean(descriptor)
        if 'layer' not in descriptor:
            raise ValueError('Missing authoritative layer descriptor')
        for _, row in selected[selected.dataset.eq(dataset)&selected.architecture.eq(architecture)].iterrows():
            setting, method = row.setting, row.method
            dest = model_dir/dataset/architecture/setting
            dest.mkdir(parents=True, exist_ok=True)
            if setting == 'original_reference':
                source = Path(row.weights_path)
                weights = np.load(source, allow_pickle=False)['weights']
                mapping = {'coarse_weights':weights, 'fine_weights':weights,
                           'fine_bias':np.zeros(len(weights)), 'mode':np.asarray('direct')}
                expected = relevance[tune]@weights.T
            else:
                source = Path(row.readout_path)
                with np.load(source, allow_pickle=False) as loaded:
                    mapping = {k:loaded[k] for k in loaded.files}
                expected = original.apply(relevance[tune], mapping, p)
            target = dest/(method+'.npz')
            np.savez_compressed(target, **mapping)
            metadata = {'version':'frozen-full-pool-readout-v1', 'dataset':dataset,
                'architecture':architecture, 'method':method, 'setting':setting,
                'repeat':-1, 'fit_scope':'preassigned full training-pool fit, not selected by test or seed',
                'diagnostic_model':descriptor, 'concepts':p['vocabulary_names'],
                'evaluation_groups':p['evaluation_groups'], 'tendencies':p['tendencies'],
                'neurons':mapping['fine_weights'].shape[1], 'mode':str(mapping['mode']),
                'readout_file':target.name, 'readout_sha256':d.sha(target),
                'original_readout':str(source), 'original_readout_sha256':d.sha(source),
                'frozen_configuration':clean(row.to_dict()),
                'input_contract':'Original frozen predicted-logit signed-LRP neuron vector; preserve original cache extraction, neuron order and normalization. No new centering or scaling at inference.',
                'output_contract':'Concept ranking scores, not calibrated probabilities; masked/affine outputs are not additive LRP attributions.',
                'scope':'Exploratory, image-as-patient assumption; all negative outcomes retained.'}
            metadata = clean(metadata)
            metadata_path = dest/(method+'.json')
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
            actual = portable.apply(relevance[tune], np.load(target, allow_pickle=False), metadata)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
            for members in p['evaluation_groups'].values():
                np.testing.assert_array_equal(actual[:,members].argmax(1), expected[:,members].argmax(1))
            checked += len(actual)
            modes.add(str(mapping['mode']))
            exported = clean(row.to_dict())
            exported.update(metadata_path=str(metadata_path), exported_readout=str(target),
                            readout_sha256=metadata['readout_sha256'])
            export_rows.append(exported)
        print('Portable readouts verified on tuning only', dataset, architecture, flush=True)
    exported = pd.DataFrame(export_rows)
    assert len(exported)==136, len(exported)
    exported.to_csv(out/'full_pool_export_index.csv', index=False)
    shutil.copyfile(d.HERE/'portable_joint_readout.py', out/'portable_joint_readout.py')
    primary = summary[summary.setting.isin(['original_reference','joint_final','strict_transfer'])]
    display = primary.copy()
    for metric in d.METRICS:
        display[metric+' mean ± SD'] = [f'{a:.6f} ± {b:.6f}' for a,b in zip(display[metric+'_mean'],display[metric+'_SD'])]
    display = display[['dataset','architecture','cohort','setting','method','n_repeats',
                       *[x+' mean ± SD' for x in d.METRICS]]]
    display.to_csv(out/'primary_mean_SD_display.csv', index=False)
    notes = [
        ('主结论','乳腺 RN50/EfficientNet/VGG 经本域训练与独立调参后，四项指标均高于原始 LE；ViT 不成立。Derm7pt 未实现四项同时超过原始 signed LE。'),
        ('主要方案','joint_final 是测试前锁定的主选择；affine/preserve/partial/normalization_only 是已声明次要分析，不能测试后替换主方案。'),
        ('LE 定义','LE_L1 是全部概念同时拟合的带符号 L1 回归；不是已经证明与历史贪心 LE 完全相同的实现。nonnegative_LE 为非负 L1 回归。'),
        ('融合定义','CRysTal_NNLS_fusion 为类别 L1 回归加训练内5折折外 NNLS 融合；CRysTal_L1_fusion 还对融合施加额外 L1，必须单独命名。'),
        ('公平对照','原始 LE 保留为主基线；同等改动 LE 与同 lambda 未改读出映射也完整报告，避免将通用读出收益全部归因于两阶段结构。'),
        ('指标','macro_feature：类别内最高分概念是否为任一标注阳性，按类别宏平均；macro_tendency/MCC/F1：类别内恶性 versus 非恶性，MCC/F1 基于有效临床倾向参考。'),
        ('乳腺标注','30 个输入概念；composition3个概念全未标注。六个固定类别用于主评估。多阳性、缺失、中性、混合倾向按原规则处理，所有方法同一分母。'),
        ('随机性','10 次成对训练病例重采样，固定测试。另加全训练池拟合 repeat=-1，单列，绝不挑最好种子。'),
        ('区间','2000 次共享图像单位配对 bootstrap，先对10个固定拟合求均值，再给测试重采样区间；条件于这些拟合，不覆盖所有训练不确定性。'),
        ('多重比较','simultaneous4 是每一给定比较的四指标 Bonferroni 区间；未对所有骨干/方法/分析家族统一校正，不能宣称全局确认性显著。'),
        ('划分','沿用原项目划分，作者指定一图一病人；未证实真实患者身份。乳腺原划分存在6对train–tune、6对train–test字节相同图片。原划分为主，同一固定剔重测试敏感性为辅。'),
        ('外推','严格照搬 Derm7pt 超参数到乳腺失败；本域独立调参成功不能写成固定超参数跨域泛化。'),
        ('先验控制','仅使用训练多数概念的 feature 已达 Derm7pt62.31%、乳腺75.60%，高于一些方法。高 feature 一致率不等于利用了神经元证据；常量控制MCC为0。'),
        ('历史表限制','旧乳腺 FULL 日志评估val293中291条交集，21个输出概念；本实验test297、30输入概念。两者不能拼表。旧 main 为renorm=none，不能从函数默认值推断旧实验启用L1归一化。'),
        ('复核','训练/调参选择、4466条测试指标、2384条差值CI和1401862条逐病例类别记录已独立重建；最终导出仅用调参集检查可移植推理。'),
        ('探索性','此前已反复查看测试。此轮参数在测试前锁定且未再搜索，但整段研究仍为探索性；没有从未触及的新外部确认队列。'),
        ('文件','所有候选保留在development/**/all_candidates.csv.gz和phase2/**/extra_candidates.csv.gz；配置、划分、折、映射与逐病例预测均可追溯至原路径。'),
        ('限制','重建R2/MSE由原始正向神经元映射计算；仿射或分支读出分数不是加和LRP归因，不能声称原解释算法完全未变。')]
    note_frame = pd.DataFrame(notes,columns=['项目','说明'])
    outputs = {
        '说明与限制':note_frame,
        '主要结果均值SD':display,
        '主要结果数值':primary,
        '全部家族均值SD':summary,
        '四指标是否共同改善':pd.read_csv(d.HERE/'results/all_four_metric_outcomes.csv'),
        '配对差值与2000次CI':paired,
        '乳腺优势逐项保留':pd.read_csv(d.HERE/'results/breast_advantage_retention.csv'),
        '原始C减LE差值CI':pd.read_csv(d.HERE/'results/original_C_minus_LE_reference_CI.csv'),
        '全训练池单独结果':runs[runs['repeat'].eq(-1)],
        '全训练池单独CI':pd.read_csv(d.HERE/'results/separate_full_pool_differences_CI.csv'),
        '全部重复含复杂度重建':runs,
        '全训练池超参与导出':exported,
        '训练多数标签控制':summary[summary.setting.eq('training_controls')],
        '资源与样本数':pd.read_csv(d.HERE/'resource_inventory.csv'),
        '乳腺测试重复图片':pd.read_csv(d.HERE/'results/breast_exact_duplicate_test_images.csv'),
        '全部冻结本域选择':pd.read_csv(d.HERE/'all_local_selections.csv'),
        '全部冻结跨域选择':pd.read_csv(d.HERE/'all_transfer_selections.csv')}
    workbook = out/'Derm7pt_Breast_四指标改进完整汇总.xlsx'
    write_excel(workbook, outputs)
    narrative = '\n\n'.join(k+'：'+v for k,v in notes)
    (out/'实验结论与使用说明.txt').write_text(narrative+'\n\n'+
        '推理：python portable_joint_readout.py --metadata full_pool_readouts/<数据>/<骨干>/<方案>/<方法>.json '
        '--input <原始冻结单位的LRP.npz> --model-sha256 <元数据内SHA> --layer <元数据内层名> --output predictions.npz\n'
        '输入NPZ含relevance二维矩阵和image_id字符串数组。CLI不读标签、不训练；输出ranking_scores与每类top_concept_index。\n', encoding='utf-8')
    verification['portable_export'] = {'status':'PASS','full_pool_readouts':len(exported),
        'validation_image_readout_pairs':checked,'modes':sorted(modes),'new_fits':False,
        'test_predictions_used_for_export_selection':False,'original_locks_unchanged':True}
    (out/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2))
    d.check_hashes(d.HERE/'tuning_lock.json')
    d.check_hashes(d.HERE/'evaluation_lock.json')
    files=[path for path in out.rglob('*') if path.is_file() and path.name!='sha256_manifest.json']
    (out/'sha256_manifest.json').write_text(json.dumps({str(path.relative_to(out)):d.sha(path) for path in files},ensure_ascii=False,indent=2))
    print('COMPLETE',len(exported),'readouts;',checked,'validation image-readout pairs;',workbook,flush=True)


if __name__=='__main__':
    main()
