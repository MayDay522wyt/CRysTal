"""Inventory plot-ready historical Derm7pt records by completeness, not outcome."""
from pathlib import Path
import json
import pandas as pd
from prepare import HERE,PROJECT,dump


def main():
    out=HERE/'existing_results_search';out.mkdir(exist_ok=True)
    manifest=pd.read_csv(HERE/'inputs/manifest.csv')
    expected={s:set(g.image_id.str.lower()) for s,g in manifest.groupby('split')}
    raw=[]
    for prefix in ['derm7pt','derm7pt_val']:
        for path in sorted((PROJECT/'profile_results_repeat'/prefix).glob('*/seed*/profile.csv')):
            frame=pd.read_csv(path);ids=set(frame.image.map(lambda s:Path(str(s)).stem.lower()))
            overlap={s:len(ids&v) for s,v in expected.items()}
            exact=[s for s,v in expected.items() if ids==v]
            raw.append(dict(collection=prefix,method=path.parts[-3],seed=int(path.parts[-2][4:]),path=str(path),
                rows=len(frame),unique_images=len(ids),concept_columns=len(frame.columns)-1,
                exact_original_split=','.join(exact) or 'mixed_or_incomplete',
                in_original_train=overlap['train'],in_original_tune=overlap['tune'],in_original_test=overlap['test']))
    profiles=pd.DataFrame(raw);profiles.to_csv(out/'historical_profile_cohort_audit.csv',index=False)
    aggregates=[]
    for collection in ['derm7pt_repeat_summary','derm7pt_val_repeat_summary']:
        file=PROJECT/'evaluation_X2A'/collection/'repeat_summary_feature_all.csv'
        d=pd.read_csv(file)
        for method,part in d.groupby('method'):
            aggregates.append(dict(collection=collection,method=method,runs=len(part),seeds=','.join(part.seed.astype(str)),
                macro_feature_mean=part.macro_feature_acc.mean(),macro_feature_SD=part.macro_feature_acc.std(ddof=1),
                source=str(file),status='historical outcome only; see cohort audit before plotting'))
    pd.DataFrame(aggregates).to_csv(out/'historical_all_available_seed_summary.csv',index=False)
    copied=Path('/tmp/derm7pt_existing_result_files.txt')
    if copied.exists():
        paths=[Path(line) for line in copied.read_text().splitlines()]
        rows=[]
        for p in paths:
            p=p if p.is_absolute() else PROJECT/p
            rows.append(dict(path=str(p),bytes=p.stat().st_size,empty=p.stat().st_size<=1))
        pd.DataFrame(rows).to_csv(out/'candidate_file_inventory.csv',index=False)
    table=[
        ['新Derm7pt X6 A/B/C','原RN50/BCE、固定23词、7类、413/203/395原划分；共同缓存；10次配对拟合、14lambda、2000测试单位bootstrap','全部新映射选择锁定后评价；最终状态看status.json','优先用于R2.1主消融图；所有方向保留'],
        ['2026-05历史hier/LE BCE','两个方法各seed0–5；逐病例/逐类别输出齐全','缺B等权组；两次LE评价行较少；旧test汇总CR两项错数','可作标注限制后的历史补充；用独立复算表，不能代替新X6'],
        ['2025-12历史CR/LE/LE_nonneg','CR26、LE27、LE_nonneg26或12次；profile与汇总已定位','种子不齐；文件夹名不可靠，实际病例集合已逐profile核查；词表缺列','只按实际分集和完整种子清单作历史描述；不得把较高训练值作为测试结果'],
        ['X3 Derm7pt未训练对照','1固定训练模型+5随机初始化；逐概念、病例、干预匹配及原始预测齐全','验证病例203、旧22词；回答训练特异性问题','适合作独立X3负对照图；含跨零结果，不能混作A/B/C'],
        ['X11 Derm7pt随机初始化动态','2学习率×单训练种子、每条30检查点；LRP/直接激活/数值审计及源数据齐全','官方行索引派生划分与旧划分670例不同；原生28词；早期主LRP不可用','适合作独立训练动态/可用性图；不能混入本次旧划分23词X6'],
        ['旧结构消融driver','找到1STAGE_GROUPING/NO_L1/NO_NONNEG/FULL脚本及乳腺产物','检索范围内未找到对应Derm7pt完整三组原始产物','脚本是实现线索，不视为Derm7pt已完成实验']
    ]
    pd.DataFrame(table,columns=['结果批次','已有数据','限制或缺失','制图适用性']).to_csv(out/'可制图数据资源对应表.csv',index=False,encoding='utf-8-sig')
    grouped=profiles.groupby(['collection','method','exact_original_split']).agg(runs=('seed','size'),
        min_images=('unique_images','min'),max_images=('unique_images','max'),min_concepts=('concept_columns','min'),max_concepts=('concept_columns','max')).reset_index()
    grouped.to_csv(out/'profile_cohort_summary.csv',index=False)
    text=['Derm7pt既有结果与制图数据搜索说明','搜索范围：当前项目的ablation_result、ablation_eval_X2A、evaluation_X2A、profile_results、profile_results_repeat、revision_experiment及代码引用的Linear-Explanations-modified/results；未全盘搜索其他用户目录。',
        '选择依据为病例/词表/种子完整性与结果可追溯性；未按提升大小、显著性或图形外观筛选运行。',
        '历史profile实际集合核对：',grouped.to_string(index=False),
        '目录名中的val/train不能替代病例集合核验。历史均值表保留所有已发现种子，缺失种子不补造；不同协议和不同划分不合并统计。',
        '新X6与旧表没有可直接一一替代的完整协议。旧结果只作为补充证据；新实验的正式图表采用全部预定lambda、全部10次拟合，保留负向及跨零结果。']
    (out/'搜索与制图适用性说明.txt').write_text('\n'.join(text)+'\n')
    dump(out/'search_verification.json',dict(state='inventory_complete',historical_profiles_checked=len(profiles),all_available_seeds_retained=True,
        original_outputs_modified=False,selection_based_on_outcome=False,scope='specified user project and linked explanation result directories'))
    print(grouped.to_string(index=False))


if __name__=='__main__':main()
