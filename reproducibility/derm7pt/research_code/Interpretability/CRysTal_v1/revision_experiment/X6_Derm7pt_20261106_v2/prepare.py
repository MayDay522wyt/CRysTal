"""Freeze Derm7pt X6 inputs under the author's original-split/image-unit instruction."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from core import validate_partition,ContractError

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
DATA=Path('/export/home/wuyueting/skin_data/Derm7pt')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    out=HERE/'inputs';out.mkdir(exist_ok=False)
    p=json.loads((PROJECT/'revision_experiment/X6_20261106/protocol.json').read_text())
    source=DATA/'derm7pt_v2_onehot.7cat.csv'
    ann=pd.read_csv(source);ann.columns=[str(x).strip().lower() for x in ann]
    ann['image_id']=ann.pic.map(lambda s:Path(s).stem.lower())
    if ann.image_id.duplicated().any():raise ContractError('Ambiguous concept IDs')
    ann=ann.set_index('image_id')
    cfgpath=DATA/'derm7pt_v2_bm_feature.json';cfg=json.loads(cfgpath.read_text())
    groups={g.lower():[s.lower() for s in words] for g,words in cfg['feature_categories'].items()}
    names=[s for words in groups.values() for s in words]
    if len(names)!=23 or len(set(names))!=23:raise ContractError('Expected complete original 23-concept vocabulary')
    for words in groups.values():
        if not ann[words].sum(axis=1).eq(1).all():raise ContractError('Unknown or multi-state concept record')
    meta_path=DATA/'meta/meta.csv';meta=pd.read_csv(meta_path)
    index_paths={s:DATA/'meta'/file for s,file in [('train','train_indexes.csv'),('tune','valid_indexes.csv'),('test','test_indexes.csv')]}
    indices={s:set(pd.read_csv(file).iloc[:,0].astype(int)) for s,file in index_paths.items()}
    assert not any(indices[a]&indices[b] for a,b in [('train','tune'),('train','test'),('tune','test')])
    image_files=[f for f in (DATA/'images').rglob('*') if f.is_file()]
    lower={str(f.relative_to(DATA/'images')).lower():f for f in image_files}
    records=[];official_changes=[]
    for ordinal,row in meta.iterrows():
        key=str(row.derm);path=lower[key.lower()];image_id=Path(key).stem
        split=next((s for s,ix in indices.items() if int(row.case_num) in ix),'train')
        official=next((s for s,ix in indices.items() if ordinal in ix),None)
        if official is None:raise ContractError('Unexpected official index coverage')
        label=ann.loc[image_id.lower()]
        records.append(dict(image_id=image_id,path=str(path),original_split={'tune':'val'}.get(split,split),split=split,
            case_num=int(row.case_num),metadata_row=ordinal,diagnosis=int(label.target),patient_id='image_case:'+image_id,
            fit_eligible=split=='train',sha256=sha(path)))
        if split!=official:official_changes.append(dict(image_id=image_id,legacy_split=split,official_row_split=official))
    manifest=pd.DataFrame(records)
    validate_partition(manifest)
    assert manifest.groupby('split').size().to_dict()==dict(test=395,train=413,tune=203)
    labels=ann.reindex(manifest.image_id.str.lower())[names].copy();labels.insert(0,'image_id',manifest.image_id.to_numpy())
    labels.to_csv(out/'concept_annotations_aligned.csv',index=False)
    manifest.to_csv(out/'manifest.csv',index=False);manifest.to_csv(out/'image_inventory.csv',index=False)
    pd.DataFrame(official_changes).to_csv(out/'legacy_vs_official_split_differences.csv',index=False)
    duplicates=[]
    for a,b in [('train','tune'),('train','test'),('tune','test')]:
        group=manifest.groupby('sha256').split.agg(list)
        duplicates.append(dict(splits=a+'-'+b,hash_groups=sum(a in v and b in v for v in group),pairs=sum(v.count(a)*v.count(b) for v in group)))
    pd.DataFrame(duplicates).to_csv(out/'cross_split_duplicate_summary.csv',index=False)
    tendency={s.lower():t for key,t in [('Benign',-1),('Malignant',1),('Neutral',0)] for s in cfg['feature_classification'][key]}
    assert set(tendency)==set(names)
    vocabulary=pd.DataFrame(dict(concept=names,fit_group=[g for g,v in groups.items() for _ in v],tendency=[tendency[s] for s in names]))
    vocabulary.to_csv(out/'vocabulary.csv',index=False)
    weight=Path('/export/home/wuyueting/Classification/Singlelabel/Resnet-case/ablate_runs/bs32_ep15_head5_lh0.001_lb0.0001_t-head^all_amp1/best_state_dict.pth')
    p.update(version='X6-Derm7pt-ABC-OOF-legacy-split-v2-explicit-BCE-head-20261106',dataset='Derm7pt',architectures=['resnet50'],primary_architecture='resnet50',
        models={'resnet50':dict(alias='derm7pt_rn50_v2_bce',weight=str(weight),sha256=sha(weight),layer='base.layer4',original_layer='layer4')},
        vocabulary_names=names,fit_groups={g:[names.index(s) for s in words] for g,words in groups.items()},
        evaluation_groups={g:[names.index(s) for s in words] for g,words in groups.items()},tendencies=[tendency[s] for s in names],
        original_annotation=str(out/'concept_annotations_aligned.csv'),source_annotation=str(source),
        primary_metric='macro_feature equally across all seven original Derm7pt project categories',
        complexity_targets=[1,2,4,8,12,16,23],
        split_policy='Retain historical project case_num lookup and fallback exactly; original valid is tuning. Do not switch to official metadata-row indexing.',
        patient_identity_verified=False,observation_unit='image_case_author_assumed_patient',author_assumption_one_image_per_patient=True,
        author_instruction='按照之前的数据划分，按照一个图一个病人划分；在Derm7pt上完成消融实验。',
        allow_cross_split_identical_images=False,patient_identity_scope='Author-assumed one dermoscopic image per patient unit; actual patient identity unverified.',
        source_overlap_limitation='No byte-identical cross-split images found. Legacy case_num split differs from official metadata-row split for '+str(len(official_changes))+' cases; historical checkpoint exposure and true patient independence not established.',
        historical_result_awareness='Historical hier/LE test results had been reviewed before this new protocol. All NEW A/B/C choices are locked before NEW mapping-derived test scoring; no claim that test cohort is pristine or never previously inspected.',
        scope_limit='Original Derm7pt RN50/BCE model is available; the other three breast-model checkpoints are not Derm7pt-trained backbones and are not substituted.',
        bce_explanation_target='Frozen BCE logit z represented as [-z/2,z/2] by an explicit Linear head with weights/bias rows [-old/2,+old/2], preserving sigmoid probability and predicted class. Final-layer signed relevance is checked analytically on both predicted classes before full extraction. Same predicted-logit LRP for A/B/C. New controlled protocol, not numerical reproduction of historical activation profiling.',
        classifier_training='forbidden; frozen historical diagnostic weights only')
    dump(HERE/'protocol.json',p)
    dump(HERE/'analysis_addendum_before_test.json',dict(contrasts=['C-A','C-B','B-A'],historical_test_results_known=True,new_mapping_test_scores_available=False,
        exact_support_sensitivity='predeclared secondary training-coefficient pruning, all fixed caps; never replaces L1 primary analysis'))
    dump(HERE/'exact_sparsity_sensitivity_plan.json',dict(role='predeclared secondary support-control sensitivity for new Derm7pt A/B/C run; historical test results already known',
        caps=[1,2,4,8,12,16,23,30],planned_main_sensitivity_cap=30,
        rule='q_u=min(cap, original supports of A,B,C); retain own largest training coefficients, vocabulary-order ties; all neurons retained',
        intercept='recenter only unpenalized intercept using the weighted bootstrap training pool',
        lambda_selection='keep original primary tuning-selected lambda and coefficients; no new tuning or test selection',
        cap30_meaning='maximal common available support; redundant above23 cap retained to reuse validated sensitivity implementation',
        claim_boundary='post-fit pruning sensitivity, not reoptimized sparse L1 estimator; all caps reported regardless of direction'))
    lock=[HERE/'protocol.json',out/'manifest.csv',out/'image_inventory.csv',out/'vocabulary.csv',out/'concept_annotations_aligned.csv',source,meta_path,cfgpath,
          PROJECT/'concept2group/derm7pt_v2.json',PROJECT/'data_utils.py',PROJECT/'data_utils_v2.py',*index_paths.values(),
          HERE/'analysis_addendum_before_test.json',HERE/'exact_sparsity_sensitivity_plan.json']
    dump(out/'input_lock.json',{str(f):sha(f) for f in lock})
    dump(out/'sample_counts.json',dict(train=413,tune=203,test=395,fit_eligible=413,concepts=23,categories=7,duplicate_pairs=0,legacy_official_split_differences=len(official_changes)))
    dump(HERE/'status.json',dict(state='inputs_frozen_before_new_mapping_test_scoring',historical_test_results_known=True))
    print(json.dumps(json.loads((out/'sample_counts.json').read_text()),indent=2))

if __name__=='__main__':main()
