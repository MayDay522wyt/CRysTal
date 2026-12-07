"""Freeze X6 defaults and inputs. Never manufacture patient identifiers.
Without --patient-map this only writes an inventory and an empty template.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from core import ContractError,validate_partition

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
BASE=Path('/export/home/wuyueting/breast_data/BM/9_nodule_l')
CATEGORIES=['shape','margin','orientation','echo','posterior','calcification']

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def lock_sources(out):
    sources=[HERE/'protocol.json',out/'manifest.csv',out/'vocabulary.csv',PROJECT/'p_matrixs/similarity_matrix_onehot_new.csv']
    sources += [PROJECT/n for n in ['data_utils.py','models_rn.py','models_ef.py','models_vit.py','feature_data.json','concept2group/breast.json']]
    timm_source=Path('/export/home/wuyueting/miniconda3/envs/mae-wyt/lib/python3.9/site-packages/timm/models/vision_transformer.py')
    if timm_source.is_file():sources.append(timm_source)
    dump(out/'input_lock.json',{str(p):sha(p) for p in sources})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--patient-map',type=Path)
    parser.add_argument('--identity-note',help='Factual provenance of the supplied real patient IDs; not a one-image-one-patient assumption')
    parser.add_argument('--image-as-patient',action='store_true',help='Only with explicit author instruction; retain original splits and disclose duplicate images')
    parser.add_argument('--author-instruction')
    args=parser.parse_args();out=HERE/'inputs';out.mkdir(exist_ok=True)
    if (out/'input_lock.json').exists(): raise ContractError('Inputs already frozen; use a new version instead of overwriting')
    originals=[]
    for split in ['train','val','test']:
        for p in sorted((BASE/split).rglob('*')):
            if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}:
                originals.append(dict(image_id=p.stem,path=str(p),original_split=split,diagnosis=int(p.parent.name),sha256=sha(p)))
    inventory=pd.DataFrame(originals)
    if inventory.image_id.duplicated().any():raise ContractError('Source image IDs are not unique')
    inventory.to_csv(out/'image_inventory.csv',index=False)
    annotations=pd.read_csv(PROJECT/'p_matrixs/similarity_matrix_onehot_new.csv')
    names=[s.strip().lower() for s in annotations.columns[1:]]
    original_mapping=json.loads((PROJECT/'concept2group/breast.json').read_text())
    mapping={k.lower():v for k,v in original_mapping.items()}
    feature=json.loads((PROJECT/'feature_data.json').read_text())
    for group,words in feature['feature_categories'].items():
        for word in words:
            if word.lower() in names:mapping[word.lower()]=group
    if any(n not in mapping for n in names): raise ContractError('Unmapped clinical concepts; require explicit mapping')
    groups={g:[i for i,n in enumerate(names) if mapping[n]==g] for g in sorted(set(mapping[n] for n in names))}
    evaluation={g:groups[g] for g in CATEGORIES}
    benign={x.lower() for x in feature['feature_classification']['Benign']};malignant={x.lower() for x in feature['feature_classification']['Malignant']}
    if benign&malignant:raise ContractError('Conflicting tendencies')
    tendencies=[-1 if n in benign else 1 if n in malignant else 0 for n in names]
    weights=json.loads((PROJECT/'revision_audit_20261106/四骨干主权重现存核对.json').read_text())
    aliases={'RN50':('resnet50','breast_rn50_9','resnet.layer4'), 'VGG19-BN':('vgg19_bn','breast_vgg19','features.51'),
             'EfficientNet-B0':('efficientnet_b0','breast_effb0','efficientnet.features.8'),'ViT-B':('vit_b','breast_vit_base_9','blocks.11.mlp.act')}
    models={}
    for row in weights:
        arch,alias,layer=aliases[row['model']]
        models[arch]=dict(alias=alias,layer=layer,weight=row['path'],sha256=row['sha256'])
    protocol=dict(version='X6-ABC-OOF-v1-20261106',primary_architecture='resnet50',architectures=['resnet50','efficientnet_b0','vgg19_bn','vit_b'],models=models,
        methods={'A':'all concepts jointly, nonnegative L1','B':'category regressions then equal average','C':'category regressions then nonnegative OOF-learned fusion'},
        lambda_grid=[0,1e-6,3e-6,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,.01,.03,.1,.3,1.],
        objective='weighted MSE/(2 sum sample weights) + lambda sum(nonnegative coefficients)',
        response_preprocessing='per-neuron mean/SD from the current fitting rows only; fold-specific for OOF; exported coefficients returned to raw response units',
        concept_preprocessing='original binary 0/1; no whitening, prevalence filter, pair transforms or outcome-dependent neuron filtering',
        intercept='unpenalized in every base regression and fusion; mapping intercept not added to case evidence',
        fusion='five patient-disjoint OOF predictions within the bootstrap training pool; same lambda as category regressions; OOF predictor columns standardized on training pool; refit category models on all sampled training patients',
        trial_budget_per_method=14,solver=dict(tol=1e-7,max_iter=20000),zero_tolerance_standardized_response=1e-8,
        training_resample_seeds=[202611060+i for i in range(10)],bootstrap_draws=2000,bootstrap_seed=20261106,
        primary_metric='macro_feature across the six declared BI-RADS categories',
        tuning='each method independently maximizes tuning macro_feature; ties lower tuning normalized reconstruction MSE then larger lambda',
        complexity_targets=[1,2,4,8,12,16,24,30],complexity_tolerance_absolute=.25,complexity_tolerance_relative=.05,
        complexity_selection='within max(0.25,0.05*target) concepts/neuron on fitting weights, select by the same tuning rule; otherwise unavailable',
        inference='LRP signed sum (spatial CNN / token ViT), per-image abs-sum normalized, fixed original predicted logit target; same cached scores for A/B/C',
        neuron_response='CNN spatial mean / ViT mean over all recorded tokens; all recorded dimensions retained',
        classifier_training='forbidden; frozen original weights',
        uncertainty='2000 paired test-patient bootstrap draws shared across methods and all ten fits; mean effects conditional on those fits; report fit mean/SD separately; marginal CIs unadjusted',
        test_access='fit and tuning lock for all architectures and repeats before mapping-derived test concept predictions or performance; frozen classifier responses/LRP may be cached earlier without test-reference use',
        vocabulary_names=names,fit_groups=groups,evaluation_groups=evaluation,tendencies=tendencies,
        extra_category_policy='all 30 inputs retained; composition is a seventh fit group and a secondary evaluation; primary macro remains the paper six categories',
        original_annotation= str(PROJECT/'p_matrixs/similarity_matrix_onehot_new.csv'),patient_identity_verified=False)
    dump(HERE/'protocol.draft.json',protocol)
    pd.DataFrame({'concept':names,'fit_group':[mapping[n] for n in names],'tendency':tendencies}).to_csv(out/'vocabulary.csv',index=False)
    pd.DataFrame(columns=['image_id','patient_id','center_id','lesion_id']).to_csv(out/'patient_map_TEMPLATE_HEADER_ONLY.csv',index=False)
    if args.image_as_patient:
        if not args.author_instruction:raise ContractError('Record the explicit author instruction for image-as-patient analysis')
        merged=inventory.copy();merged['patient_id']='image_case:'+merged.image_id
        merged['split']=merged.original_split.map({'train':'train','val':'tune','test':'test'})
        keys=set(annotations.iloc[:,0].astype(str).map(lambda s:Path(s).stem))
        merged['fit_eligible']=(merged.split=='train')&merged.image_id.isin(keys)
        validate_partition(merged,allow_byte_overlap=True)
        duplicate=merged[merged.sha256.isin(merged.groupby('sha256').filter(lambda d:d.split.nunique()>1).sha256)]
        duplicate.to_csv(out/'cross_split_identical_images_retained.csv',index=False)
        summaries=[]
        for a,b in [('train','tune'),('train','test'),('tune','test')]:
            groups=merged.groupby('sha256').split.agg(list)
            summaries.append(dict(splits=a+'-'+b,hash_groups=sum(a in v and b in v for v in groups),pairs=sum(v.count(a)*v.count(b) for v in groups)))
        pd.DataFrame(summaries).to_csv(out/'cross_split_duplicate_summary.csv',index=False)
        merged.to_csv(out/'manifest.csv',index=False)
        excluded=merged[(merged.split=='train')&~merged.fit_eligible].copy();excluded['reason']='missing whole concept annotation; retained in source split but unavailable for supervised fitting'
        excluded.to_csv(out/'fitting_unavailable.csv',index=False)
        protocol.update(version='X6-ABC-OOF-v1-author-image-units-20261106',observation_unit='image_case_author_assumed_patient',author_assumption_one_image_per_patient=True,
            author_instruction=args.author_instruction,allow_cross_split_identical_images=True,patient_identity_verified=False,
            patient_identity_scope='Each image is an analysis patient unit by explicit author instruction; real patient identities not independently verified.',
            split_policy='Retain every original train/val/test assignment; original val is tuning; fixed test297 remains intact.',
            missing_fitting_annotations='Whole annotation missing: keep source split row, mark fit_eligible false; do not zero-fill.',
            source_overlap_limitation='Known byte-identical images across original train/validation and train/test are retained by author instruction. Patient independence and an uncontaminated frozen-classifier test cohort are not established.')
        dump(HERE/'protocol.json',protocol);lock_sources(out)
        counts=merged.groupby('split').size().to_dict();counts['fitting_eligible']=int(merged.fit_eligible.sum())
        dump(out/'sample_counts.json',counts)
        dump(HERE/'status.json',dict(state='inputs_frozen_author_image_units',formal_fitting_started=False,sample_counts=counts,duplicates_retained=summaries))
        print('Frozen original splits under explicit author one-image-one-patient assumption:',counts);return
    if args.patient_map is None:
        dump(HERE/'status.json',dict(state='awaiting_real_patient_mapping',inventory_images=len(inventory),formal_fitting_started=False,
            reason='No verified real patient IDs; image IDs and the previous one-image-one-patient assumption are not accepted as verified IDs.',fixed_test_proposal='original test297, pending author confirmation'))
        print('Prepared draft and inventory; real-patient formal gate remains CLOSED.');return
    if not args.identity_note:raise ContractError('Require factual identity provenance in --identity-note')
    patients=pd.read_csv(args.patient_map,dtype=str)
    if not {'image_id','patient_id'}.issubset(patients) or patients.image_id.duplicated().any() or patients.patient_id.isna().any():raise ContractError('Invalid real patient map')
    if (patients.image_id==patients.patient_id).all():raise ContractError('Image IDs relabeled as patient IDs are not accepted')
    if 'center_id' in patients:
        if patients.center_id.isna().any():raise ContractError('Missing center IDs')
        patients['patient_id']=patients.center_id+':'+patients.patient_id
    merged=inventory.merge(patients[['image_id','patient_id']],on='image_id',how='left',validate='one_to_one')
    if merged.patient_id.isna().any():raise ContractError('Patient mapping must cover every source image')
    # Internal anonymized stable ID; no names/medical reports exported.
    merged.patient_id=merged.patient_id.map(lambda s:hashlib.sha256(('X6:'+s).encode()).hexdigest()[:24])
    if (merged.groupby('sha256').patient_id.nunique()>1).any():raise ContractError('Byte-identical images assigned different patients; resolve mapping first')
    merged['split']=merged.original_split.map({'train':'train','val':'tune','test':'test'})
    priority={'train':0,'tune':1,'test':2};level=merged.split.map(priority)
    maxlevel=merged.assign(level=level).groupby('patient_id').level.transform('max')
    keep=level==maxlevel
    removed=merged[~keep].copy();removed['reason']='patient present in a higher-priority fixed evaluation partition'
    merged=merged[keep].copy()
    # Missing whole annotations are unknown. Never zero-fill; fitting requires a row.
    keys=set(annotations.iloc[:,0].astype(str).map(lambda s:Path(s).stem))
    missing=(merged.split=='train')&~merged.image_id.isin(keys)
    removed=pd.concat([removed,merged[missing].assign(reason='missing whole concept annotation; unusable for supervised fitting')])
    merged=merged[~missing].copy();validate_partition(merged)
    if not set(inventory[inventory.original_split=='test'].image_id)==set(merged[merged.split=='test'].image_id):raise ContractError('Fixed test cohort changed')
    merged.to_csv(out/'manifest.csv',index=False);removed.to_csv(out/'exclusions.csv',index=False)
    pd.DataFrame({'split':merged.split}).value_counts().rename('images').to_csv(out/'sample_counts.csv')
    protocol['patient_identity_verified']=True;protocol['patient_identity_provenance']=args.identity_note
    protocol['patient_map_sha256']=sha(args.patient_map);protocol['patient_identity_scope']='author-supplied mapping; factual source recorded, not independently adjudicated'
    protocol['source_overlap_limitation']='Purging X6 explainer fitting/tuning cannot undo any original frozen classifier exposure to test patients; original overlap separately recorded.'
    dump(HERE/'protocol.json',protocol)
    lock_sources(out)
    dump(HERE/'status.json',dict(state='inputs_frozen',formal_fitting_started=False,patient_identity_provenance=args.identity_note))
    print('Patient-separated X6 inputs frozen. Original data untouched.')

if __name__=='__main__':main()
