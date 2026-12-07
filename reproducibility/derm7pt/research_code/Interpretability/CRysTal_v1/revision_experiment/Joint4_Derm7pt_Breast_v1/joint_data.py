"""Read frozen Derm7pt/breast resources and original paired draws."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DERM = PROJECT / 'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106'
DERM_NNLS = PROJECT / 'revision_experiment/Derm7pt_NNLS_fusion_correction_20261108'
BREAST = PROJECT / 'revision_experiment/X6_20261106'
sys.path.insert(0, str(DERM))
from search import load_inputs as load_derm, check_hashes, signed_mapping
import shared_core as stable_core
sys.path.insert(0, str(BREAST))
spec = importlib.util.spec_from_file_location('breast_original_run_for_joint4', BREAST / 'run.py')
breast_run = importlib.util.module_from_spec(spec); spec.loader.exec_module(breast_run)
breast_core = breast_run.__dict__['prepare_three'].__globals__

METRICS = ['macro_tendency','macro_feature','macro_MCC','macro_F1']
RESOURCES = [('Derm7pt','resnet50'), *[('breast', arch) for arch in ['resnet50','efficientnet_b0','vgg19_bn','vit_b']]]
METHODS = ['LE_L1','nonnegative_LE','CRysTal_L1_fusion','CRysTal_NNLS_fusion']


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):h.update(block)
    return h.hexdigest()


def load_resource(dataset, architecture):
    if dataset == 'Derm7pt':
        p,m,z,a,r = load_derm()
        tr = m.split.eq('train').to_numpy()
        model = p['model']
    else:
        p,m,z = breast_run.require_inputs()
        a,r = breast_run.cache(architecture,p,m)
        tr = breast_run.fitting_mask(m)
        model = p['models'][architecture]
    assert sha(model['weight']) == model['sha256'], 'Diagnostic weight changed'
    return p,m,z,a,r,tr


def get_draw(dataset, manifest, train, repeat):
    if repeat >= 0:
        path = DERM / 'fitting' / f'repeat_{repeat}' / 'draw.csv' if dataset == 'Derm7pt' else BREAST / 'fitting' / f'draw_{repeat}.csv'
        draw = pd.read_csv(path,dtype={'patient_id':str}).set_index('patient_id')
        weight = draw.multiplicity.reindex(manifest.loc[train,'patient_id']).to_numpy(float)
        fold = draw.fold.reindex(manifest.loc[train,'patient_id']).to_numpy(int)
        assert np.isfinite(weight).all()
        return weight,fold,path
    ids = manifest.loc[train,'patient_id'].to_numpy(str)
    unique,index = np.unique(ids,return_inverse=True)
    order = np.random.default_rng(20261106).permutation(len(unique))
    folds = np.empty(len(unique),int);folds[order] = np.arange(len(unique)) % 5
    return np.ones(len(ids)),folds[index],None


def archive_rows(dataset,architecture):
    if dataset == 'Derm7pt':
        rows = pd.read_csv(DERM_NNLS / 'all_raw_tuning_candidates.csv')
        rows['method'] = rows.method.replace({'CRysTal':'CRysTal_L1_fusion'})
        return rows
    frames = []
    for repeat in range(10):
        frame = pd.read_csv(BREAST / 'fitting' / architecture / f'repeat_{repeat}' / 'tuning_candidates.csv')
        frame = frame[frame.method.isin(['A','C'])].copy()
        frame['method'] = frame.method.replace({'A':'nonnegative_LE','C':'CRysTal_L1_fusion'})
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)


def raw_statistics(scores,labels,p):
    stats = stable_core.case_statistics(scores,labels,p['evaluation_groups'],p['tendencies'])
    values = stable_core.performance(stats)
    assert all(np.isfinite(values[k]) for k in METRICS), 'Missing fixed evaluation category'
    return values


def baseline_choice(frame):
    return frame.sort_values(['tune_macro_feature','tune_normalized_MSE','lambda'],
                              ascending=[False,True,False],kind='stable').iloc[0]
