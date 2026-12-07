import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
JOINT=HERE.parent/'Joint4_Derm7pt_Breast_v1'
ALPHA=HERE.parent/'Alpha_Constraints_ReLU_20261109'
sys.path.insert(0,str(JOINT))
spec=importlib.util.spec_from_file_location('rank_rare_joint_data',JOINT/'joint_data.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
spec=importlib.util.spec_from_file_location('rank_rare_alpha_core',ALPHA/'alpha_core.py')
alpha_core=importlib.util.module_from_spec(spec);spec.loader.exec_module(alpha_core)
PLAN=json.loads((HERE/'plan.json').read_text())
VIEWS=[0,5,20]


def folder(view,repeat):
    return HERE/'fitting'/f'train_count_ge_{view}'/('full_pool' if repeat==-1 else f'repeat_{repeat}')


def mask_scores(scores,keep,groups):
    result=scores.copy()
    for members in groups.values():
        ix=np.asarray(members);allowed=keep[ix]
        assert allowed.any(),'An entire category would be excluded'
        block=scores[:,ix];floor=block.min(1)-np.maximum(np.ptp(block,axis=1),1.)
        result[:,ix]=np.where(allowed[None,:],block,floor[:,None])
    return result


def mapping(gw,gb,alpha,stats):
    return alpha_core.make_mapping(gw,gb,alpha,stats)


def scores(relevance,model,p):
    return mask_scores(relevance@model['weights'].T,model['keep_concepts'],p['evaluation_groups'])


def rank_key(row,reference,rule):
    vector=np.array([row['tune_'+metric] for metric in d.METRICS])
    if rule=='balanced':
        delta=vector-reference
        return (-delta.min(),-delta.mean(),*[-x for x in vector],row['mu'],row['candidate_id'])
    return (*[-x for x in vector],row['mu'],row['candidate_id'])
