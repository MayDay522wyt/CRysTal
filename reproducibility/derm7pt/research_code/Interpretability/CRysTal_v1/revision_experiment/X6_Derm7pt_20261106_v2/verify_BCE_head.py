"""Analytic relevance check at the original linear head, before full extraction."""
import json,sys
import numpy as np
import pandas as pd
import torch
from PIL import Image
from prepare import HERE,dump
from extract import load_model,extract_batch,state_hash

def main():
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.2)
    p=json.loads((HERE/'protocol.json').read_text());m=pd.read_csv(HERE/'inputs/manifest.csv')
    previous=np.load(HERE.with_name('X6_Derm7pt_20261106')/'features/resnet50.npz')
    pred=dict(zip(previous['image_id'],previous['logits'].argmax(1)))
    train=m[m.split=='train'];cases=[]
    for target in [0,1]:cases.append(train[train.image_id.map(pred)==target].iloc[0])
    model,transform,norm=load_model('resnet50',p['models']['resnet50'],'cuda:0');before=state_hash(model)
    batch=[]
    for row in cases:
        with Image.open(row.path) as image:batch.append(transform(image.convert('RGB')))
    x=torch.stack(batch).cuda();a,r,logits,zero=extract_batch(model,x,p['models']['resnet50']['layer'])
    original=torch.load(p['models']['resnet50']['weight'],map_location='cpu')
    weight=original['fc.weight'].numpy().ravel();bias=float(original['fc.bias'][0]);z=a@weight+bias
    sigmoid=1/(1+np.exp(-z));prob=torch.softmax(torch.tensor(logits),dim=1)[:,1].numpy()
    np.testing.assert_allclose(prob,sigmoid,atol=1e-5,rtol=1e-5)
    assert logits.argmax(1).tolist()==[0,1]
    expected=a.astype(float)*weight[None,:];expected*=np.array([-1,1])[:,None]
    expected/=np.abs(expected).sum(1,keepdims=True)
    np.testing.assert_allclose(r,expected,atol=1e-7,rtol=1e-4)
    cosine=np.sum(r*expected,axis=1)/(np.linalg.norm(r,axis=1)*np.linalg.norm(expected,axis=1))
    assert np.all(cosine>.99999) and state_hash(model)==before and not zero.any()
    dump(HERE/'verification/BCE_explicit_head_analytic_check.json',dict(state='PASS',training_images=[str(c.image_id) for c in cases],
        predicted_classes=[0,1],BCE_probability_max_abs_error=float(np.max(np.abs(prob-sigmoid))),
        normalized_relevance_max_abs_error=float(np.max(np.abs(r-expected))),cosine_to_signed_linear_contribution=cosine.tolist(),
        frozen_state_unchanged=True,not_a_study_case_selection=True))
    print('PASS: probability equivalence and predicted-class relevance signs for BOTH classes')

if __name__=='__main__':main()
