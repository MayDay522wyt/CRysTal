"""Frozen original classifiers and common CRP/Zennit LRP. No diagnostic training."""
import argparse,gc,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models,transforms
from PIL import Image
from prepare import HERE,PROJECT,dump,sha
from core import ContractError
sys.path.insert(0,str(PROJECT))

class FrozenB0(nn.Module):
    def __init__(self):
        super().__init__();self.efficientnet=models.efficientnet_b0(weights=None)
        self.efficientnet.classifier=nn.Linear(1280,2);self.dropout=nn.Dropout(.3)
    def forward(self,x):return self.dropout(self.efficientnet(x))

class FrozenDermBCE(nn.Module):
    """Equivalent two-class logits for the original single-logit BCE network."""
    def __init__(self,base):
        super().__init__()
        old=base.fc
        head=nn.Linear(old.in_features,2)
        with torch.no_grad():
            head.weight.copy_(torch.cat([-.5*old.weight,.5*old.weight],dim=0))
            head.bias.copy_(torch.cat([-.5*old.bias,.5*old.bias],dim=0))
        base.fc=head
        self.base=base
    def forward(self,x):
        return self.base(x)

def load_model(arch,spec,device):
    if sha(spec['weight'])!=spec['sha256']:raise ContractError('Original weight checksum mismatch')
    import models_rn
    norm=None
    transform=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.22]*3,[.08]*3)])
    if spec.get('alias')=='derm7pt_rn50_v2_bce':
        base=models.resnet50(weights=None);base.fc=nn.Linear(base.fc.in_features,1)
        base.load_state_dict(torch.load(spec['weight'],map_location='cpu'),strict=True)
        model=FrozenDermBCE(base)
        transform=transforms.Compose([transforms.Resize(int(224*1.15)),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    elif arch in ['resnet50','vgg19_bn']:model=torch.load(spec['weight'],map_location='cpu')
    elif arch=='efficientnet_b0':
        model=FrozenB0();model.load_state_dict(torch.load(spec['weight'],map_location='cpu'),strict=True)
    elif arch=='vit_b':
        import data_utils,models_vit
        model=models_vit.vit_base_patch16(num_classes=2,global_pool=True)
        model.load_state_dict(torch.load(spec['weight'],map_location='cpu')['model'],strict=True)
        model=data_utils.patch_vit_attn_mask_compat(model)
        transform,norm=data_utils.seperate_norm_and_others(data_utils.get_resnet_imagenet_preprocess())
    else:raise ContractError('Unknown architecture')
    model.eval().requires_grad_(False);model=model.to(device)
    if spec['layer'] not in dict(model.named_modules()):raise ContractError('Target layer missing')
    return model,transform,norm

def state_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def pool(value,activation):
    if value.ndim==4:return value.mean((2,3)) if activation else value.sum((2,3))
    if value.ndim==3:return value.mean(1) if activation else value.sum(1)
    if value.ndim==2:return value
    raise ContractError('Unsupported layer tensor')

def extract_batch(model,x,layer):
    from crp.attribution import CondAttribution
    from zennit.composites import EpsilonPlusFlat
    recorded=[];hook=dict(model.named_modules())[layer].register_forward_hook(lambda m,i,o:recorded.append(o.detach().clone()))
    try:
        with torch.no_grad():logits=model(x)
    finally:hook.remove()
    if len(recorded)!=1 or logits.shape!=(len(x),2):raise ContractError('Unexpected forward execution')
    conditions=[{'y':[int(t)]} for t in logits.argmax(1).tolist()]
    # All four prespecified layers are after the last downstream BN.
    # Keep the ORIGINAL network/first-convolution context (Flat is upstream),
    # and avoid changing raw responses by fusing upstream BN in float32.
    result=CondAttribution(model)(x.detach().clone().requires_grad_(True),conditions,composite=EpsilonPlusFlat(),record_layer=[layer])
    torch.testing.assert_close(result.prediction.detach(),logits,rtol=2e-4,atol=2e-5)
    torch.testing.assert_close(result.activations[layer].detach(),recorded[0],rtol=2e-4,atol=2e-5)
    a=pool(recorded[0],True);r=pool(result.relevances[layer].detach(),False)
    if not all(torch.isfinite(v).all() for v in [logits,a,r]):raise ContractError('Nonfinite model/LRP outputs')
    denom=r.abs().sum(1,keepdim=True);zero=(denom==0).flatten();r=r/denom.clamp_min(1e-12)
    return [v.cpu().numpy() for v in [a,r,logits,zero]]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cpu');parser.add_argument('--architecture',default='all')
    parser.add_argument('--batch-size',type=int,default=8);parser.add_argument('--smoke-only',action='store_true');parser.add_argument('--smoke-label');parser.add_argument('--cuda-memory-fraction',type=float,default=.25);args=parser.parse_args()
    protocol_path=HERE/('protocol.json' if (HERE/'protocol.json').exists() else 'protocol.draft.json')
    protocol=json.loads(protocol_path.read_text());inventory=pd.read_csv(HERE/'inputs/image_inventory.csv')
    requested=protocol['architectures'] if args.architecture=='all' else [args.architecture]
    torch.manual_seed(20261106);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.device.startswith('cuda'):
        if not 0<args.cuda_memory_fraction<=1:raise ContractError('Invalid GPU memory fraction')
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction,device=torch.device(args.device))
    out=HERE/('technical_smoke' if args.smoke_only else 'features');out.mkdir(exist_ok=True)
    if args.smoke_label:
        if not args.smoke_only or not args.smoke_label.isidentifier():raise ContractError('Smoke label must be a simple identifier')
        out=out/args.smoke_label;out.mkdir(exist_ok=False)
    for arch in requested:
        spec=protocol['models'][arch];started=time.time();model,transform,norm=load_model(arch,spec,args.device);before=state_hash(model)
        frame=inventory.iloc[:1] if args.smoke_only else inventory
        if (out/(arch+'.npz')).exists():raise ContractError('Refusing to overwrite existing feature cache')
        arrays=[[],[],[],[]]
        try:
            for start in range(0,len(frame),args.batch_size):
                batch=frame.iloc[start:start+args.batch_size];images=[]
                for row in batch.itertuples():
                    if sha(row.path)!=row.sha256:raise ContractError('Source image changed')
                    with Image.open(row.path) as image:images.append(transform(image.convert('RGB')))
                x=torch.stack(images).to(args.device)
                if norm is not None:x=norm(x)
                for target,value in zip(arrays,extract_batch(model,x,spec['layer'])):target.append(value)
                print(arch,min(start+len(batch),len(frame)),len(frame),flush=True)
                if start%64==0:dump(out/'progress.json',dict(architecture=arch,completed=min(start+len(batch),len(frame)),total=len(frame),state='extracting_frozen_responses_and_LRP'))
            if state_hash(model)!=before:raise ContractError('Frozen model state changed')
            aa,rr,ll,zz=[np.concatenate(v) for v in arrays]
            np.savez_compressed(out/(arch+'.npz'),image_id=frame.image_id.to_numpy(dtype=str),activations=aa,relevance=rr,logits=ll,zero_lrp=zz)
            dump(out/(arch+'.json'),dict(state='technical_smoke_pass' if args.smoke_only else 'features_complete',architecture=arch,layer=spec['layer'],model_sha256=spec['sha256'],state_unchanged=True,images=len(frame),neurons=aa.shape[1],inventory_sha256=sha(HERE/'inputs/image_inventory.csv'),feature_sha256=sha(out/(arch+'.npz')),source_protocol_sha256=sha(protocol_path),zero_lrp_images=int(zz.sum()),wall_seconds=time.time()-started,scientific_result=not args.smoke_only))
        except Exception as e:
            dump(out/(arch+'_failure_'+str(time.time_ns())+'.json'),dict(state='technical_failure',error=repr(e),scientific_result=False));raise
        finally:
            del model;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':main()
