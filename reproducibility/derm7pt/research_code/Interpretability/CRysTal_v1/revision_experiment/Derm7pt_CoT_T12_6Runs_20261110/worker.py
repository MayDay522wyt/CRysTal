"""Actual local Qwen inference, with atomic batches and all raw outputs retained."""
from pathlib import Path
import argparse,hashlib,json,os,random,time
import numpy as np
import torch
from PIL import Image

HERE=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def check():
    for p,digest in json.loads((HERE/'input_lock.json').read_text()).items():assert sha(p)==digest,p


def norm(s):return ' '.join(str(s).strip().lower().split())


def parse(raw,schema):
    parsed={key:None for key in schema};error=None
    try:
        start=raw.find('{');end=raw.rfind('}')
        value=json.loads(raw[start:end+1])
        assert isinstance(value,dict)
        value={norm(k):v for k,v in value.items()}
        for key,allowed in schema.items():
            proposed=value.get(key)
            if not isinstance(proposed,str):continue
            mapping={norm(v):v for v in allowed}
            parsed[key]=mapping.get(norm(proposed))
    except (ValueError,AssertionError,TypeError) as e:error=type(e).__name__
    return parsed,error


def prompt(label,schema):
    fields='\n'.join(json.dumps(key)+': '+json.dumps(values,ensure_ascii=False) for key,values in schema.items())
    return ('You are assisting with dermoscopic image documentation. '
        'A frozen black-box classifier has already predicted '+json.dumps(label)+'. '
        'Do not change or re-decide that diagnosis. Describe the visible findings in the image; '
        'do not invent a finding solely because of the classifier label.\n'
        'Return exactly one JSON object. Use every key below, and choose exactly one verbatim string '
        'from the corresponding allowed list. Do not add other keys, explanations, reasoning text or markdown.\n'+fields)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--runs',default='',help='Disjoint execution shard, e.g.1,2,3; no generation changes')
    args=ap.parse_args()
    check();plan=json.loads((HERE/'plan.json').read_text());schema=json.loads((HERE/'schema.json').read_text())
    name='smoke_training_manifest.jsonl' if args.smoke else 'manifest.jsonl'
    rows=[json.loads(s) for s in (HERE/name).read_text().splitlines() if s.strip()]
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.75,0)
    print('LOADING LOCAL MODEL',plan['model'],flush=True);started=time.monotonic()
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(plan['model'],dtype=torch.bfloat16,
        device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
    processor=AutoProcessor.from_pretrained(plan['model'],local_files_only=True)
    processor.tokenizer.padding_side='left'
    print('MODEL READY',round(time.monotonic()-started,2),flush=True)
    runs=[0] if args.smoke else ([int(v) for v in args.runs.split(',')] if args.runs else plan['runs'])
    assert args.smoke or (len(set(runs))==len(runs) and set(runs)<=set(plan['runs']))
    all_files=[]
    for run in runs:
        folder=HERE/('smoke' if args.smoke else f'raw/run_{run}');folder.mkdir(parents=True,exist_ok=True)
        base_seed=12345 if args.smoke else plan['run_seeds'][run-1]
        for bi,start in enumerate(range(0,len(rows),plan['batch_size'])):
            part=rows[start:start+plan['batch_size']];dest=folder/f'batch_{bi:03d}.json'
            if dest.exists():
                saved=json.loads(dest.read_text());assert [r['case_id'] for r in saved['records']]==[r['case_id'] for r in part]
                all_files.append(dest);continue
            seed=base_seed+10000*bi;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            images=[];texts=[]
            for item in part:
                with Image.open(item['image_path']) as im:images.append(im.convert('RGB'))
                messages=[{'role':'user','content':[{'type':'image','image':item['image_path']},
                    {'type':'text','text':prompt(item['pred_label'],schema)}]}]
                texts.append(processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True))
            inputs=processor(text=texts,images=images,padding=True,return_tensors='pt').to('cuda:0')
            with torch.inference_mode():
                outputs=model.generate(**inputs,do_sample=True,temperature=plan['temperature'],top_p=plan['top_p'],
                    top_k=plan['top_k'],max_new_tokens=plan['max_new_tokens'])
            generated=outputs[:,inputs['input_ids'].shape[1]:]
            decoded=processor.batch_decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            records=[]
            for item,raw in zip(part,decoded):
                prediction,error=parse(raw,schema)
                records.append(dict(item,run=run,run_seed=base_seed,batch_index=bi,batch_seed=seed,
                    raw_output=raw,parsed_prediction=prediction,parse_error=error))
            data=dict(records=records,input_lock_sha256=sha(HERE/'input_lock.json'),
                generation={k:plan[k] for k in ['temperature','top_p','top_k','max_new_tokens','batch_size']})
            temporary=dest.with_suffix('.tmp');temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2));temporary.replace(dest)
            all_files.append(dest)
            print('RUN',run,'CASES',min(start+len(part),len(rows)),'/',len(rows),
                'VALID_FIELDS',sum(sum(v is not None for v in r['parsed_prediction'].values()) for r in records),
                'SECONDS',round(time.monotonic()-started,1),flush=True)
        actual=[r for p in sorted(folder.glob('batch_*.json')) for r in json.loads(p.read_text())['records']]
        assert len(actual)==len(rows) and len({r['case_id'] for r in actual})==len(rows)
        (folder/'all_cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in actual))
        if args.smoke:
            assert all(sum(v is not None for v in r['parsed_prediction'].values())==7 for r in actual),'Training-only format check failed'
    check()
    if not args.smoke:
        for run in runs:all_files.append(HERE/f'raw/run_{run}/all_cases.jsonl')
        lockname='raw_outputs_lock.json' if runs==plan['runs'] else 'raw_outputs_lock_runs_'+'_'.join(map(str,runs))+'.json'
        (HERE/lockname).write_text(json.dumps({str(p):sha(p) for p in all_files},indent=2))
        print('RAW INFERENCE RUNS LOCKED',runs,flush=True)


if __name__=='__main__':main()
