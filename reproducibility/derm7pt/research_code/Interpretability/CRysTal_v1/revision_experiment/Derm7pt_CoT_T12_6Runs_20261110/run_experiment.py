from pathlib import Path
import os,subprocess,json,time
HERE=Path(__file__).resolve().parent
INFER='/export/home/wuyueting/miniconda3/envs/cot-qwen/bin/python'
SCORE='/export/home/wuyueting/miniconda3/envs/mae-wyt/bin/python'
def status(**kw):
 (HERE/'status.json').write_text(json.dumps(dict(updated=time.strftime('%Y-%m-%d %H:%M:%S'),**kw),indent=2))
workers=[]
for gpu,runs in [(3,'1,2'),(1,'3,4'),(7,'5,6')]:
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TORCHINDUCTOR_CACHE_DIR=str(HERE/f'runtime_cache/gpu_{gpu}'))
 log=(HERE/f'inference_gpu_{gpu}.log').open('a')
 proc=subprocess.Popen(['/export/software/singularity/3.6.1/bin/singularity','exec','--nv','--bind','/export:/export','/export/home/wuyueting/image_sif/ubuntu2204.sif',INFER,str(HERE/'worker.py'),'--runs',runs],env=env,stdout=log,stderr=subprocess.STDOUT)
 workers.append((gpu,runs,proc,log))
status(state='RUNNING',temperature=1.2,workers=[dict(gpu=g,runs=r,pid=p.pid) for g,r,p,l in workers])
while any(p.poll() is None for g,r,p,l in workers):time.sleep(10)
failed=[dict(gpu=g,runs=r,exit_code=p.returncode) for g,r,p,l in workers if p.returncode]
for g,r,p,l in workers:l.close()
if failed:
 status(state='INFERENCE_FAILED',failed=failed);raise SystemExit(1)
status(state='SCORING')
with (HERE/'scoring.log').open('w') as log:subprocess.run([SCORE,str(HERE/'score_verify.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
with (HERE/'comparison.log').open('w') as log:subprocess.run([SCORE,str(HERE/'compare_temperatures.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
status(state='COMPLETE',temperature=1.2,runs=6)
