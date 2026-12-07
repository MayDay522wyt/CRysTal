"""Run independent cache-only architecture jobs, retaining resumable segments."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
jobs=['Derm7pt:resnet50','breast:resnet50','breast:efficientnet_b0','breast:vgg19_bn','breast:vit_b']
try: cores=len(os.sched_getaffinity(0))
except AttributeError: cores=os.cpu_count() or 2
limit=min(4,max(1,cores//2))
pending=jobs.copy();active={};completed={};last=0
while pending or active:
    while pending and len(active)<limit:
        job=pending.pop(0)
        log=open(HERE/('bank_'+job.replace(':','_')+'.log'),'w')
        process=subprocess.Popen([sys.executable,str(HERE/'prepare_banks.py'),'--resource',job],cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
        active[job]=(process,log)
    for job,(process,log) in list(active.items()):
        code=process.poll()
        if code is not None:
            log.close();completed[job]=code;del active[job];print('Bank worker terminal',job,code,flush=True)
    status={'concurrency':limit,'threads_per_worker':2,'running':{job:p.pid for job,(p,log) in active.items()},'completed':completed,'pending':pending}
    (HERE/'parallel_bank_status.json').write_text(json.dumps(status,indent=2))
    if time.time()-last>=30:print(json.dumps(status),flush=True);last=time.time()
    if pending or active:time.sleep(1)
if any(completed[job]!=0 for job in jobs):raise SystemExit('Some bank workers failed; completed segments retained.')
subprocess.run([sys.executable,str(HERE/'prepare_banks.py'),'--assemble-only'],cwd=HERE,check=True)
