"""Wait for specific bank workers, then tune each remaining frozen resource."""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
pending=['breast:resnet50','breast:efficientnet_b0','breast:vit_b'];active={};complete={};last=0
while pending or active:
    try: bank=json.loads((HERE/'parallel_bank_status.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):time.sleep(1);continue
    failed=[job for job in pending if job in bank['completed'] and bank['completed'][job]!=0]
    if failed:raise SystemExit('Bank failed: '+','.join(failed))
    ready=[job for job in pending if bank['completed'].get(job)==0]
    for job in ready:
        if len(active)>=2:break
        pending.remove(job)
        log=open(HERE/('develop_'+job.replace(':','_')+'.log'),'w')
        process=subprocess.Popen([sys.executable,str(HERE/'develop.py'),'--resource',job],cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
        active[job]=(process,log)
    for job,(process,log) in list(active.items()):
        code=process.poll()
        if code is not None:log.close();complete[job]=code;del active[job];print('Tuning worker terminal',job,code,flush=True)
    status={'running':{job:p.pid for job,(p,log) in active.items()},'completed':complete,'pending_banks_or_slot':pending}
    (HERE/'parallel_development_status.json').write_text(json.dumps(status,indent=2))
    if time.time()-last>=30:print(json.dumps(status),flush=True);last=time.time()
    if pending or active:time.sleep(1)
if any(code!=0 for code in complete.values()):raise SystemExit('A tuning worker failed; results retained.')
