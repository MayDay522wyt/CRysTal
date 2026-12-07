"""Complete the final validation-only family and strict-transfer training fits."""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
pending=[('phase2_breast_vit_b','phase2_neuron.py','breast:vit_b')]
pending += [('transfer_breast_'+arch,'prepare_transfer.py','breast:'+arch) for arch in ['resnet50','efficientnet_b0','vgg19_bn','vit_b']]
active={};finished={};last=0
while pending or active:
    while pending and len(active)<3:
        name,script,resource=pending.pop(0)
        log=open(HERE/(name+'.log'),'w')
        process=subprocess.Popen([sys.executable,str(HERE/script),'--resource',resource],cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
        active[name]=(process,log)
    for name,(process,log) in list(active.items()):
        code=process.poll()
        if code is not None:log.close();finished[name]=code;del active[name];print('Final preparation terminal',name,code,flush=True)
    status={'running':{name:p.pid for name,(p,log) in active.items()},'completed':finished,'pending':[x[0] for x in pending]}
    (HERE/'final_preparation_status.json').write_text(json.dumps(status,indent=2))
    if time.time()-last>=30:print(json.dumps(status),flush=True);last=time.time()
    if pending or active:time.sleep(1)
if any(code!=0 for code in finished.values()):raise SystemExit('A final preparation task failed; artifacts retained.')
