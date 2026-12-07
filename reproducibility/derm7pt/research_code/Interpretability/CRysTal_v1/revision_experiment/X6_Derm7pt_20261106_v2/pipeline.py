"""Sequential locked Derm7pt experiment; stop on any technical failure."""
import json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
stages=[('fit',['run.py','fit']),('evaluate',['run.py','evaluate']),
        ('support_self_test',['exact_sparsity.py','--self-test']),('exact_support',['exact_sparsity.py']),
        ('finalize',['finalize.py']),('verify_primary',['verify_final.py']),
        ('verify_support',['verify_supplement.py']),('plot',['plot.py'])]
for name,args in stages:
    (HERE/'pipeline_progress.json').write_text(json.dumps(dict(stage=name,state='running'))+'\n')
    print('START',name,flush=True)
    with (HERE/(name+'.log')).open('w') as stream:
        result=subprocess.run([sys.executable,str(HERE/args[0]),*args[1:]],stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        (HERE/'pipeline_progress.json').write_text(json.dumps(dict(stage=name,state='technical_failure',exit_code=result.returncode))+'\n')
        raise SystemExit(result.returncode)
    print('DONE',name,flush=True)
(HERE/'pipeline_progress.json').write_text(json.dumps(dict(state='analysis_and_render_complete_QA_pending'))+'\n')
