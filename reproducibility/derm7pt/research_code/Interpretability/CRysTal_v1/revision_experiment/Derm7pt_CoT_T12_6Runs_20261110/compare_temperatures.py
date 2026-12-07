from pathlib import Path
import json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'Derm7pt_CoT_10Runs_20261110'
old=pd.read_csv(OLD/'results/ten_actual_runs.csv');old=old[old.run<=6]
new=pd.read_csv(HERE/'results/six_actual_runs.csv')
metrics=['Feature agreement','Tendency agreement','F1','MCC'];rows=[]
for version in ['official_corrected','legacy']:
 a=old[old.label_version==version].sort_values('run');b=new[new.label_version==version].sort_values('run');assert list(a.seed)==list(b.seed)
 for metric in metrics:
  rows.append(dict(label_version=version,metric=metric,n=6,old_temperature=.7,new_temperature=1.2,old_mean=a[metric].mean(),new_mean=b[metric].mean(),mean_change=(b[metric].to_numpy()-a[metric].to_numpy()).mean(),old_SD=a[metric].std(ddof=1),new_SD=b[metric].std(ddof=1),old_variance=a[metric].var(ddof=1),new_variance=b[metric].var(ddof=1),variance_ratio=b[metric].var(ddof=1)/a[metric].var(ddof=1)))
result=pd.DataFrame(rows);result.to_csv(HERE/'results/temperature_comparison.csv',index=False)
changed=[]
for run in range(1,7):
 a=[json.loads(s) for s in (OLD/f'raw/run_{run}/all_cases.jsonl').read_text().splitlines()];b=[json.loads(s) for s in (HERE/f'raw/run_{run}/all_cases.jsonl').read_text().splitlines()]
 assert [r['case_id'] for r in a]==[r['case_id'] for r in b]
 changed.append(dict(run=run,changed_categories=sum(x['parsed_prediction'][k]!=y['parsed_prediction'][k] for x,y in zip(a,b) for k in x['parsed_prediction']),total_categories=395*7,missing_categories=sum(v is None for r in b for v in r['parsed_prediction'].values())))
pd.DataFrame(changed).to_csv(HERE/'results/output_change_counts.csv',index=False)
print(result.to_string(index=False));print(pd.DataFrame(changed).to_string(index=False))
