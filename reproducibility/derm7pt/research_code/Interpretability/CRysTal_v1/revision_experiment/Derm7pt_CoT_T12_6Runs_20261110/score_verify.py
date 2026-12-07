"""Independently parse and score ten real runs against fixed official and legacy labels."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,matthews_corrcoef
from openpyxl import Workbook

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/'revision_experiment/Derm7pt_CoT_5Runs_20261109'
FIT=ROOT/'revision_experiment/Derm7pt_Official_Refit_20261109'
METRICS=['Feature agreement','Tendency agreement','F1','MCC']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s):return ' '.join(str(s).strip().lower().split())
def parse(raw,schema):
    answer={k:None for k in schema}
    try:
        obj=json.loads(raw[raw.find('{'):raw.rfind('}')+1])
        if not isinstance(obj,dict):return answer
        obj={norm(k):v for k,v in obj.items()}
        for key,allowed in schema.items():
            val=obj.get(key)
            if isinstance(val,str):answer[key]={norm(v):v for v in allowed}.get(norm(val))
    except (ValueError,TypeError):pass
    return answer

def main():
    for name in ['input_lock.json']:
        for path,digest in json.loads((HERE/name).read_text()).items():assert sha(path)==digest,path
    plan=json.loads((HERE/'plan.json').read_text());assert plan['runs']==list(range(1,7))
    schema=json.loads((HERE/'schema.json').read_text())
    manifest=[json.loads(s) for s in (HERE/'manifest.jsonl').read_text().splitlines()]
    ids=[r['case_id'] for r in manifest];assert len(ids)==len(set(ids))==395
    for r in manifest:assert sha(r['image_path'])==r['image_sha256']
    vocabpath=ROOT/'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/inputs/vocabulary.csv'
    vocab=pd.read_csv(vocabpath);tendency=dict(zip(vocab.concept,vocab.tendency))
    npzpath=FIT/'results/fixed_test_predictions.npz'
    z=np.load(npzpath,allow_pickle=False)
    official=pd.DataFrame(z['reference_labels'],index=z['image_id'],columns=z['concepts']).loc[ids]
    legacy=pd.read_csv(OLD/'legacy_test_reference.csv').set_index('image_id').loc[ids]
    references={'official_corrected':official,'legacy':legacy}
    records={};rawlock={}
    for run in plan['runs']:
        folder=HERE/f'raw/run_{run}'
        path=folder/'all_cases.jsonl'
        rows=[json.loads(s) for s in path.read_text().splitlines()]
        assert [r['case_id'] for r in rows]==ids
        for batch_path in sorted(folder.glob('batch_*.json')):
            generation=json.loads(batch_path.read_text())['generation']
            assert generation=={k:plan[k] for k in ['temperature','top_p','top_k','max_new_tokens','batch_size']}
        batches=[r for p in sorted(folder.glob('batch_*.json')) for r in json.loads(p.read_text())['records']]
        assert batches==rows
        for i,r in enumerate(rows):
            assert r['run']==run and r['run_seed']==plan['run_seeds'][run-1]
            assert r['batch_seed']==r['run_seed']+10000*(i//plan['batch_size'])
            assert all(r[k]==manifest[i][k] for k in ['image_path','image_sha256','pred_label'])
            assert parse(r['raw_output'],schema)==r['parsed_prediction']
        records[run]=rows
        for p in folder.glob('*'):
            if p.is_file():rawlock[str(p)]=sha(p)
    (HERE/'raw_outputs_lock.json').write_text(json.dumps(rawlock,indent=2))
    out=HERE/'results';out.mkdir(exist_ok=False)
    runs=[];case_rows=[]
    for version,reference in references.items():
        for run,rows in records.items():
            hits=[];truth=[];pred=[];missing=0
            for r in rows:
                for category,concepts in schema.items():
                    positive=[c for c in concepts if reference.loc[r['case_id'],c]==1];assert len(positive)==1
                    chosen=r['parsed_prediction'][category]
                    h=int(chosen==positive[0]);y=int(tendency[positive[0]]==1);q=int(tendency.get(chosen,0)==1)
                    hits.append(h);truth.append(y);pred.append(q);missing+=chosen is None
                    case_rows.append(dict(label_version=version,run=run,case_id=r['case_id'],category=category,reference=positive[0],predicted=chosen,hit=h,y_true=y,y_pred=q))
            y=np.array(truth);q=np.array(pred)
            tp=int(((y==1)&(q==1)).sum());tn=int(((y==0)&(q==0)).sum())
            fp=int(((y==0)&(q==1)).sum());fn=int(((y==1)&(q==0)).sum())
            denom=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
            f=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
            m=(tp*tn-fp*fn)/denom if denom else 0.
            np.testing.assert_allclose([f,m],[f1_score(y,q),matthews_corrcoef(y,q)],atol=1e-14)
            runs.append(dict(label_version=version,Method='CoT',run=run,seed=plan['run_seeds'][run-1],n_cases=395,n_rows=2765,missing=missing,TP=tp,TN=tn,FP=fp,FN=fn,**dict(zip(METRICS,[float(np.mean(hits)),float((y==q).mean()),f,m]))))
    runs=pd.DataFrame(runs)
    summary=pd.DataFrame([dict(label_version=v,Method='CoT',Metric=m,N_runs=len(part),Mean=part[m].mean(),SD=part[m].std(ddof=1)) for v,part in runs.groupby('label_version') for m in METRICS])
    assert (summary.N_runs==6).all()
    runs.to_csv(out/'six_actual_runs.csv',index=False,float_format='%.17g')
    summary.to_csv(out/'mean_SD.csv',index=False,float_format='%.17g')
    pd.DataFrame(case_rows).to_csv(out/'case_category_decisions.csv.gz',index=False)
    wb=Workbook();wb.remove(wb.active)
    for name,frame in [('Six runs',runs),('Mean and SD',summary)]:
        ws=wb.create_sheet(name);ws.append(frame.columns.tolist())
        for row in frame.itertuples(index=False,name=None):ws.append(list(row))
        ws.freeze_panes='A2'
        for column in ws.columns:ws.column_dimensions[column[0].column_letter].width=24
    wb.save(out/'Derm7pt_CoT_T12_6Runs.xlsx')
    report=dict(status='PASS',actual_runs=6,new_runs=6,reused_verified_runs=0,cases_per_run=395,raw_outputs_independently_parsed=2370,all_runs_and_cases_retained=True,no_generated_errorbars=True,temperature=1.2,primary_reference='official_corrected',source_sha256={str(p):sha(p) for p in [npzpath,vocabpath,HERE/'plan.json',Path(__file__)]},missing_per_run=runs[runs.label_version=='official_corrected'].missing.tolist())
    (HERE/'verification.json').write_text(json.dumps(report,indent=2))
    print(summary.to_string(index=False));print('VERIFICATION PASS')
if __name__=='__main__':main()
