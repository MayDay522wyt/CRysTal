from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,matthews_corrcoef
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'revision_experiment/Derm7pt_Official_Refit_20261109/results'
z=np.load(SOURCE/'fixed_test_predictions.npz',allow_pickle=False)
vocab=pd.read_csv(ROOT/'revision_experiment/Derm7pt_LE_nonnegLE_CRysTal_search_20261106/inputs/vocabulary.csv')
assert vocab.concept.tolist()==z['concepts'].tolist()
tendency=vocab.tendency.to_numpy()
groups=[np.flatnonzero(vocab.fit_group.eq(g)) for g in z['categories']]
truth=np.stack([ix[z['reference_labels'][:,ix].argmax(1)] for ix in groups],axis=1)
y=(tendency[truth]==1)
reps=np.flatnonzero(z['repeats']>=0);assert len(reps)==10
boot=np.load(ROOT/'revision_experiment/Derm7pt_Rank_Rare_20261109/results/bootstrap_draws.npz',allow_pickle=False)
np.testing.assert_array_equal(boot['case_ids'],z['image_id']);counts=boot['counts']
METRICS=['Feature agreement','Tendency agreement','F1','MCC']
def rates(h,t,n,p,f):
 total=t+n+p+f;fd=2*t+p+f;md=np.sqrt((t+p)*(t+f)*(n+p)*(n+f))
 return np.stack([h/total,(t+n)/total,np.divide(2*t,fd,out=np.zeros_like(t,dtype=float),where=fd>0),np.divide(t*n-p*f,md,out=np.zeros_like(t,dtype=float),where=md>0)],axis=-1)
rows=[];boots={};points={}
for vi,variant in enumerate(z['variants']):
 values=[];draws=[]
 for ri in reps:
  top=z['top_concept_index'][ri,vi];pred=(tendency[top]==1)
  arrays=[(top==truth).sum(1),(y&pred).sum(1),((~y)&(~pred)).sum(1),((~y)&pred).sum(1),(y&(~pred)).sum(1)]
  value=rates(*[np.asarray(a.sum(),float) for a in arrays]);values.append(value)
  np.testing.assert_allclose(value[2:],[f1_score(y.ravel(),pred.ravel()),matthews_corrcoef(y.ravel(),pred.ravel())],atol=1e-14)
  rows.append(dict(variant=variant,repeat=int(z['repeats'][ri]),**dict(zip(METRICS,value))))
  draws.append(rates(*[counts@a.astype(float) for a in arrays]))
 points[variant]=np.asarray(values);boots[variant]=np.mean(draws,axis=0)
runs=pd.DataFrame(rows);runs.to_csv(OUT/'all_runs_pooled.csv',index=False)
summary=pd.DataFrame([dict(variant=k,metric=m,n=10,mean=a[:,j].mean(),SD=a[:,j].std(ddof=1)) for k,a in points.items() for j,m in enumerate(METRICS)])
summary.to_csv(OUT/'mean_SD_pooled.csv',index=False)
comparison=[]
for variant in ['CR_response_only','CR_aux_tendency_first','CR_aux_balanced']:
 for baseline in ['LE_fixed','CR_response_only']:
  if variant==baseline:continue
  delta=points[variant]-points[baseline];bd=boots[variant]-boots[baseline]
  for j,m in enumerate(METRICS):
   ci=np.quantile(bd[:,j],[.025,.975]);sim=np.quantile(bd[:,j],[.00625,.99375])
   comparison.append(dict(variant=variant,baseline=baseline,metric=m,mean_difference=delta[:,j].mean(),positive_runs=int((delta[:,j]>1e-12).sum()),CI95_low=ci[0],CI95_high=ci[1],four_metric_interval_low=sim[0],four_metric_interval_high=sim[1]))
pd.DataFrame(comparison).to_csv(OUT/'conditional_paired_intervals.csv',index=False)
report=dict(status='PASS_RECOMPUTATION',all10_repeats_retained=True,no_new_model_selection=True,baseline_is_original_greedy_LE=False,baseline_definition='signed L1, not original greedy LE',inference_scope='Exploratory image-bootstrap intervals conditional on ten existing fixed fits; previously inspected test set',sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE/'fixed_test_predictions.npz',Path(__file__)]})
(OUT/'verification.json').write_text(json.dumps(report,indent=2))
print(summary.to_string(index=False))
print(pd.DataFrame(comparison).query("variant=='CR_aux_tendency_first' and baseline=='CR_response_only'").to_string(index=False))
