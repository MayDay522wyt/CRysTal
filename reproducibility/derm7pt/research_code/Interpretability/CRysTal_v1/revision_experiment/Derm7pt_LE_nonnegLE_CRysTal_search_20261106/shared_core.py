"""Positive L1 regression, patient OOF stacking and paired evaluation for X6.
No classifier optimization. Objective: weighted MSE/2 + lambda*sum(beta).
"""
import numpy as np

class ContractError(ValueError):
    pass

def validate_partition(frame,allow_byte_overlap=False):
    required={'image_id','patient_id','split','path','sha256'}
    if not required.issubset(frame): raise ContractError('Missing manifest columns')
    if frame[list(required)].isna().any().any() or frame.image_id.duplicated().any():
        raise ContractError('Missing identifiers or repeated image_id')
    if set(frame.split)!={'train','tune','test'}: raise ContractError('Need train/tune/test')
    for key in ['patient_id']+([] if allow_byte_overlap else ['sha256']):
        if (frame.groupby(key).split.nunique()>1).any(): raise ContractError(key+' crosses partitions')

def moments(y,w):
    mean=np.average(y,axis=0,weights=w)
    sd=np.sqrt(np.average((y-mean)**2,axis=0,weights=w))
    return mean,np.where(sd>1e-12,sd,1.)

def polish_positive_qp(gram,cross,start,tolerance):
    """Deterministic active-set solution of the SAME positive quadratic objective."""
    x=start.copy();active=x>1e-14
    for _ in range(500):
        if active.any():
            ix=np.flatnonzero(active);z=np.zeros_like(x)
            z[ix]=np.linalg.lstsq(gram[np.ix_(ix,ix)],cross[ix],rcond=1e-13)[0]
            bad=active&(z<=0)
            if bad.any():
                ratios=np.divide(x[bad],x[bad]-z[bad],out=np.zeros(bad.sum()),where=(x[bad]-z[bad])>0)
                step=min(1.,float(ratios.min()));x=x+step*(z-x)
                drop=active&(x<=1e-14);x[drop]=0;active[drop]=False
                continue
            x=z
        gradient=cross-gram@x
        violation=np.where(x>0,np.abs(gradient),np.maximum(gradient,0))
        if violation.max()<=tolerance:return x
        candidates=np.where(~active,gradient,-np.inf)
        j=int(np.argmax(candidates))
        if candidates[j]<=tolerance:break
        active[j]=True
    # Rank-deficient positive designs can have several optimal coefficient
    # vectors. Retain the identical objective and verify KKT after SLSQP too.
    from scipy.optimize import minimize
    result=minimize(lambda v:.5*v@gram@v-cross@v,x,
        jac=lambda v:gram@v-cross,bounds=[(0,None)]*len(x),method='SLSQP',
        options=dict(ftol=1e-16,maxiter=5000))
    x=np.maximum(result.x,0);gradient=cross-gram@x
    if np.max(np.where(x>1e-12,np.abs(gradient),np.maximum(gradient,0)))>tolerance:
        raise ContractError('Active-set/SLSQP polishing failed original KKT tolerance')
    x[x<=1e-12]=0
    return x

def positive_gram(gram,cross,alpha,tol=1e-7,max_iter=20000):
    """Shared or neuron-specific designs; exact zeros, unpenalized intercept.
    gram[P,P] or gram[K,P,P], cross[P,K]; beta[P,K].
    """
    gram=np.asarray(gram,dtype=float);cross=np.asarray(cross,dtype=float)
    if alpha<0 or not np.isfinite(gram).all() or not np.isfinite(cross).all(): raise ContractError('Invalid regression inputs')
    p,k=cross.shape;batched=gram.ndim==3
    if gram.shape!=((k,p,p) if batched else (p,p)): raise ContractError('Gram shape mismatch')
    beta=np.zeros_like(cross);r=cross.copy()
    diag=np.diagonal(gram,axis1=-2,axis2=-1).T if batched else np.diag(gram)[:,None]
    valid=diag>1e-14;scale=np.maximum(1.,np.abs(cross).max(0))
    for it in range(min(max_iter,1000)):
        for j in range(p):
            new=np.where(valid[j],np.maximum(0,beta[j]+(r[j]-alpha)/np.maximum(diag[j],1e-14)),0)
            delta=new-beta[j];beta[j]=new
            r-=(gram[:,:,j].T if batched else gram[:,j,None])*delta[None,:]
        if it%5==0 or it==max_iter-1:
            r=cross-(np.einsum('kij,jk->ik',gram,beta) if batched else gram@beta)
            grad=r-alpha
            violation=np.max(np.where(beta>0,np.abs(grad),np.maximum(grad,0))*valid,axis=0)/scale
            if np.all(violation<=tol): return beta,dict(iterations=it+1,max_relative_kkt=float(violation.max()),converged=True)
    failed=np.flatnonzero(violation>tol)
    for k0 in failed:
        g=gram[k0] if batched else gram
        beta[:,k0]=polish_positive_qp(g,cross[:,k0]-alpha,beta[:,k0],tol*scale[k0])
    r=cross-(np.einsum('kij,jk->ik',gram,beta) if batched else gram@beta)
    grad=r-alpha;violation=np.max(np.where(beta>0,np.abs(grad),np.maximum(grad,0))*valid,axis=0)/scale
    if np.any(violation>tol):raise ContractError('Polished positive L1 KKT mismatch: '+str(violation.max()))
    return beta,dict(iterations=it+1,max_relative_kkt=float(violation.max()),converged=True,polished_columns=len(failed),algorithm='coordinate descent plus active-set polishing, unchanged objective')

def prepare_regression(x,y,weights):
    if np.sum(weights)<=0 or np.any(weights<0): raise ContractError('Invalid fitting weights')
    w=weights/np.sum(weights);xm=np.average(x,axis=0,weights=w);ym,ys=moments(y,w)
    xc=x-xm;yc=(y-ym)/ys
    return dict(gram=xc.T@(w[:,None]*xc),cross=xc.T@(w[:,None]*yc),xm=xm,ym=ym,ys=ys)

def solve_regression(plan,alpha,**solver):
    beta,qa=positive_gram(plan['gram'],plan['cross'],alpha,**solver)
    raw=beta*plan['ys'][None,:]
    return raw,plan['ym']-plan['xm']@raw,qa

def regression(x,y,weights,alpha,**solver):
    return solve_regression(prepare_regression(x,y,weights),alpha,**solver)

def fusion_regression(oof,y,weights,alpha,**solver):
    w=weights/np.sum(weights);xm=np.einsum('n,ngk->gk',w,oof)
    xs=np.sqrt(np.einsum('n,ngk->gk',w,(oof-xm[None,:,:])**2));xs=np.where(xs>1e-12,xs,1.)
    ym,ys=moments(y,w);xc=(oof-xm[None,:,:])/xs[None,:,:];yc=(y-ym)/ys
    gram=np.einsum('n,ngk,nhk->kgh',w,xc,xc,optimize=True)
    cross=np.einsum('n,ngk,nk->gk',w,xc,yc,optimize=True)
    beta,qa=positive_gram(gram,cross,alpha,**solver)
    raw=beta*ys[None,:]/xs
    return raw,ym-np.sum(xm*raw,axis=0),qa

def patient_draw(patient_ids,seed):
    ids=np.asarray(patient_ids).astype(str);unique=np.unique(ids);rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))
    active=np.flatnonzero(counts)
    if len(active)<5: raise ContractError('Too few sampled patients for five folds')
    order=rng.permutation(active);fold=np.full(len(unique),-1,dtype=int);fold[order]=np.arange(len(order))%5
    idx=np.searchsorted(unique,ids)
    return counts[idx].astype(float),fold[idx],dict(zip(unique,counts.tolist())),dict(zip(unique,fold.tolist()))

def prepare_three(x,y,weights,folds,groups):
    flat=[j for ix in groups.values() for j in ix]
    if sorted(flat)!=list(range(x.shape[1])) or len(flat)!=len(set(flat)): raise ContractError('Groups must partition every concept')
    if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ContractError('Nonfinite fitting data')
    used=weights>0;x=x[used];y=y[used];weights=weights[used];folds=folds[used]
    if set(folds)!=set(range(5)): raise ContractError('Need exactly five patient folds')
    plan=dict(x=x,y=y,weights=weights,groups=groups,joint=prepare_regression(x,y,weights),category_plans={})
    for name,ix in groups.items():
        category=dict(full=prepare_regression(x[:,ix],y,weights),folds=[])
        for f in range(5):
            tr=folds!=f;hold=~tr
            category['folds'].append((hold,prepare_regression(x[tr][:,ix],y[tr],weights[tr])))
        plan['category_plans'][name]=category
    return plan

def solve_three(plan,alpha,zero_tolerance=1e-8,**solver):
    x=plan['x'];y=plan['y'];weights=plan['weights'];groups=plan['groups']
    wa,ba,qa=solve_regression(plan['joint'],alpha,**solver);diagnostics=[dict(stage='A',**qa)]
    gw=[];gb=[];oof=np.zeros((len(x),len(groups),y.shape[1]))
    for g,(name,ix) in enumerate(groups.items()):
        category=plan['category_plans'][name]
        wg,bg,qg=solve_regression(category['full'],alpha,**solver)
        expanded=np.zeros_like(wa);expanded[ix]=wg;gw.append(expanded);gb.append(bg)
        diagnostics.append(dict(stage='full_'+name,**qg))
        for f,(hold,fold_plan) in enumerate(category['folds']):
            wf,bf,qf=solve_regression(fold_plan,alpha,**solver)
            oof[hold,g]=x[hold][:,ix]@wf+bf
            diagnostics.append(dict(stage=name+'_fold'+str(f),**qf))
    fusion,fb,qf=fusion_regression(oof,y,weights,alpha,**solver)
    diagnostics.append(dict(stage='OOF_fusion',**qf));gw=np.stack(gw);gb=np.stack(gb)
    wb=gw.mean(0);bb=gb.mean(0);wc=(gw*fusion[:,None,:]).sum(0);bc=fb+(gb*fusion).sum(0)
    _,scale=moments(y,weights);result={}
    for name,w,b in [('A',wa,ba),('B',wb,bb),('C',wc,bc)]:
        w=w.copy();w[w/scale[None,:]<=zero_tolerance]=0
        result[name]=dict(weights=w,intercept=b,fusion=np.ones_like(fusion)/len(groups) if name=='B' else fusion if name=='C' else np.empty((0,y.shape[1])),nnz_per_neuron=np.count_nonzero(w,axis=0),diagnostics=diagnostics)
    result['C'].update(category_weights=gw,category_intercepts=gb,fusion_intercept=fb)
    return result

def fit_three(x,y,weights,folds,groups,alpha,zero_tolerance=1e-8,**solver):
    return solve_three(prepare_three(x,y,weights,folds,groups),alpha,zero_tolerance,**solver)

def case_statistics(scores,labels,groups,tendencies):
    if scores.shape!=labels.shape or not np.isfinite(scores).all(): raise ContractError('Invalid/missing case scores')
    n=len(scores);g=len(groups);tend=np.asarray(tendencies)
    hit=np.full((n,g),np.nan);truth=hit.copy();pred=np.zeros((n,g));top=np.zeros((n,g),int);neutral=np.zeros((n,g),bool)
    for j,ix in enumerate(groups.values()):
        ix=np.asarray(ix);ref=labels[:,ix];known=np.isfinite(ref).all(1);positive=np.nan_to_num(ref)>.5
        chosen=ix[np.argmax(scores[:,ix],axis=1)];top[:,j]=chosen
        eligible=known&positive.any(1);hit[eligible,j]=labels[np.arange(n)[eligible],chosen[eligible]]>.5
        benign=(positive&(tend[ix]==-1)).any(1);malignant=(positive&(tend[ix]==1)).any(1)
        valid=known&(benign^malignant);truth[valid,j]=malignant[valid]
        # SI's binary definition: y_pred=I(top1 is malignant); neutral is 0.
        pred[:,j]=tend[chosen]==1;neutral[:,j]=tend[chosen]==0
    return dict(feature=hit,truth=truth,pred=pred,top=top,neutral=neutral)

def performance(stats,weights=None):
    n,g=stats['feature'].shape;w=np.ones(n) if weights is None else np.asarray(weights)
    feature=stats['feature'];valid=np.isfinite(feature);den=(valid*w[:,None]).sum(0)
    per=np.divide((np.nan_to_num(feature)*w[:,None]).sum(0),den,out=np.full(g,np.nan),where=den>0)
    y=stats['truth'];p=stats['pred'];v=np.isfinite(y);ww=w[:,None]*v;y=np.nan_to_num(y)
    tp=(ww*y*p).sum(0);tn=(ww*(1-y)*(1-p)).sum(0);fp=(ww*(1-y)*p).sum(0);fn=(ww*y*(1-p)).sum(0)
    total=tp+tn+fp+fn
    with np.errstate(divide='ignore',invalid='ignore'):
        acc=(tp+tn)/total
        f1=np.divide(2*tp,2*tp+fp+fn,out=np.zeros(g),where=(2*tp+fp+fn)>0)
        md=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        mcc=np.divide(tp*tn-fp*fn,md,out=np.zeros(g),where=md>0)
    f1[total==0]=np.nan;mcc[total==0]=np.nan
    # np.mean intentionally makes missing categories unavailable, never drops them.
    return dict(macro_feature=float(np.mean(per)),micro_feature=float((np.nan_to_num(feature)*w[:,None]).sum()/den.sum()) if den.sum() else np.nan,
                macro_tendency=float(np.mean(acc)),macro_F1=float(np.mean(f1)),macro_MCC=float(np.mean(mcc)))

def reconstruction(x,y,mapping):
    known=np.isfinite(x).all(1)&np.isfinite(y).all(1)
    if not known.any(): raise ContractError('No reconstruction-evaluable cases')
    estimate=x[known]@mapping['weights']+mapping['intercept'];actual=y[known]
    mse=((estimate-actual)**2).mean(0);var=((actual-actual.mean(0))**2).mean(0)
    defined=var>1e-12;r2=np.full(len(mse),np.nan);r2[defined]=1-mse[defined]/var[defined]
    return dict(MSE=float(mse.mean()),R2=float(r2[defined].mean()) if defined.any() else np.nan,reconstruction_cases=int(known.sum()),
        R2_neurons_defined=int(defined.sum()),R2_neurons_undefined=int((~defined).sum()),MSE_by_neuron=mse,R2_by_neuron=r2)

def paired_bootstrap(stats_c,stats_o,patient_ids,draws=2000,seed=20261106):
    """Test-patient uncertainty conditional on all fixed training-resample fits.
    Every test draw is shared by all methods and ALL repeated fits.
    """
    if len(stats_c)!=len(stats_o): raise ContractError('Unpaired fitting repeats')
    ids=np.asarray(patient_ids).astype(str);unique=np.unique(ids);index=np.searchsorted(unique,ids)
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=draws)[:,index]
    metrics=['macro_feature','macro_tendency','macro_F1','macro_MCC'];values=np.full((draws,len(stats_c),4),np.nan)
    point=np.array([[performance(c)[m]-performance(o)[m] for m in metrics] for c,o in zip(stats_c,stats_o)])
    for b,w in enumerate(weights):
        for r,(c,o) in enumerate(zip(stats_c,stats_o)):
            pc=performance(c,w);po=performance(o,w);values[b,r]=[pc[m]-po[m] for m in metrics]
    if all('squared_error' in s for s in stats_c+stats_o):
        # Vectorized reconstruction uncertainty, sharing exactly the same
        # patient draws. Response variance is common to C and its comparator.
        mask=np.asarray(stats_c[0]['reconstruction_mask'],bool)
        for s in stats_c+stats_o:
            if not np.array_equal(mask,s['reconstruction_mask']):raise ContractError('Unpaired reconstruction denominator')
        w=weights*mask[None,:];den=w.sum(1)
        wn=np.divide(w,den[:,None],out=np.zeros_like(w,dtype=float),where=den[:,None]>0)
        response=stats_c[0]['response']
        variance=wn@(response**2)-(wn@response)**2
        original_variance=response[mask].var(0);original_defined=original_variance>1e-12
        defined=variance>1e-12
        auxiliary=np.full((draws,len(stats_c),2),np.nan);points=[]
        for r,(c,o) in enumerate(zip(stats_c,stats_o)):
            delta=c['squared_error']-o['squared_error']
            mse_neuron=wn@delta
            auxiliary[:,r,0]=(wn@delta.mean(1))
            ratio=np.divide(-mse_neuron,variance,out=np.zeros_like(variance),where=defined)
            auxiliary[:,r,1]=np.divide(ratio.sum(1),defined.sum(1),out=np.full(draws,np.nan),where=defined.sum(1)>0)
            auxiliary[den==0,r,:]=np.nan
            avg=delta[mask].mean(0)
            points.append([avg.mean(),np.mean(-avg[original_defined]/original_variance[original_defined]) if original_defined.any() else np.nan])
        values=np.concatenate([values,auxiliary],axis=2);point=np.concatenate([point,np.asarray(points)],axis=1)
        metrics+=['MSE','R2']
    report=[]
    for j,name in enumerate(metrics):
        average=values[:,:,j].mean(1);finite=np.isfinite(average)
        ci=np.quantile(average[finite],[.025,.975]) if finite.mean()>=.95 else [np.nan,np.nan]
        report.append(dict(metric=name,paired_mean=float(point[:,j].mean()),paired_SD=float(point[:,j].std(ddof=1)) if len(point)>1 else np.nan,
          ci95_low=float(ci[0]),ci95_high=float(ci[1]),valid_draws=int(finite.sum()),draws=draws,
          scope='test_patient_bootstrap_conditional_on_fixed_training_resamples',multiplicity_adjusted=False))
    return report,values
