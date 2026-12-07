"""Category regressions, out-of-fold fusion, and ranking inputs."""

import numpy as np


class ContractError(ValueError):
    pass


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


def fusion_statistics(q,y,weight):
    weight=weight/weight.sum()
    mean_y=np.average(y,axis=0,weights=weight)
    sd=np.sqrt(np.average((y-mean_y)**2,axis=0,weights=weight));sd=np.where(sd>1e-12,sd,1.)
    mean_q=np.einsum('n,ngk->gk',weight,q)
    x=(q-mean_q[None,:,:])/sd[None,None,:];target=(y-mean_y)/sd
    gram=np.einsum('n,ngk,nhk->kgh',weight,x,x,optimize=True)
    cross=np.einsum('n,ngk,nk->kg',weight,x,target,optimize=True)
    return dict(gram=gram,cross=cross,mean_y=mean_y,response_sd=sd,mean_q=mean_q)


def make_mapping(category_weights,category_bias,alpha,stats):
    weights=np.einsum('gck,gk->ck',category_weights,alpha)
    weights[weights/stats['response_sd'][None,:]<=1e-8]=0
    fusion_bias=stats['mean_y']-np.sum(stats['mean_q']*alpha,axis=0)
    intercept=fusion_bias+np.sum(category_bias*alpha,axis=0)
    return dict(weights=weights,intercept=intercept,fusion=alpha,fusion_intercept=fusion_bias)


def ranking_design(x,r,weights,folds,fw,alpha,groups,tendencies,keep):
    g=len(groups);k=r.shape[1];records=[];scale=[];counts=[]
    for j,(name,members) in enumerate(groups.items()):
        members=np.asarray(members);available=members[keep[members]];phi=[];feature_weight=[];tendency_weight=[]
        feature_cases=0.;tendency_cases=0.;excluded=0
        for i in range(len(x)):
            positive=members[x[i,members]>.5]
            assert len(positive)==1,'Derm7pt training categories must be one-hot'
            true=int(positive[0])
            if not keep[true]:excluded+=1;continue
            opponents=available[available!=true]
            if not len(opponents):continue
            opposite=opponents[np.asarray(tendencies)[opponents]!=tendencies[true]]
            feature_cases+=weights[i]
            if len(opposite):tendency_cases+=weights[i]
            for other in opponents:
                value=r[i]*(fw[folds[i],j,true]-fw[folds[i],j,other])
                phi.append(value)
                feature_weight.append(weights[i]/len(opponents))
                tendency_weight.append(weights[i]/len(opposite) if other in opposite else 0.)
        matrix=np.asarray(phi).reshape(-1,k);wf=np.asarray(feature_weight);wt=np.asarray(tendency_weight)
        wf=wf/(feature_cases*g) if feature_cases else wf
        wt=wt/(tendency_cases*g) if tendency_cases else wt
        baseline=matrix@alpha[j] if len(matrix) else np.array([])
        rms=np.sqrt(np.sum(wf*baseline**2)/wf.sum()) if wf.sum()>0 else 0.
        rms=float(rms) if rms>1e-8 else 1.
        records.append((matrix/rms,wf,wt));scale.append(rms)
        counts.append(dict(category=name,pairs=len(matrix),feature_case_weight=feature_cases,
            tendency_case_weight=tendency_cases,excluded_true_concept_active_cases=excluded,margin_RMS=rms))
    maximum=max(len(v[0]) for v in records)
    design=np.zeros((g,maximum,k));pw=np.zeros((2,g,maximum))
    for j,(matrix,wf,wt) in enumerate(records):
        design[j,:len(matrix)]=matrix;pw[0,j,:len(matrix)]=wt;pw[1,j,:len(matrix)]=wf
    return design,pw,np.asarray(scale),counts
