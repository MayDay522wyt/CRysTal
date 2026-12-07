"""Small convex nonnegative fusion constraints, with explicit KKT checks."""
import numpy as np
from scipy.optimize import minimize


def unconstrained(h,c):
    try:
        value=np.linalg.solve(h,c[...,None])[...,0]
        if np.isfinite(value).all():return value
    except np.linalg.LinAlgError:pass
    return np.stack([np.linalg.lstsq(a,b,rcond=1e-12)[0] for a,b in zip(h,c)])


def kkt(h,c,a,lower,upper):
    residual=c-np.einsum('kij,kj->ki',h,a)
    projected=a-np.clip(a+residual,lower,upper)
    return abs(projected).max(1)/np.maximum(1.,abs(c).max(1))


def box_qp(h,c,lower=0.,upper=np.inf,tol=1e-8):
    h=np.asarray(h,float);c=np.asarray(c,float)
    a=np.clip(unconstrained(h,c),lower,upper)
    diagonal=np.diagonal(h,axis1=1,axis2=2)
    bad=kkt(h,c,a,lower,upper)>tol
    residual=c-np.einsum('kij,kj->ki',h,a)
    for iteration in range(1000):
        if not bad.any():break
        for j in range(c.shape[1]):
            value=np.where(diagonal[:,j]>1e-15,
                np.clip(a[:,j]+residual[:,j]/np.maximum(diagonal[:,j],1e-15),lower,upper),a[:,j])
            delta=np.where(bad,value-a[:,j],0.);a[:,j]+=delta
            residual-=h[:,:,j]*delta[:,None]
        if iteration%10==0:
            residual=c-np.einsum('kij,kj->ki',h,a)
            bad=kkt(h,c,a,lower,upper)>tol
    polished=0
    for neuron in np.flatnonzero(kkt(h,c,a,lower,upper)>tol):
        hh,cc=h[neuron],c[neuron]
        result=minimize(lambda x:.5*x@hh@x-cc@x,a[neuron],jac=lambda x:hh@x-cc,
            bounds=[(lower,None if np.isinf(upper) else upper)]*len(cc),method='SLSQP',
            options={'ftol':1e-15,'maxiter':3000})
        a[neuron]=np.clip(result.x,lower,upper);polished+=1
    error=kkt(h,c,a,lower,upper)
    assert np.isfinite(a).all() and error.max()<=1e-7,('QP KKT failed',error.max())
    return a,dict(max_KKT=float(error.max()),polished_neurons=polished,nonnegative=True)


def fusion_statistics(q,y,weight):
    weight=weight/weight.sum()
    mean_y=np.average(y,axis=0,weights=weight)
    sd=np.sqrt(np.average((y-mean_y)**2,axis=0,weights=weight));sd=np.where(sd>1e-12,sd,1.)
    mean_q=np.einsum('n,ngk->gk',weight,q)
    x=(q-mean_q[None,:,:])/sd[None,None,:];target=(y-mean_y)/sd
    gram=np.einsum('n,ngk,nhk->kgh',weight,x,x,optimize=True)
    cross=np.einsum('n,ngk,nk->kg',weight,x,target,optimize=True)
    return dict(gram=gram,cross=cross,mean_y=mean_y,response_sd=sd,mean_q=mean_q)


def constrained(stats,family,strength):
    gram=stats['gram'];cross=stats['cross'];g=cross.shape[1];scale=strength/g
    if family in ['ridge_one','ridge_ReLU_alpha']:
        h=gram+scale*np.eye(g)[None,:,:];c=cross+scale
    elif family=='variance_penalty':
        h=gram+scale*(np.eye(g)-np.ones((g,g))/g)[None,:,:];c=cross
    elif family=='bounded_one':
        h=gram;c=cross
    else:raise ValueError(family)
    if family=='ridge_ReLU_alpha':
        raw=unconstrained(h,c);alpha=np.maximum(raw,0.)
        qa=dict(unconstrained_gradient_max=float(abs(np.einsum('kij,kj->ki',h,raw)-c).max()),
                clipped_fraction=float((raw<0).mean()),not_a_constrained_optimum=True)
    else:
        alpha,qa=box_qp(h,c,max(0.,1-strength) if family=='bounded_one' else 0.,
                        1+strength if family=='bounded_one' else np.inf)
    return alpha.T,qa


def make_mapping(category_weights,category_bias,alpha,stats):
    weights=np.einsum('gck,gk->ck',category_weights,alpha)
    weights[weights/stats['response_sd'][None,:]<=1e-8]=0
    fusion_bias=stats['mean_y']-np.sum(stats['mean_q']*alpha,axis=0)
    intercept=fusion_bias+np.sum(category_bias*alpha,axis=0)
    return dict(weights=weights,intercept=intercept,fusion=alpha,fusion_intercept=fusion_bias)


def similarity(alpha):
    mean=alpha.mean(0);sd=alpha.std(0)
    cv=np.divide(sd,mean,out=np.zeros_like(sd),where=mean>1e-12)
    return dict(alpha_mean=float(alpha.mean()),alpha_std_between_groups_mean=float(sd.mean()),
        alpha_CV_mean=float(cv.mean()),alpha_CV_p95=float(np.quantile(cv,.95)),
        alpha_min=float(alpha.min()),alpha_max=float(alpha.max()),alpha_zero_fraction=float((alpha==0).mean()))


def readout_scores(relevance,weights):
    signed=relevance@weights.T
    return {'signed_LRP':signed,'ReLU_LRP':np.maximum(relevance,0.)@weights.T,
            'ReLU_concept':np.maximum(signed,0.)}


def guard_key(row,reference):
    metrics=['macro_tendency','macro_feature','macro_MCC','macro_F1']
    if any(row['tune_'+name]<reference[name]-1e-12 for name in metrics):return None
    return priority_key(row)


def priority_key(row):
    metrics=['macro_tendency','macro_feature','macro_MCC','macro_F1']
    return (*[-row['tune_'+name] for name in metrics],
            int(row['readout']!='signed_LRP'),row['strength'],row['candidate_id'])
