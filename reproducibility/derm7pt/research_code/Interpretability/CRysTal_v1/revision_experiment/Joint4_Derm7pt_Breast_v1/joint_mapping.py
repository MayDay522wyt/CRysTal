"""Small score transforms, guarded multi-metric selection, and partial calibration."""
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import expit
import joint_data as d


def moments(values,weight):
    mean=np.average(values,axis=0,weights=weight)
    sd=np.sqrt(np.average((values-mean)**2,axis=0,weights=weight))
    return mean,np.where(sd>1e-12,sd,1.)


def training_fine_stats(raw_train,unit_train,labels,weight,groups):
    scale=np.ones(raw_train.shape[1]);prior=np.zeros(raw_train.shape[1])
    for ix in groups.values():
        block=raw_train[:,ix]
        mean=np.average(block.mean(1),weights=weight)
        variance=np.average(((block-mean)**2).mean(1),weights=weight)
        scale[ix]=np.sqrt(variance) if variance>1e-24 else 1.
        counts=(labels[:,ix]*weight[:,None]).sum(0)
        prior[ix]=(counts+1)/(counts.sum()+len(ix))
    m0,s0=moments(raw_train,weight);m1,s1=moments(unit_train,weight)
    return {'group_scale':scale,'prior':prior,'mean0':m0,'sd0':s0,'mean1':m1,'sd1':s1}


def fine_scores(raw,unit,stats,q,alpha,eta):
    mean,sd=stats['mean'+str(q)],stats['sd'+str(q)]
    alternative=((unit if q else raw)-mean)/sd+eta*np.log(stats['prior'])
    return (1-alpha)*(raw/stats['group_scale'])+alpha*alternative


def fine_mapping(base,response_sd,stats,q,alpha,eta):
    alternative=base/response_sd[None,:] if q else base
    mean,sd=stats['mean'+str(q)],stats['sd'+str(q)]
    weights=(1-alpha)*(base/stats['group_scale'][:,None])+alpha*(alternative/sd[:,None])
    bias=alpha*(-mean/sd+eta*np.log(stats['prior']))
    return weights,bias


def binary_reference(raw,groups,tendencies):
    tendency=np.asarray(tendencies)
    return np.column_stack([tendency[np.asarray(ix)[raw[:,ix].argmax(1)]]==1 for ix in groups.values()])


def margins(raw,groups,tendencies):
    tendency=np.asarray(tendencies)
    columns=[]
    for ix in groups.values():
        ix=np.asarray(ix);positive=ix[tendency[ix]==1];negative=ix[tendency[ix]!=1]
        assert len(positive)>0 and len(negative)>0
        columns.append(raw[:,positive].max(1)-raw[:,negative].max(1))
    return np.column_stack(columns)


def constrain_branch(fine,positive,groups,tendencies):
    result=fine.copy();tendency=np.asarray(tendencies)
    for j,ix in enumerate(groups.values()):
        ix=np.asarray(ix);allowed=(tendency[ix][None,:]==1)==positive[:,j,None]
        values=fine[:,ix];floor=values.min(1)-np.maximum(np.ptp(values,axis=1),1.)
        result[:,ix]=np.where(allowed,values,floor[:,None])
    return result


def logistic_objective(v,x,y,w,rho):
    logit=v[0]*x+v[1];residual=expit(logit)-y
    loss=np.sum(w*(np.logaddexp(0,logit)-y*logit))+rho*v[0]**2/2
    gradient=np.array([w@(residual*x)+rho*v[0],w@residual])
    return float(loss),gradient


def fit_logistic(x,y,weight,rho):
    weight=weight/weight.sum();probability=float(weight@y)
    if probability<=0 or probability>=1:
        a=1. if rho is None else 0.
        b=-x.max()-40 if probability<=0 else -x.min()+40
        return a,float(b),{'KKT':0.,'constant_target':True}
    if rho is None:
        b=brentq(lambda v:weight@expit(x+v)-probability,-x.max()-40,-x.min()+40,xtol=1e-12)
        return 1.,float(b),{'KKT':float(abs(weight@(expit(x+b)-y))),'constant_target':False}
    result=minimize(logistic_objective,[1.,np.log(probability/(1-probability))],args=(x,y,weight,rho),
        jac=True,method='L-BFGS-B',bounds=[(0,None),(None,None)],
        options={'maxiter':2000,'gtol':1e-10,'ftol':1e-15,'maxls':80})
    loss,grad=logistic_objective(result.x,x,y,weight,rho)
    kkt=max(abs(grad[1]),abs(grad[0]) if result.x[0]>1e-10 else max(-grad[0],0))
    if kkt>1e-7:
        result=minimize(logistic_objective,result.x,args=(x,y,weight,rho),jac=True,method='L-BFGS-B',
            bounds=[(0,None),(None,None)],options={'maxiter':3000,'gtol':1e-12,'ftol':1e-15,'maxls':100,'maxcor':30})
        loss,grad=logistic_objective(result.x,x,y,weight,rho)
        kkt=max(abs(grad[1]),abs(grad[0]) if result.x[0]>1e-10 else max(-grad[0],0))
    assert np.isfinite(result.x).all() and kkt<=1e-7,kkt
    return float(result.x[0]),float(result.x[1]),{'KKT':float(kkt),'constant_target':False,'objective':loss}


def fit_class_recipe(raw_train,labels,weight,p,rho):
    margin=margins(raw_train,p['evaluation_groups'],p['tendencies'])
    truth=d.stable_core.case_statistics(raw_train,labels,p['evaluation_groups'],p['tendencies'])['truth']
    groups=margin.shape[1]
    mean=np.zeros(groups);sd=np.ones(groups);aa=np.ones(groups);bb=np.zeros(groups);qa=[];count=0
    for j in range(groups):
        known=np.isfinite(truth[:,j]);ww=weight*known
        if ww.sum()<=0:
            qa.append({'category':list(p['evaluation_groups'])[j],'no_known_training_target':True,'KKT':0.});continue
        mean[j],sd[j]=moments(margin[:,j],ww)
        y=np.nan_to_num(truth[:,j])
        aa[j],bb[j],entry=fit_logistic((margin[:,j]-mean[j])/sd[j],y,ww,rho)
        qa.append({'category':list(p['evaluation_groups'])[j],'known_weight':float(ww.sum()),**entry})
        count+=1 if rho is None else 2
    return {'mean':mean,'sd':sd,'a':aa,'b':bb,'coefficient_count':count},qa


def partial_branch(raw,p,parameters,shrink):
    original=binary_reference(raw,p['evaluation_groups'],p['tendencies'])
    margin=margins(raw,p['evaluation_groups'],p['tendencies'])
    plain=margin/parameters['sd']
    calibrated=(margin-parameters['mean'])/parameters['sd']*parameters['a']+parameters['b']
    mixed=(1-shrink)*plain+shrink*calibrated
    return np.where(mixed>0,True,np.where(mixed<0,False,original))


def metric_vector(values,prefix=''):
    return np.array([float(values[prefix+key]) for key in d.METRICS])


def guarded_key(values,own,envelope,coefficient_count,complexity,strength,identifier):
    vector=metric_vector(values)
    if not np.all(vector>=own-1e-12):return None
    gain=vector-envelope
    return (-float(gain.min()),-float(gain.mean()),int(coefficient_count),int(complexity),float(strength),identifier)


def apply_mapping(relevance,mapping,p):
    fine=relevance@mapping['fine_weights'].T+mapping['fine_bias']
    mode=str(mapping['mode'])
    if mode=='direct':return fine
    raw=relevance@mapping['coarse_weights'].T
    if mode=='preserve':positive=binary_reference(raw,p['evaluation_groups'],p['tendencies'])
    elif mode=='partial':
        parameters={key:mapping['class_'+key] for key in ['mean','sd','a','b']}
        positive=partial_branch(raw,p,parameters,float(mapping['shrink']))
    else:raise ValueError(mode)
    return constrain_branch(fine,positive,p['evaluation_groups'],p['tendencies'])
