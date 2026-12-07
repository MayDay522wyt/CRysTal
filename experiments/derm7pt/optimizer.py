"""Bounded fusion optimization with projected gradient checks."""

import numpy as np
import torch
from scipy.optimize import minimize


class Objective:
    def __init__(self,design,mus,target_indices,tau=.01,device='cpu'):
        self.device=device;self.dtype=torch.float64
        def tensor(value):return torch.as_tensor(value,dtype=self.dtype,device=device)
        self.h=tensor(design['gram']);self.c=tensor(design['cross'].T)
        self.reference=tensor(design['alpha_reference']);self.phi=tensor(design['ranking_features'])
        self.pw=tensor(design['ranking_pair_weights'][target_indices]);self.mu=tensor(np.asarray(mus))
        self.scale=self.reference.shape[1]/(1+self.mu);self.tau=tau
        self.shape=(len(mus),*self.reference.shape)

    def evaluate(self,flat):
        a=torch.as_tensor(np.asarray(flat).reshape(self.shape),dtype=self.dtype,device=self.device)
        g,k=self.reference.shape
        ha=torch.einsum('kgh,bhk->bgk',self.h,a)
        delta=a-self.reference[None,:,:]
        response=(.5*(a*ha).sum((1,2))-(a*self.c).sum((1,2)))/k
        anchor=self.tau/(2*g*k)*(delta**2).sum((1,2))
        margin=torch.einsum('gpk,bgk->bgp',self.phi,a)
        soft=torch.nn.functional.softplus(1-margin)
        ranking=(self.pw*soft).sum((1,2))
        gradient=(ha-self.c[None,:,:])/k+self.tau/(g*k)*delta
        factor=-self.pw*torch.sigmoid(1-margin)*self.mu[:,None,None]
        gradient+=torch.einsum('bgp,gpk->bgk',factor,self.phi)
        value=response+anchor+self.mu*ranking
        scaled=(value*self.scale).sum()
        grad=gradient*self.scale[:,None,None]
        return float(scaled.cpu()),grad.cpu().numpy().ravel(),value.cpu().numpy(),gradient.cpu().numpy()


def solve(design,mus,target_indices,tau=.01,device='cpu',maxiter=1500):
    objective=Objective(design,mus,target_indices,tau,device)
    initial=np.broadcast_to(np.clip(design['alpha_reference'],0,2),objective.shape).copy().ravel()
    calls=0
    def fun(value):
        nonlocal calls
        calls+=1;f,g,_,_=objective.evaluate(value);return f,g
    result=minimize(fun,initial,jac=True,method='L-BFGS-B',bounds=[(0.,2.)]*len(initial),
        options={'maxiter':maxiter,'gtol':1e-6,'ftol':1e-14,'maxls':50,'maxcor':10})
    _,_,value,gradient=objective.evaluate(result.x)
    alpha=result.x.reshape(objective.shape)
    # Check gradients in K times the original unscaled objective, not the batched scaling.
    scaled_gradient=gradient*objective.shape[-1]
    residual=alpha-np.clip(alpha-scaled_gradient,0,2)
    error=abs(residual).max((1,2))
    report=dict(success=bool(result.success),message=str(result.message),iterations=int(result.nit),function_calls=calls,
        max_projected_KKT=float(error.max()),per_model_KKT=error.tolist(),per_model_objective=value.tolist(),device=device)
    return alpha,report


def refined_solve(design,mus,targets,tau=.01,device='cpu',maxiter=1500):
    alpha,report=solve(design,mus,targets,tau,device,maxiter)
    report['initial_solver_report']=dict(report)
    for index in np.flatnonzero(np.asarray(report['per_model_KKT'])>3e-5):
        obj=Objective(design,[mus[index]],[targets[index]],tau,device)
        def fun(value):
            f,g,_,_=obj.evaluate(value);return f,g
        result=minimize(fun,alpha[index].ravel(),jac=True,method='L-BFGS-B',bounds=[(0.,2.)]*alpha[index].size,
            options={'maxiter':3000,'gtol':1e-7,'ftol':0.,'maxls':100,'maxcor':20})
        _,_,value,gradient=obj.evaluate(result.x)
        aa=result.x.reshape(obj.shape)[0]
        residual=aa-np.clip(aa-gradient[0]*aa.shape[-1],0,2)
        error=float(abs(residual).max())
        alpha[index]=aa;report['per_model_KKT'][index]=error;report['per_model_objective'][index]=float(value[0])
        report.setdefault('refinements',[]).append(dict(index=int(index),mu=mus[index],target=targets[index],
            iterations=int(result.nit),message=str(result.message),final_KKT=error))
    report['max_projected_KKT']=max(report['per_model_KKT'])
    return alpha,report
