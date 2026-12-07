"""Numerical refinement of the unchanged convex objective; retain all successful fits."""
import importlib.util
import json
import time
import numpy as np
from scipy.optimize import minimize
from common import HERE,PLAN,d,folder
from rank_optimizer import Objective,solve as initial_solve


def refined_solve(design,mus,targets,tau=.01,device='cpu',maxiter=1500):
    alpha,report=initial_solve(design,mus,targets,tau,device,maxiter)
    report['initial_solver_report']=dict(report)
    report['numerical_refinement_script']=str(HERE/'continue_rank_fit.py')
    report['numerical_refinement_sha256']=d.sha(HERE/'continue_rank_fit.py')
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


def main():
    spec=importlib.util.spec_from_file_location('unchanged_rank_worker',HERE/'fit_rank.py')
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    worker.solve=refined_solve
    for view in [0,5,20]:
        for repeat in PLAN['repeats']:
            dest=folder(view,repeat);existing=(dest/'tuning_lock.json').exists()
            worker.main(view,[repeat],'cuda')
            if not existing:
                path=dest/'tuning_lock.json';lock=json.loads(path.read_text())
                lock[str(HERE/'continue_rank_fit.py')]=d.sha(HERE/'continue_rank_fit.py')
                path.write_text(json.dumps(lock,indent=2))


if __name__=='__main__':main()
