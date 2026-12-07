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


def prepare_categories(x,y,weights,folds,groups):
    flat=[j for ix in groups.values() for j in ix]
    if sorted(flat)!=list(range(x.shape[1])) or len(flat)!=len(set(flat)): raise ContractError('Groups must partition every concept')
    if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ContractError('Nonfinite fitting data')
    used=weights>0;x=x[used];y=y[used];weights=weights[used];folds=folds[used]
    if set(folds)!=set(range(5)): raise ContractError('Need exactly five patient folds')
    plan=dict(x=x,y=y,weights=weights,category_plans={})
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


def fusion_statistics(q,y,weight):
    weight=weight/weight.sum()
    mean_y=np.average(y,axis=0,weights=weight)
    sd=np.sqrt(np.average((y-mean_y)**2,axis=0,weights=weight));sd=np.where(sd>1e-12,sd,1.)
    mean_q=np.einsum('n,ngk->gk',weight,q)
    x=(q-mean_q[None,:,:])/sd[None,None,:];target=(y-mean_y)/sd
    gram=np.einsum('n,ngk,nhk->kgh',weight,x,x,optimize=True)
    cross=np.einsum('n,ngk,nk->kg',weight,x,target,optimize=True)
    return dict(gram=gram,cross=cross,mean_y=mean_y,response_sd=sd,mean_q=mean_q)


def concept_weights(category_weights, fusion, response_sd):
    weights = np.einsum('gck,gk->ck', category_weights, fusion)
    weights[weights / response_sd[None, :] <= 1e-8] = 0
    return weights


def feature_ranking_design(labels, relevance, weights, folds, fold_weights, fusion, groups):
    records = []
    for j, members in enumerate(groups.values()):
        pairs = []
        pair_weights = []
        case_weight = 0.0
        for i, label in enumerate(labels):
            true = members[np.argmax(label[members])]
            alternatives = members[members != true]
            if not len(alternatives):
                continue
            case_weight += weights[i]
            for other in alternatives:
                difference = fold_weights[folds[i], j, true] - fold_weights[folds[i], j, other]
                pairs.append(relevance[i] * difference)
                pair_weights.append(weights[i] / len(alternatives))

        matrix = np.asarray(pairs).reshape(-1, relevance.shape[1])
        pair_weights = np.asarray(pair_weights)
        if case_weight:
            pair_weights /= case_weight * len(groups)
            margins = matrix @ fusion[j]
            rms = np.sqrt(np.sum(pair_weights * margins ** 2) / pair_weights.sum())
            if rms > 1e-8:
                matrix = matrix / rms
        records.append((matrix, pair_weights))

    max_pairs = max(len(matrix) for matrix, _ in records)
    features = np.zeros((len(groups), max_pairs, relevance.shape[1]))
    normalized_weights = np.zeros((len(groups), max_pairs))
    for j, (matrix, pair_weights) in enumerate(records):
        features[j, :len(matrix)] = matrix
        normalized_weights[j, :len(matrix)] = pair_weights
    return features, normalized_weights
