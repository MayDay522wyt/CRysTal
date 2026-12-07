"""Vectorized paired evaluation with fixed missing/neutral reference masks."""
import numpy as np
import joint_data as d


def weighted_bootstrap(stats_list,weights):
    feature=np.stack([s['feature'] for s in stats_list])
    truth=np.stack([s['truth'] for s in stats_list])
    prediction=np.stack([s['pred'] for s in stats_list])
    n_repeat,n_case,n_group=feature.shape
    def aggregate(values):
        return (weights@values.transpose(1,0,2).reshape(n_case,-1)).reshape(len(weights),n_repeat,n_group)
    feature_den=aggregate(np.isfinite(feature).astype(float))
    feature_num=aggregate(np.nan_to_num(feature))
    feature_rate=np.divide(feature_num,feature_den,out=np.full_like(feature_num,np.nan),where=feature_den>0)
    valid=np.isfinite(truth).astype(float);y=np.nan_to_num(truth);p=prediction
    tp=aggregate(valid*y*p);tn=aggregate(valid*(1-y)*(1-p))
    fp=aggregate(valid*(1-y)*p);fn=aggregate(valid*y*(1-p));total=tp+tn+fp+fn
    accuracy=np.divide(tp+tn,total,out=np.full_like(tp,np.nan),where=total>0)
    fden=2*tp+fp+fn
    f1=np.divide(2*tp,fden,out=np.zeros_like(tp),where=fden>0)
    mden=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    mcc=np.divide(tp*tn-fp*fn,mden,out=np.zeros_like(tp),where=mden>0)
    f1[total==0]=np.nan;mcc[total==0]=np.nan
    return {'macro_feature':feature_rate.mean(2).mean(1),'macro_tendency':accuracy.mean(2).mean(1),
            'macro_MCC':mcc.mean(2).mean(1),'macro_F1':f1.mean(2).mean(1)}


def intervals(draws):
    finite=np.isfinite(draws)
    result={'valid_bootstrap_draws':int(finite.sum()),'bootstrap_draws':len(draws)}
    if finite.mean()<.95:
        result.update(CI95_low=np.nan,CI95_high=np.nan,simultaneous4_low=np.nan,simultaneous4_high=np.nan)
    else:
        a,b,c,e=np.quantile(draws[finite],[.025,.975,.00625,.99375])
        result.update(CI95_low=float(a),CI95_high=float(b),simultaneous4_low=float(c),simultaneous4_high=float(e))
    return result


def subset_stats(stats,mask):
    return {key:value[mask] for key,value in stats.items() if key in ['feature','truth','pred','top','neutral']}
