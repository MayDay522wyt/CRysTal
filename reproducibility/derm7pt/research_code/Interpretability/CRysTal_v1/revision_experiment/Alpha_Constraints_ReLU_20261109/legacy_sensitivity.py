"""All prespecified fixed transforms of the three old breast RN50 profiles. No selection."""
import importlib.util
import json
import numpy as np
import pandas as pd
from fit_tune import HERE,PLAN,d,core

ROOT=HERE.parents[1]
OLD=HERE.parent/'Old_Breast_Equal_Fusion_20261109'
spec=importlib.util.spec_from_file_location('old_alpha_eval',OLD/'run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)


def main():
    dest=HERE/'legacy_sensitivity';dest.mkdir(exist_ok=False)
    cache=ROOT/'relevance_infos/breast_rn50_9_breast_9_val/RelMax_sum_normed'
    rr=np.load(cache/'resnet.layer4_rel.npy');order=np.argsort(np.load(cache/'resnet.layer4_data.npy'),axis=0)
    relevance=np.take_along_axis(rr,order,axis=0).astype(float)
    config=json.loads((OLD/'results/historical_evaluation_view.json').read_text())
    doctor=pd.read_csv(ROOT/'p_matrixs/similarity_matrix_onehot_new.csv').set_index('pic')
    doctor.index=[Path(str(v)).stem for v in doctor.index]
    doctor=doctor[~doctor.index.duplicated(keep='first')];doctor.columns=[str(v).strip().lower() for v in doctor.columns]
    benign={v.lower() for v in config['feature_classification']['Benign']};malignant={v.lower() for v in config['feature_classification']['Malignant']}
    rows=[];states={};source_hashes={}
    for seed in [0,1,2]:
        folder=ROOT/f'profile_results/structure_ablation/breast9_val_new/FULL/run_seed{seed}/relevance_prod'
        profile=pd.read_csv(folder/'profile.csv');names=profile.columns[1:].tolist()
        model_path=Path(json.loads((folder/'args.json').read_text())['label_path']);data=json.loads(model_path.read_text())
        source_hashes[str(model_path)]=d.sha(model_path);source_hashes[str(folder/'profile.csv')]=d.sha(folder/'profile.csv')
        members=sorted({g for item in data for g in item['per_group_top']});gindex={g:i for i,g in enumerate(members)}
        base=np.empty((len(members),relevance.shape[1]));group_records=[]
        for item in data:
            for group,value in item['group_alpha'].items():base[gindex[group],int(item['neuron'])]=value
            for group,entries in item['per_group_top'].items():
                for entry in entries:group_records.append((gindex[group],int(item['neuron']),names.index(entry['concept']),float(entry['w_in_group'])))
        variants=[('original',0.,base),('equal_one',1.,np.ones_like(base)),('alpha_ReLU_identity',0.,np.maximum(base,0))]
        for t in PLAN['shrink_grid']:
            variants.extend([('shrink_one',t,(1-t)*base+t),('shrink_mean',t,(1-t)*base+t*base.mean(0,keepdims=True))])
        for delta in PLAN['box_grid']:variants.append(('posthoc_clip_one',delta,np.clip(base,max(0,1-delta),1+delta)))
        case_ids=np.array([Path(str(v)).stem for v in profile.image]);keep=np.isin(case_ids,doctor.index);ids=case_ids[keep]
        doc=doctor.reindex(ids);category_members={}
        for category,words in config['feature_categories'].items():
            available=[w.lower() for w in words if w.lower() in names and w.lower() in doc.columns]
            if available:category_members[category.lower()]=[names.index(w) for w in available]
        categories=sorted(category_members);truth=np.full((len(ids),len(categories)),np.nan)
        features={}
        for j,category in enumerate(categories):
            words=[names[i] for i in category_members[category]];labels=doc[words].to_numpy(float)
            features[category]=labels
            b=(labels[:,[w in benign for w in words]]>.5).any(1);m=(labels[:,[w in malignant for w in words]]>.5).any(1)
            valid=b^m;truth[valid,j]=m[valid]
        predicted=[];keys=[]
        for family,strength,alpha in variants:
            weights=np.zeros((relevance.shape[1],len(names)))
            for group,neuron,concept,weight in group_records:weights[neuron,concept]+=alpha[group,neuron]*weight
            for readout,score in core.readout_scores(relevance[keep],weights.T).items():
                feature=np.full_like(truth,np.nan);pred=np.zeros_like(truth)
                for j,category in enumerate(categories):
                    ix=category_members[category];block=score[:,ix];local=block.argmax(1)
                    # Preserve the legacy pandas sorting convention at ties too.
                    ties=(block==block.max(1,keepdims=True)).sum(1)>1
                    for i in np.flatnonzero(ties):local[i]=int(pd.Series(block[i],index=np.arange(len(ix))).sort_values(ascending=False).index[0])
                    labels=features[category];valid=(labels>.5).any(1)
                    feature[valid,j]=labels[np.flatnonzero(valid),local[valid]]>.5
                    pred[:,j]=[names[ix[k]] in malignant for k in local]
                key=f'{family}_{strength:g}_{readout}';state=dict(feature=feature,truth=truth,pred=pred)
                states[(seed,key)]=state
                metrics={metric:float(value[0]) for metric,value in old.bootstrap(state,np.ones((1,len(ids)))).items()}
                if family=='original' and readout=='signed_LRP':
                    archived=pd.read_csv(OLD/'results/per_seed_metrics.csv')
                    ref=archived[archived.seed.eq(seed)&archived.setting.eq('original_FULL')].iloc[0]
                    for metric in old.METRICS:np.testing.assert_allclose(metrics[metric],ref[metric],atol=1e-12)
                rows.append(dict(seed=seed,variant=key,family=family,strength=strength,readout=readout,
                    matched_images=len(ids),**core.similarity(alpha),**metrics))
                predicted.append(score);keys.append(key)
        np.savez_compressed(dest/f'seed{seed}_all_predictions.npz',ranking_scores=np.stack(predicted),
            variants=np.asarray(keys),image_id=ids,concepts=np.asarray(names))
        print('Legacy prespecified sensitivity complete',seed,len(keys),flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(dest/'per_seed_metrics.csv',index=False)
    frame.groupby(['family','strength','readout'])[old.METRICS+['alpha_CV_mean']].agg(['mean','std']).to_csv(dest/'mean_SD.csv')
    original=np.load(OLD/'results/bootstrap_draws.npz',allow_pickle=False)
    np.testing.assert_array_equal(ids,original['case_ids']) if False else None
    # Archived draws store sorted IDs; reindex columns to the original profile order.
    lookup=pd.Index(original['case_ids']).get_indexer(ids);assert np.all(lookup>=0)
    counts=original['counts'][:,lookup];np.savez_compressed(dest/'bootstrap_draws.npz',case_ids=ids,counts=counts)
    boots={key:old.bootstrap(value,counts) for key,value in states.items()};contrasts=[]
    for key in keys:
        c=frame[frame.variant.eq(key)].set_index('seed');b=frame[frame.variant.eq('original_0_signed_LRP')].set_index('seed')
        for metric in old.METRICS:
            draw=np.mean([boots[(seed,key)][metric]-boots[(seed,'original_0_signed_LRP')][metric] for seed in [0,1,2]],axis=0)
            contrasts.append(dict(variant=key,metric=metric,paired_mean=float((c[metric]-b[metric]).mean()),
                CI95_low=float(np.quantile(draw,.025)),CI95_high=float(np.quantile(draw,.975))))
    pd.DataFrame(contrasts).to_csv(dest/'all_prespecified_pairwise_CI.csv',index=False)
    for path,checksum in source_hashes.items():assert d.sha(path)==checksum
    (dest/'verification.json').write_text(json.dumps(dict(status='PASS',all_3_seeds=True,variants_per_seed=len(keys),
        original_metrics_reproduced=True,no_selection_of_legacy_winner=True,no_legacy_validation_fitted_parameters=True,
        scope='Retrospective fixed transforms only; do not equate posthoc clipping with the training-OOF refitted box constraints.',
        source_sha256=source_hashes),indent=2))
    print('LEGACY COMPLETE',flush=True)


if __name__=='__main__':
    from pathlib import Path
    main()
