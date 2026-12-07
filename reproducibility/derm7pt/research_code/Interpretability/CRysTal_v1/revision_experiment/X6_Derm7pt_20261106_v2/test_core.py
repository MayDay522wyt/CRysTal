"""Numerical/statistical unit tests. Synthetic fixtures are NEVER study results."""
import unittest,contextlib,io,json,tempfile,importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from core import (ContractError,regression,fusion_regression,fit_three,
    patient_draw,validate_partition,case_statistics,performance,paired_bootstrap)

class ScientificContractTests(unittest.TestCase):
    def test_positive_solver_matches_independent_sklearn(self):
        rng=np.random.default_rng(41);x=rng.normal(size=(120,7));y=rng.normal(size=(120,3));w=rng.integers(1,4,120).astype(float)
        beta,bias,qa=regression(x,y,w,.03,tol=1e-10,max_iter=20000)
        ym=np.average(y,axis=0,weights=w);ys=np.sqrt(np.average((y-ym)**2,axis=0,weights=w))
        for neuron in range(3):
            model=Lasso(alpha=.03,positive=True,fit_intercept=True,tol=1e-12,max_iter=50000)
            model.fit(x,(y[:,neuron]-ym[neuron])/ys[neuron],sample_weight=w)
            np.testing.assert_allclose(beta[:,neuron],model.coef_*ys[neuron],atol=2e-9)
            self.assertAlmostEqual(bias[neuron],ym[neuron]+ys[neuron]*model.intercept_,places=8)
        self.assertTrue(qa['converged'])

    def test_neuron_specific_fusion_matches_independent_solver(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(95,4,3));y=rng.normal(size=(95,3));w=np.ones(95)
        beta,bias,_=fusion_regression(x,y,w,.02,tol=1e-10)
        for k in range(3):
            xm=x[:,:,k].mean(0);xs=x[:,:,k].std(0);ym=y[:,k].mean();ys=y[:,k].std()
            model=Lasso(alpha=.02,positive=True,tol=1e-12,max_iter=50000).fit((x[:,:,k]-xm)/xs,(y[:,k]-ym)/ys)
            raw=model.coef_*ys/xs
            np.testing.assert_allclose(beta[:,k],raw,atol=2e-9)
            self.assertAlmostEqual(bias[k],ym+ys*model.intercept_-xm@raw,places=8)

    def test_patient_copies_never_cross_folds(self):
        patients=np.repeat(['P'+str(i) for i in range(30)],3)
        w,f,counts,folds=patient_draw(patients,100)
        for patient in np.unique(patients):
            self.assertEqual(len(set(f[patients==patient])),1)
            self.assertEqual(len(set(w[patients==patient])),1)
        self.assertEqual(sum(counts.values()),30)
        self.assertEqual(set(f[w>0]),set(range(5)))

    def test_partition_rejects_patient_and_byte_leakage(self):
        frame=pd.DataFrame(dict(image_id=['a','b','c'],patient_id=['p1','p2','p3'],split=['train','tune','test'],path=['a','b','c'],sha256=['h1','h2','h3']))
        validate_partition(frame)
        bad=frame.copy();bad.loc[2,'patient_id']='p1'
        with self.assertRaises(ContractError):validate_partition(bad)
        bad=frame.copy();bad.loc[2,'sha256']='h1'
        with self.assertRaises(ContractError):validate_partition(bad)

    def test_zero_variance_and_true_sparsity(self):
        x=np.ones((20,3));y=np.column_stack([np.arange(20),np.ones(20)*7])
        beta,bias,_=regression(x,y,np.ones(20),.001)
        np.testing.assert_array_equal(beta,0)
        np.testing.assert_allclose(bias,y.mean(0))

    def test_abc_and_equal_fusion(self):
        rng=np.random.default_rng(43);x=rng.integers(0,2,(90,6)).astype(float)
        y=x@rng.random((6,4))+rng.normal(size=(90,4))*.2
        weights,folds,_,_=patient_draw(['p'+str(i) for i in range(90)],2026)
        groups={'g1':[0,1,2],'g2':[3,4,5]}
        fitted=fit_three(x,y,weights,folds,groups,.02,tol=1e-9)
        expected=[]
        for ix in groups.values():
            b,_,_=regression(x[:,ix],y,weights,.02,tol=1e-9)
            full=np.zeros((6,4));full[ix]=b;expected.append(full)
        np.testing.assert_allclose(fitted['B']['weights'],np.mean(expected,axis=0),atol=1e-8)
        for model in fitted.values():self.assertTrue((model['weights']>=0).all())

    def test_oof_base_prediction_does_not_access_holdout_responses(self):
        rng=np.random.default_rng(44);x=rng.integers(0,2,(50,5)).astype(float);y=rng.normal(size=(50,3));train=np.arange(50)%5!=0
        w,b,_=regression(x[train],y[train],np.ones(train.sum()),.01)
        changed=y.copy();changed[~train]=1000000
        w2,b2,_=regression(x[train],changed[train],np.ones(train.sum()),.01)
        np.testing.assert_array_equal(x[~train]@w+b,x[~train]@w2+b2)

    def test_unknown_references_not_zero_filled(self):
        stats=case_statistics(np.array([[1.,0.],[0.,1.]]),np.array([[1.,0.],[np.nan,np.nan]]),{'g':[0,1]},[-1,1])
        self.assertEqual(stats['feature'][0,0],1)
        self.assertTrue(np.isnan(stats['feature'][1,0]))
        self.assertEqual(performance(stats)['macro_feature'],1.)

    def test_test_bootstrap_pairs_patient_clusters(self):
        y=np.tile([[1.,0.],[0.,1.]],(5,1));scores=y.copy();bad=y[:,::-1]
        a=case_statistics(scores,y,{'g':[0,1]},[-1,1]);b=case_statistics(bad,y,{'g':[0,1]},[-1,1])
        report,draws=paired_bootstrap([a]*10,[b]*10,np.repeat(['p'+str(i) for i in range(5)],2),draws=2000)
        feature=next(r for r in report if r['metric']=='macro_feature')
        self.assertEqual(feature['paired_mean'],1.)
        self.assertEqual(feature['paired_SD'],0.)
        self.assertEqual(feature['ci95_low'],1.)
        self.assertEqual(feature['ci95_high'],1.)
        self.assertEqual(draws.shape,(2000,10,4))

    def test_all_architectures_fit_and_tune_before_any_test_labels(self):
        # Complete file-pipeline integration using explicit synthetic unit-test
        # fixtures in /tmp. No clinical results or fake patient manifest saved.
        source=Path(__file__).resolve().parent
        spec=importlib.util.spec_from_file_location('x6_unit_pipeline',source/'run.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        from prepare import sha
        p=json.loads((source/'protocol.json').read_text())
        p['lambda_grid']=[.03,.3];p['trial_budget_per_method']=2;p['complexity_targets']=[2]
        rng=np.random.default_rng(47);z=rng.integers(0,2,(90,len(p['vocabulary_names']))).astype(float)
        # Missing all test annotations deliberately: fitting/tuning must still
        # complete without consulting even one test-reference category.
        z[75:]=np.nan
        ids=np.array(['UNIT_IMAGE_'+str(i) for i in range(90)])
        patients=np.array(['UNIT_PATIENT_'+str(i) for i in range(90)])
        manifest=pd.DataFrame(dict(image_id=ids,patient_id=patients,split=['train']*60+['tune']*15+['test']*15,path=['UNIT_ONLY']*90,sha256=['UNIT_HASH_'+str(i) for i in range(90)]))
        a=rng.normal(size=(90,4));r=rng.normal(size=(90,4))
        with tempfile.TemporaryDirectory(prefix='x6_UNIT_TEST_') as temp:
            folder=Path(temp);module.HERE=folder;(folder/'features').mkdir();(folder/'inputs').mkdir()
            manifest.to_csv(folder/'inputs/manifest.csv',index=False);manifest.to_csv(folder/'inputs/image_inventory.csv',index=False)
            (folder/'inputs/vocabulary.csv').write_text('UNIT_TEST_ONLY\n')
            (folder/'protocol.json').write_text(json.dumps(p))
            for arch in p['architectures']:
                target=folder/'features'/(arch+'.npz')
                np.savez(target,image_id=ids,activations=a,relevance=r)
                meta=dict(state='features_complete',model_sha256=p['models'][arch]['sha256'],layer=p['models'][arch]['layer'],feature_sha256=sha(target),inventory_sha256=sha(folder/'inputs/image_inventory.csv'),source_protocol_sha256=sha(folder/'protocol.json'))
                (folder/'features'/(arch+'.json')).write_text(json.dumps(meta))
            with contextlib.redirect_stdout(io.StringIO()):module.fit(p,manifest,z)
            selections=pd.read_csv(folder/'selections.csv')
            primary=selections[selections.setting=='primary']
            self.assertEqual(len(primary),len(p['architectures'])*10*3)
            self.assertTrue((primary.status=='selected').all())
            lock=json.loads((folder/'fit_lock.json').read_text())
            self.assertFalse(lock['test_metrics_accessed'])
            self.assertEqual(set(primary.architecture),set(p['architectures']))

    def test_reconstruction_bootstrap_has_analytic_paired_effect(self):
        labels=np.tile([[1.,0.],[0.,1.]],(5,1));response=np.tile([[0.],[1.]],(5,1))
        good=case_statistics(labels,labels,{'g':[0,1]},[-1,1])
        bad=case_statistics(labels[:,::-1],labels,{'g':[0,1]},[-1,1])
        good.update(response=response,squared_error=np.zeros_like(response),reconstruction_mask=np.ones(10,bool))
        bad.update(response=response,squared_error=np.ones_like(response),reconstruction_mask=np.ones(10,bool))
        report,draws=paired_bootstrap([good]*10,[bad]*10,np.repeat(['p'+str(i) for i in range(5)],2),draws=2000)
        mse=next(r for r in report if r['metric']=='MSE');r2=next(r for r in report if r['metric']=='R2')
        self.assertAlmostEqual(mse['paired_mean'],-1)
        self.assertAlmostEqual(mse['ci95_low'],-1)
        self.assertAlmostEqual(mse['ci95_high'],-1)
        self.assertAlmostEqual(r2['paired_mean'],4)
        self.assertAlmostEqual(r2['ci95_low'],4)
        self.assertAlmostEqual(r2['ci95_high'],4)
        self.assertEqual(draws.shape,(2000,10,6))

    def test_explicit_image_unit_mode_retains_bytes_but_not_unit_overlap(self):
        frame=pd.DataFrame(dict(image_id=['a','b','c'],patient_id=['image:a','image:b','image:c'],split=['train','tune','test'],path=['a','b','c'],sha256=['same','other','same']))
        validate_partition(frame,allow_byte_overlap=True)
        bad=frame.copy();bad.loc[2,'patient_id']='image:a'
        with self.assertRaises(ContractError):validate_partition(bad,allow_byte_overlap=True)

if __name__=='__main__':unittest.main(verbosity=2)
