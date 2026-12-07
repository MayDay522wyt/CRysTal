import unittest

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics import matthews_corrcoef, f1_score

from search import signed_gram, clinical_metrics, boot_clinical
from shared_core import prepare_regression, prepare_three, case_statistics, patient_draw


class NumericalChecks(unittest.TestCase):
    def test_signed_l1_matches_independent_solver_with_negative_effects(self):
        rng = np.random.default_rng(187)
        x = rng.normal(size=(110, 7))
        y = x @ rng.normal(size=(7, 3)) + rng.normal(size=(110, 3))*.1
        weights = rng.integers(0, 4, len(x)).astype(float)
        plan = prepare_regression(x, y, weights)
        for alpha in [.001, .02, .1]:
            beta, qa = signed_gram(plan['gram'], plan['cross'], alpha, tol=1e-9, max_iter=20000)
            self.assertLess(qa['signed_max_relative_KKT'], 1.01e-9)
            self.assertTrue((beta < 0).any())
            for neuron in range(3):
                target = (y[:,neuron]-plan['ym'][neuron])/plan['ys'][neuron]
                model = Lasso(alpha=alpha, fit_intercept=False, tol=1e-12, max_iter=100000)
                model.fit(x-plan['xm'], target, sample_weight=weights)
                np.testing.assert_allclose(beta[:,neuron], model.coef_, atol=2e-8)

    def test_rank_deficient_categorical_design_has_correct_objective(self):
        rng = np.random.default_rng(188)
        onehot = np.eye(4)[rng.integers(0, 4, 120)]
        x = np.column_stack([onehot, 1-onehot[:,0]])
        y = (x @ np.array([1., -2., .5, 2., -.8]))[:,None]
        plan = prepare_regression(x, y, np.ones(len(x)))
        for alpha in [0., .001, .1]:
            beta, _ = signed_gram(plan['gram'], plan['cross'], alpha, tol=1e-9, max_iter=20000)
            xc, target = x-plan['xm'], (y[:,0]-plan['ym'][0])/plan['ys'][0]
            if alpha == 0:
                reference = np.linalg.lstsq(xc, target, rcond=1e-13)[0]
            else:
                reference = Lasso(alpha=alpha, fit_intercept=False, tol=1e-12, max_iter=100000).fit(xc,target).coef_
            objective = lambda b: np.mean((xc@b-target)**2)/2 + alpha*np.abs(b).sum()
            self.assertAlmostEqual(objective(beta[:,0]), objective(reference), places=8)

    def test_weighted_macro_and_pooled_mcc_match_sklearn(self):
        rng = np.random.default_rng(189)
        n = 24
        labels = np.zeros((n,6))
        for group in range(3):
            labels[np.arange(n),2*group+rng.integers(0,2,n)] = 1
        groups = {'a':[0,1], 'b':[2,3], 'c':[4,5]}
        stats = case_statistics(rng.normal(size=(n,6)), labels, groups, [-1,1]*3)
        draws = rng.integers(0,4,size=(15,n))
        fast = boot_clinical(stats, draws)
        for i, weights in enumerate(draws):
            metrics = clinical_metrics(stats, weights)
            np.testing.assert_allclose(fast[i], [metrics[k] for k in ['macro_feature','macro_tendency','macro_F1','macro_MCC','pooled_F1','pooled_MCC']], atol=1e-12)
            truth, pred = stats['truth'].astype(int), stats['pred'].astype(int)
            expected = np.mean([matthews_corrcoef(truth[:,g], pred[:,g], sample_weight=weights) for g in range(3)])
            self.assertAlmostEqual(metrics['macro_MCC'], expected, places=12)
            self.assertAlmostEqual(metrics['pooled_MCC'], matthews_corrcoef(truth.ravel(),pred.ravel(),sample_weight=np.repeat(weights,3)),places=12)
            self.assertAlmostEqual(metrics['pooled_F1'], f1_score(truth.ravel(),pred.ravel(),sample_weight=np.repeat(weights,3),zero_division=0),places=12)

    def test_oof_fold_plan_cannot_see_holdout_responses(self):
        rng = np.random.default_rng(190)
        x, y = rng.normal(size=(60,4)), rng.normal(size=(60,3))
        weights, folds, _, _ = patient_draw(['p'+str(i) for i in range(60)], 123)
        plan = prepare_three(x,y,weights,folds,{'a':[0,1],'b':[2,3]})
        changed = y.copy()
        changed[folds==0] += 1000
        other = prepare_three(x,changed,weights,folds,{'a':[0,1],'b':[2,3]})
        for group in ['a','b']:
            a, b = plan['category_plans'][group]['folds'][0][1], other['category_plans'][group]['folds'][0][1]
            np.testing.assert_array_equal(a['gram'],b['gram'])
            np.testing.assert_array_equal(a['cross'],b['cross'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
