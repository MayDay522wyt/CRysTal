import unittest
import numpy as np
from scipy.optimize import approx_fprime
from rank_optimizer import Objective,solve
from common import mask_scores


class RankTests(unittest.TestCase):
    def test_gradient_and_convex_optimizer(self):
        rng=np.random.default_rng(71);g,k=2,3
        h=np.broadcast_to(np.eye(g),(k,g,g)).copy()
        data=dict(gram=h,cross=rng.normal(size=(k,g))*.1,alpha_reference=np.ones((g,k))*.5,
            ranking_features=rng.normal(size=(g,6,k)),ranking_pair_weights=np.ones((2,g,6))/12)
        obj=Objective(data,[.01,1.],[0,1])
        point=np.ones(np.prod(obj.shape))*.4
        value,gradient,_,_=obj.evaluate(point)
        approx=approx_fprime(point,lambda x:obj.evaluate(x)[0],1e-7)
        np.testing.assert_allclose(gradient,approx,atol=2e-6,rtol=2e-6)
        solution,qa=solve(data,[.01,1.],[0,1],maxiter=1000)
        self.assertLess(qa['max_projected_KKT'],1e-5)
        self.assertTrue(np.all((solution>=0)&(solution<=2)))

    def test_pruned_concept_cannot_win_but_reference_need_not_disappear(self):
        raw=np.array([[-2.,0.,-1.],[1.,0.,2.]])
        keep=np.array([True,False,True]);groups={'a':[0,1,2]}
        score=mask_scores(raw,keep,groups)
        self.assertTrue(np.all(score.argmax(1)!=1))
        truth=np.array([1,2]);hits=score.argmax(1)==truth
        self.assertFalse(hits[0]);self.assertTrue(hits[1])


if __name__=='__main__':unittest.main()
