import unittest
import numpy as np
from scipy.optimize import minimize
import alpha_core as a


class AlphaTests(unittest.TestCase):
    def test_convex_constraints_match_independent_optimizer(self):
        rng=np.random.default_rng(19);x=rng.normal(size=(60,7,8));y=rng.normal(size=(60,8))
        stats=a.fusion_statistics(x,y,np.ones(60))
        for family,strength in [('ridge_one',.01),('variance_penalty',1.),('bounded_one',.1)]:
            value,qa=a.constrained(stats,family,strength)
            for neuron in range(8):
                h=stats['gram'][neuron].copy();c=stats['cross'][neuron].copy()
                if family=='ridge_one':h+=strength/7*np.eye(7);c+=strength/7
                elif family=='variance_penalty':h+=strength/7*(np.eye(7)-np.ones((7,7))/7)
                lo,hi=(.9,1.1) if family=='bounded_one' else (0,None)
                ref=minimize(lambda z:.5*z@h@z-c@z,np.ones(7),jac=lambda z:h@z-c,
                    bounds=[(lo,hi)]*7,method='L-BFGS-B',options={'gtol':1e-12,'ftol':1e-15,'maxiter':3000})
                np.testing.assert_allclose(value[:,neuron],ref.x,atol=2e-6,rtol=2e-6)

    def test_strong_penalty_limits_and_relu(self):
        stats={'gram':np.broadcast_to(np.eye(3),(2,3,3)).copy(),'cross':np.array([[3.,-2.,1.],[1.,4.,2.]])}
        value,_=a.constrained(stats,'ridge_one',1e8)
        np.testing.assert_allclose(value,1,atol=1e-6)
        value,_=a.constrained(stats,'variance_penalty',1e8)
        np.testing.assert_allclose(value.std(0),0,atol=1e-6)
        value,_=a.constrained(stats,'ridge_ReLU_alpha',.01)
        assert np.all(value>=0)
        positive=np.array([0.,1.,2.]);np.testing.assert_array_equal(np.maximum(positive,0),positive)


if __name__=='__main__':unittest.main()
