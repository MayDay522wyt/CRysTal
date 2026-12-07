import unittest
import numpy as np
import joint_mapping as j


class JointChecks(unittest.TestCase):
    def test_preserve_binary_tendency_with_neutral_and_multihot_truth(self):
        groups={'g':[0,1,2]};t=[0,1,-1]
        raw=np.array([[0.,0.,0.],[.5,1.,.3],[1.,.2,2.]])
        fine=np.array([[4.,5.,3.],[8.,-1.,2.],[.2,1.,3.]])
        original=j.binary_reference(raw,groups,t)
        result=j.constrain_branch(fine,original,groups,t)
        np.testing.assert_array_equal(j.binary_reference(result,groups,t),original)

    def test_zero_shrink_retains_original_ties(self):
        p={'evaluation_groups':{'g':[0,1,2]},'tendencies':[0,1,-1]}
        raw=np.array([[0.,0.,0.],[0.,1.,.2]])
        pars={'mean':np.array([.7]),'sd':np.array([2.]),'a':np.array([.5]),'b':np.array([-.4])}
        np.testing.assert_array_equal(j.partial_branch(raw,p,pars,0),j.binary_reference(raw,p['evaluation_groups'],p['tendencies']))

    def test_guard_rejects_accuracy_gain_with_MCC_loss(self):
        own=np.array([.7,.6,.3,.4]);envelope=own.copy()
        bad={'macro_tendency':.8,'macro_feature':.65,'macro_MCC':.2,'macro_F1':.4}
        self.assertIsNone(j.guarded_key(bad,own,envelope,7,1,.1,'bad'))

    def test_logistic_gradient(self):
        x=np.array([-2.,-.1,.5,2.]);y=np.array([0.,1.,0.,1.]);w=np.array([.1,.2,.3,.4]);v=np.array([.8,-.4])
        _,gradient=j.logistic_objective(v,x,y,w,.1);h=1e-6
        numerical=[(j.logistic_objective(v+np.eye(2)[i]*h,x,y,w,.1)[0]-j.logistic_objective(v-np.eye(2)[i]*h,x,y,w,.1)[0])/(2*h) for i in range(2)]
        np.testing.assert_allclose(gradient,numerical,atol=1e-8,rtol=0)

    def test_fine_mapping_matches_score_formula(self):
        r=np.array([[1.,.2],[.5,1.],[.3,.4]]);w=np.array([[.2,.3],[.7,.1],[.1,.8]])
        labels=np.eye(3);weight=np.array([1.,2.,1.]);response=np.array([2.,.5]);raw=r@w.T;unit=r@(w/response).T
        stats=j.training_fine_stats(raw,unit,labels,weight,{'g':[0,1,2]})
        ww,bb=j.fine_mapping(w,response,stats,1,.25,.1)
        np.testing.assert_allclose(r@ww.T+bb,j.fine_scores(raw,unit,stats,1,.25,.1),atol=1e-12,rtol=0)


if __name__=='__main__':unittest.main(verbosity=2)
