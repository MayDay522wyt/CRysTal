import unittest
import numpy as np
from phase2_neuron import transform,coverage_scores


class NormalizationChecks(unittest.TestCase):
    def test_nonzero_columns_have_unit_absolute_mass(self):
        original=np.array([[2.,0.,-1.],[-1.,0.,3.]])
        normalized=transform(original,np.ones(3),0,1.)
        np.testing.assert_allclose(abs(normalized).sum(0),[1.,0.,1.],atol=1e-12)
        np.testing.assert_array_equal(np.sign(normalized),np.sign(original))

    def test_zero_mapping_group_is_not_dropped(self):
        score=np.zeros((2,3));groups={'g':[0,1,2]}
        np.testing.assert_array_equal(coverage_scores(score,np.zeros(3,bool),groups),score)

    def test_unmapped_zero_cannot_beat_negative_mapped_evidence(self):
        score=np.array([[-.2,0.,-.5]])
        result=coverage_scores(score,np.array([True,False,True]),{'g':[0,1,2]})
        self.assertEqual(result.shape,score.shape)
        self.assertEqual(int(result.argmax(1)[0]),0)


if __name__=='__main__':unittest.main(verbosity=2)
