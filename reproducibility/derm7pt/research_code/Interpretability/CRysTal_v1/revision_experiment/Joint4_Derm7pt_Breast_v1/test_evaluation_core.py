import unittest
import numpy as np
import evaluation_core as e


class BootstrapChecks(unittest.TestCase):
    def test_weighted_metrics_match_source_with_missing_references(self):
        stats={'feature':np.array([[1.,np.nan],[0.,1.],[1.,0.]]),
               'truth':np.array([[0.,np.nan],[1.,0.],[0.,1.]]),'pred':np.array([[0.,1.],[0.,0.],[1.,1.]])}
        weights=np.array([[1.,2.,1.],[0.,1.,2.]])
        result=e.weighted_bootstrap([stats],weights)
        for i,w in enumerate(weights):
            expected=e.d.stable_core.performance(stats,w)
            for metric in e.d.METRICS:self.assertAlmostEqual(result[metric][i],expected[metric],places=12)

    def test_empty_category_is_unavailable_not_dropped(self):
        stats={'feature':np.array([[1.,np.nan],[0.,np.nan]]),
               'truth':np.array([[0.,np.nan],[1.,np.nan]]),'pred':np.zeros((2,2))}
        result=e.weighted_bootstrap([stats],np.ones((1,2)))
        for metric in e.d.METRICS:self.assertTrue(np.isnan(result[metric][0]))


if __name__=='__main__':unittest.main(verbosity=2)
