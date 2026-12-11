import unittest
import numpy as np
from heuristic_baselines import CoverageGreedy,RecedingHorizon
from prior_greedy import DELTAS


class Contracts(unittest.TestCase):
    def test_coverage_ignores_prior_and_detections_and_targets_uncovered_road(self):
        road=np.ones((15,15),bool)
        a=CoverageGreedy(road,road,np.zeros((15,15)))
        b=CoverageGreedy(road,road,np.ones((15,15))*255)
        a.observe([7,7],np.zeros((5,5),bool));b.observe([7,7],np.ones((5,5),bool))
        np.testing.assert_array_equal(a.weights,b.weights)
        self.assertEqual(a.weights[7,7],0)
        self.assertEqual(a.act([7,7],75,.1),b.act([7,7],75,.1))

    def test_rollout_counts_overlapping_views_once_with_decay(self):
        road=np.ones((15,15),bool);prior=np.zeros((15,15),np.uint8)
        prior[4:7,11:14]=255
        allowed=road.copy();allowed[:12,7]=False
        p=RecedingHorizon(road,allowed,prior)
        pos=np.array([5,4]);p.observe(pos,np.zeros((5,5),bool))
        for _ in range(60):
            a=p.act(pos,75,.1)
            if a==4:break
            pos+=DELTAS[a];self.assertTrue(allowed[tuple(pos)])
            self.assertLessEqual(len(p.route),4)
            p.observe(pos,np.zeros((5,5),bool))
            if pos[1]>7:break
        self.assertGreater(pos[1],7)


if __name__=='__main__':unittest.main()
