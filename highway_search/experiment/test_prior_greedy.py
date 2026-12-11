import unittest
import numpy as np
from prior_greedy import PriorGreedy


class GreedyContracts(unittest.TestCase):
    def test_prior_changes_target_and_observation_depletes_weight(self):
        road=np.ones((15,15),bool);prior=np.zeros((15,15),np.uint8)
        prior[7,12]=255
        p=PriorGreedy(road,road,prior)
        p.observe([7,7],np.zeros((5,5),bool))
        self.assertEqual(p.act([7,7],75,.1),1)
        before=p.weights[7,12]
        p.observe([7,12],np.zeros((5,5),bool))
        self.assertAlmostEqual(p.weights[7,12],before*.2)
        detected=np.zeros((5,5),bool);detected[2,2]=True
        p.observe([7,12],detected)
        self.assertEqual(p.weights[7,12],0)

    def test_route_goes_around_obstacle(self):
        allowed=np.ones((15,15),bool);allowed[:12,7]=False
        prior=np.zeros((15,15),np.uint8);prior[4:7,11:14]=255
        road=prior>0
        p=PriorGreedy(road,allowed,prior)
        pos=np.array([5,4])
        for _ in range(40):
            a=p.act(pos,75,.1)
            if a==4:break
            from prior_greedy import DELTAS
            pos+=DELTAS[a]
            self.assertTrue(allowed[tuple(pos)])
            if pos[1]>7:break
        self.assertGreater(pos[1],7)


if __name__=='__main__':unittest.main()
