import unittest
import numpy as np
import torch
from coverage_repro.maps import preprocess, make_map, select_starts, partition, validate_partition
from coverage_repro.environment import CoverageEnv
from coverage_repro.model import QNetwork
from coverage_repro.replay import ReplayBuffer
from coverage_repro.run import evaluate


class MapTests(unittest.TestCase):
    def test_closed_pocket_removed_but_no_fly_retained(self):
        grid=np.zeros((7,7),np.int8)
        grid[2:5,2:5]=1
        grid[3,3]=0
        grid[1,1]=2
        out=preprocess(grid)
        self.assertEqual(out[3,3],3)
        self.assertEqual(out[1,1],2)
        self.assertEqual(out[0,0],0)

    def test_partition_invariants_multiple_maps(self):
        for seed in (7,42,91):
            free=preprocess(make_map(12,seed))==0
            starts=select_starts(free,3,seed)
            labels,info=partition(free,starts,max_iterations=150)
            validate_partition(free,labels,starts)
            self.assertEqual(sum(info['sizes']),int(free.sum()))
            self.assertLessEqual(info['max_absolute_error'],3)

    def test_greedy_baseline_completes_connected_region(self):
        region=np.ones((5,5),bool)
        region[1:4,2]=False
        metrics,path=evaluate(region,(0,0))
        self.assertEqual(metrics['coverage'],1.)
        self.assertEqual(metrics['invalid_moves'],0)
        self.assertEqual(len(path),metrics['steps']+1)


class EnvironmentTests(unittest.TestCase):
    def test_new_revisit_invalid_and_no_repeated_boundary_bonus(self):
        env=CoverageEnv(np.ones((3,3),bool),(0,0),milestones=())
        _,reward,_,_,_=env.step(3)
        self.assertAlmostEqual(reward,2.45)
        _,reward,_,_,_=env.step(2)
        self.assertAlmostEqual(reward,-.55)
        before=int(env.visited.sum())
        _,reward,_,_,_=env.step(0)
        self.assertAlmostEqual(reward,-2.05)
        self.assertEqual(int(env.visited.sum()),before)
        self.assertAlmostEqual(env.metrics()['redundancy'],2/3)

    def test_completion_reward_and_absorbing_episode(self):
        env=CoverageEnv(np.ones((1,2),bool),(0,0),milestones=())
        _,reward,terminated,truncated,metrics=env.step(3)
        self.assertAlmostEqual(reward,22.45)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(metrics['coverage'],1.)
        with self.assertRaises(RuntimeError):
            env.step(2)

    def test_time_limit_not_termination(self):
        env=CoverageEnv(np.ones((3,3),bool),(0,0),max_steps=1,milestones=())
        _,_,terminated,truncated,_=env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)


class LearningTests(unittest.TestCase):
    def test_all_network_variants_backward_and_dueling_identity(self):
        torch.set_num_threads(1)
        for variant in ('improved','dqn','dueling','no_per','no_encoding'):
            net=QNetwork((8,8),variant)
            state=torch.randn(2,3,8,8)
            values=net(state)
            self.assertEqual(tuple(values.shape),(2,4))
            if variant!='dqn':
                torch.testing.assert_close(values.mean(1,keepdim=True),net.value(net.encoder(state)))
            values.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))

    def test_per_priority_distribution_and_weights(self):
        buffer=ReplayBuffer(4,alpha=1.,seed=42)
        for i in range(4):
            buffer.add((np.array([i]),i,1.,np.array([i]),0.))
        buffer.update(np.array([0,1,2,3]),np.array([1.,1.,1.,20.]))
        fields,indices,weights=buffer.sample(4000,beta=.4)
        self.assertGreater(np.mean(indices==3),.8)
        self.assertTrue(np.all((weights>0)&(weights<=1)))
        self.assertEqual(len(fields[0]),4000)


if __name__=='__main__':
    unittest.main()
