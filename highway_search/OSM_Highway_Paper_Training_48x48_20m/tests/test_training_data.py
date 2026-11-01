import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocess import generate_object_map, build_prior

class DatasetContract(unittest.TestCase):
    def test_targets_are_unique_binary_road_cells(self):
        fraction = np.load(ROOT/'data/road_fraction.npy')
        a, detail = generate_object_map(fraction, np.random.default_rng(123))
        self.assertEqual(a.shape, (48,48))
        self.assertEqual(a.dtype, np.bool_)
        self.assertEqual(int(a.sum()), detail['n_objects'])
        self.assertFalse(np.any(a & (fraction <= 0)))
        again, _ = generate_object_map(fraction, np.random.default_rng(123))
        np.testing.assert_array_equal(a, again)

    def test_prior_matches_author_algorithm_byte_for_byte(self):
        import bootstrap
        from drone_grid_env.envs.world.sim_world import SimWorld, SimWorldConfig, PriorKnowledge, Uncertainty
        fraction = np.load(ROOT/'data/road_fraction.npy')
        objects, _ = generate_object_map(fraction, np.random.default_rng(9))
        actual, coarse = build_prior(objects, 2026)
        world = SimWorld.__new__(SimWorld)
        world.size = (48,48)
        world.rng = np.random.default_rng(2026)
        world.config = SimWorldConfig(prior_knowledge=PriorKnowledge(None,(12,12),Uncertainty(.5,.001,.2)))
        world._object_map = objects
        world._prior_knowledge_map = None
        np.testing.assert_array_equal(actual, world.prior_knowledge)
        self.assertEqual(coarse.shape, (12,12))
        np.testing.assert_array_equal(actual, coarse.repeat(4,0).repeat(4,1))

    def test_splits_are_disjoint(self):
        seed_sets=[]; hash_sets=[]
        import hashlib
        for split in ['train','validation','test']:
            with np.load(ROOT/f'data/{split}.npz',allow_pickle=False) as a:
                seed_sets.append(set(a['scenario_seed'].tolist()))
                maps=a['object_maps']
                self.assertTrue(np.isin(maps,[0,1]).all())
                hash_sets.append({hashlib.sha256(m.tobytes()).hexdigest() for m in maps})
                self.assertTrue((maps.sum((1,2))==a['n_objects']).all())
        for i in range(3):
            for j in range(i):
                self.assertFalse(seed_sets[i] & seed_sets[j])
                self.assertFalse(hash_sets[i] & hash_sets[j])

class EnvironmentContract(unittest.TestCase):
    def test_original_four_action_mode_and_online_holdout(self):
        import hashlib
        from highway_env import HighwaySearchEnv,heldout_layout_hashes
        env=HighwaySearchEnv(split='train',online=True,stop_mode='all_objects')
        obs,_=env.reset(seed=77)
        self.assertEqual(env.action_space.n,4)
        self.assertEqual(obs['global_map'].shape,(3,32,32))
        self.assertNotIn(hashlib.sha256(env.world.object_map.tobytes()).digest(),heldout_layout_hashes())
        self.assertEqual(env.world.scenario_seed>>32,1)
        env.close()

    def test_observation_and_gym_contract(self):
        from highway_env import HighwaySearchEnv
        from stable_baselines3.common.env_checker import check_env
        env=HighwaySearchEnv(split='validation')
        obs,_=env.reset(seed=42)
        self.assertEqual(set(obs),{'global_map','local_map','flying_time'})
        self.assertEqual(obs['global_map'].shape,(3,32,32))
        self.assertEqual(obs['local_map'].shape,(3,11,11))
        self.assertEqual(obs['flying_time'].shape,(1,))
        self.assertTrue(all(a.dtype==np.uint8 for a in obs.values()))
        self.assertEqual(env.action_space.n,5)
        check_env(env,warn=True)
        env.close()

    def test_seeded_reset_and_stop(self):
        from highway_env import HighwaySearchEnv
        env=HighwaySearchEnv(split='validation')
        first,_=env.reset(seed=888)
        first_map=env.world.object_map.copy()
        again,_=env.reset(seed=888)
        np.testing.assert_array_equal(first_map,env.world.object_map)
        for name in first: np.testing.assert_array_equal(first[name],again[name])
        _,_,done,truncated,_=env.step(4)
        self.assertTrue(done)
        self.assertFalse(truncated)
        env.close()

    def test_boundary_is_blocked_but_nonroad_is_not_a_nofly_zone(self):
        from highway_env import HighwaySearchEnv
        env=HighwaySearchEnv(split='validation')
        env.reset(seed=8)
        self.assertFalse(env.world.no_fly_zone_map.any())
        env.drone._flight_path.reset()
        env.drone._flight_path.add(np.array([0,0],dtype=np.uint16))
        env.drone._coverage_map=None
        env.drone._observation=None
        _,reward,_,_,_=env.step(0)
        np.testing.assert_array_equal(env.drone.position,[0,0])
        self.assertEqual(reward,-1.0)
        env.close()

if __name__=='__main__': unittest.main(verbosity=2)
