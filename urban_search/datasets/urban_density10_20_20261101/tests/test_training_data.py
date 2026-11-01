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

    def test_buildings_block_movement_and_all_targets_are_reachable(self):
        from highway_env import HighwaySearchEnv
        env=HighwaySearchEnv(split='validation')
        env.reset(seed=8)
        from drone_grid_env.envs.action import ActionSpace
        free=~env.world.no_fly_zone_map
        self.assertTrue(env.world.no_fly_zone_map.any())
        self.assertTrue(free[tuple(env.drone.position)])
        self.assertFalse(np.any(env.world.object_map & ~free))
        for split in ['train','validation','test']:
            with np.load(ROOT/f'data/{split}.npz') as z:
                self.assertFalse(np.any(z['object_maps'] & ~free))
        found=False
        for row,col in np.argwhere(free):
            for action in range(4):
                dest=np.array([row,col])+ActionSpace.get_actions_to_flight_map()[ActionSpace(action)]
                if np.all(dest>=0) and np.all(dest<48) and not free[tuple(dest)]:
                    found=True;break
            if found:break
        self.assertTrue(found)
        env.drone._flight_path.reset()
        env.drone._flight_path.add(np.array([row,col],dtype=np.uint16))
        env.drone._coverage_map=None
        env.drone._observation=None
        before_battery=env.drone.battery_level
        _,reward,_,_,_=env.step(action)
        np.testing.assert_array_equal(env.drone.position,[row,col])
        self.assertEqual(reward,-1.0)
        self.assertAlmostEqual(before_battery-env.drone.battery_level,.2)
        env.close()

    def test_occlusion_precedes_noise_and_prevents_discovery(self):
        from highway_env import HighwaySearchEnv
        from drone_grid_env.envs.world.sim_world import Uncertainty
        env=HighwaySearchEnv(split='validation')
        world=env.world
        world.config.observation_uncertainty=Uncertainty(0.,0.,0.)
        free=~world.no_fly_zone_map
        found=False
        for r,c in np.argwhere(free):
            for i,j in np.argwhere(~world.visibility[r,c]):
                rr,cc=r+i-5,c+j-5
                if 0<=rr<48 and 0<=cc<48 and free[rr,cc]:
                    found=True;break
            if found:break
        self.assertTrue(found,'There must be an actual blocked ray between free cells')
        world._object_map[:]=False
        world._object_map[rr,cc]=True
        self.assertEqual(world.create_observation(np.array([r,c]),(11,11))[i,j],0)
        self.assertEqual(world.create_observation(np.array([rr,cc]),(11,11))[5,5],1)
        env.drone._flight_path.reset();env.drone._flight_path.add(np.array([r,c],dtype=np.uint16))
        env.drone._observation=None;env.drone._coverage_map=None;env.drone._found_objects.clear()
        env.drone.discover_objects()
        self.assertEqual(len(env.drone.found_object_positions),0)
        self.assertEqual(env.drone.coverage_map[rr,cc],0)
        env.close()

    def test_visibility_is_symmetric_and_free_cells_connected(self):
        from scipy.ndimage import label
        free=np.load(ROOT/'data/navigable_mask.npy')
        visibility=np.load(ROOT/'data/visibility_lookup.npy')
        self.assertEqual(label(free)[1],1)
        for r,c in np.argwhere(free):
            self.assertTrue(visibility[r,c,5,5])
            for i,j in np.argwhere(visibility[r,c]):
                rr,cc=r+i-5,c+j-5
                self.assertTrue(free[rr,cc])
                self.assertTrue(visibility[rr,cc,10-i,10-j])

if __name__=='__main__': unittest.main(verbosity=2)
