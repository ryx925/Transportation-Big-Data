"""Contracts for 10 m urban density, geometry, occlusion and battery."""
import hashlib
import unittest
import numpy as np
from adapter import UrbanSearchEnv,DATASET
from urban10m import geometry,heldout_layout_hashes,load_split
from urban_generation import generate_episode


class Contracts(unittest.TestCase):
    def test_splits_density_reproducibility_and_no_overlap(self):
        maps=geometry();road=maps['road_fraction']>0
        self.assertEqual(road.shape,(96,96));self.assertEqual(int(road.sum()),2293)
        self.assertFalse((road&maps['no_fly_mask']).any());hashes=[]
        self.assertEqual(maps['visibility_lookup'].shape,(96,96,5,5))
        for split,n in [('train',10000),('validation',120),('test',1000)]:
            z=load_split(split);self.assertEqual(len(z['scenario_seed']),n)
            counts=z['object_maps'].sum((1,2));self.assertTrue(((counts>=230)&(counts<=458)).all())
            self.assertFalse(z['object_maps'][:,~road].any())
            group={hashlib.sha256(m.tobytes()).digest() for m in z['object_maps']}
            self.assertEqual(len(group),n);hashes.append(group)
            for i in [0,n-1]:
                o,p,c,_=generate_episode(maps['road_fraction'],int(z['scenario_seed'][i]))
                np.testing.assert_array_equal(o,z['object_maps'][i]);np.testing.assert_array_equal(p,z['prior_maps'][i])
                np.testing.assert_array_equal(c,z['prior_coarse'][i])
        for i in range(3):
            for j in range(i):self.assertFalse(hashes[i]&hashes[j])

    def test_shapes_online_sampling_and_energy_per_metre(self):
        from stable_baselines3.common.env_checker import check_env
        from drone_grid_env.envs.action import ActionSpace
        env=UrbanSearchEnv(split='train',online=True)
        try:
            check_env(env,warn=True)
            for seed in range(12):
                obs,info=env.reset(seed=seed)
                self.assertTrue(230<=info['n_objects']<=458)
                self.assertNotIn(hashlib.sha256(env.world.object_map.tobytes()).digest(),heldout_layout_hashes())
                self.assertEqual(obs['local_map'].shape,(3,5,5));self.assertEqual(obs['global_map'].shape,(3,32,32))
                self.assertTrue(env.observation_space.contains(obs))
            env.reset(seed=42);p=env.drone.position.astype(int);actions=ActionSpace.get_actions_to_flight_map()
            a=next(a for a,d in actions.items() if env.drone._valid_new_position(p+d))
            b=next(b for b,d in actions.items() if np.array_equal(d,-actions[a]))
            env.step(int(a));_,_,_,_,info=env.step(int(b))
            self.assertEqual(info['path_m'],20);self.assertAlmostEqual(info['bat'],74.8)
            _,_,done,_,info=env.step(4);self.assertTrue(done);self.assertAlmostEqual(info['bat'],74.6)
        finally:env.close()

    def test_occlusion_coverage_and_hidden_prior_preservation(self):
        env=UrbanSearchEnv(split='validation')
        try:
            env.reset(seed=8);vis=env.world.visibility;allowed=~env.world.no_fly_zone_map
            example=None
            for r,c in np.argwhere(allowed):
                if r<2 or c<2 or r>=94 or c>=94:continue
                hidden=allowed[r-2:r+3,c-2:c+3]&~vis[r,c]
                if hidden.any():example=(int(r),int(c),hidden);break
            self.assertIsNotNone(example);r,c,hidden=example
            env.world._object_map=np.ones((96,96),bool)
            obs=env.world.create_observation(np.array([r,c]),np.array([5,5]))
            self.assertFalse(obs[~vis[r,c]].any())
            env.drone._flight_path.reset();env.drone._flight_path.add(np.array([r,c],np.uint16));env.drone._coverage_map=None
            expected=np.zeros((96,96),np.uint8);expected[r-2:r+3,c-2:c+3]=vis[r,c]*255
            np.testing.assert_array_equal(env.drone.coverage_map,expected)
            from urban_planners import VisibleGreedy,VisibleRolling
            for cls in [VisibleGreedy,VisibleRolling]:
                planner=cls(np.ones((96,96),bool),allowed,np.ones((96,96))*255,vis)
                before=planner.weights[r-2:r+3,c-2:c+3].copy()
                planner.observe([r,c],np.zeros((5,5),bool))
                np.testing.assert_array_equal(planner.weights[r-2:r+3,c-2:c+3][hidden],before[hidden])
                self.assertEqual(len(planner.footprints[planner.index[r,c]]),vis[r,c].sum())
        finally:env.close()

    def test_exhaustion_exactly_at_750(self):
        from drone_grid_env.envs.action import ActionSpace
        env=UrbanSearchEnv(split='validation')
        try:
            env.reset(seed=7);selected=None
            for r,c in np.argwhere(~env.world.no_fly_zone_map):
                for a,d in ActionSpace.get_actions_to_flight_map().items():
                    if not env.drone._valid_new_position(np.array([r,c],int)+d):selected=(r,c,a);break
                if selected:break
            r,c,a=selected
            env.drone._flight_path.reset();env.drone._flight_path.add(np.array([r,c],np.uint16))
            env.drone._coverage_map=env.drone._observation=None
            for step in range(1,751):
                _,_,done,trunc,_=env.step(int(a));self.assertEqual(done,step==750);self.assertFalse(trunc)
            self.assertLessEqual(env.drone.battery_level,0)
        finally:env.close()


if __name__=='__main__':unittest.main(verbosity=2)
