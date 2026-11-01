"""Density and unchanged-environment contracts, plus the supplied urban checks."""
import hashlib
import importlib.util
import json
import unittest
import numpy as np

from adapter import UrbanSearchEnv,DATASET,ROOT
from highway_env import HighwaySearchEnv,heldout_layout_hashes
from preprocess import generate_episode


class DensityContracts(unittest.TestCase):
    def test_all_splits_satisfy_count_and_road_support(self):
        road=np.load(DATASET/'data/road_fraction.npy')>0
        self.assertEqual(int(road.sum()),683)
        for split,count in [('train',10000),('validation',120),('test',1000)]:
            with np.load(DATASET/f'data/{split}.npz') as z:
                self.assertEqual(len(z['scenario_seed']),count)
                counts=z['object_maps'].sum((1,2))
                self.assertTrue(((counts>=69)&(counts<=136)).all())
                self.assertFalse(z['object_maps'][:,~road].any())
                np.testing.assert_array_equal(counts,z['n_objects'])

    def test_accepted_seeds_reproduce_original_generator(self):
        fraction=np.load(DATASET/'data/road_fraction.npy')
        for split in ('train','validation','test'):
            with np.load(DATASET/f'data/{split}.npz') as z:
                for i in (0,len(z['scenario_seed'])//2,len(z['scenario_seed'])-1):
                    objects,prior,coarse,_=generate_episode(fraction,int(z['scenario_seed'][i]))
                    np.testing.assert_array_equal(objects,z['object_maps'][i])
                    np.testing.assert_array_equal(prior,z['prior_maps'][i])
                    np.testing.assert_array_equal(coarse,z['prior_coarse'][i])

    def test_online_sampler_density_holdout_and_seeded_reset(self):
        env=UrbanSearchEnv(split='train',online=True)
        try:
            for seed in range(100):
                obs,info=env.reset(seed=seed)
                self.assertTrue(69<=info['n_objects']<=136)
                self.assertTrue(.1<=info['target_fraction']<=.2)
                self.assertNotIn(hashlib.sha256(env.world.object_map.tobytes()).digest(),heldout_layout_hashes())
            a,ia=env.reset(seed=1234);b,ib=env.reset(seed=1234)
            self.assertEqual(ia['scenario_seed'],ib['scenario_seed'])
            for k in a:np.testing.assert_array_equal(a[k],b[k])
        finally:env.close()

    def test_adapter_preserves_urban_observations_rewards_and_occlusion(self):
        original=HighwaySearchEnv(split='validation');adapted=UrbanSearchEnv(split='validation')
        try:
            a,ia=original.reset(seed=42,options={'scenario_index':0})
            b,ib=adapted.reset(seed=42,options={'scenario_index':0})
            for k in a:np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(original.world.visibility,adapted.world.visibility)
            for action in (0,1,2,3,0,0,2,2,1,4):
                a,ra,da,ta,ia=original.step(action)
                b,rb,db,tb,ib=adapted.step(action)
                self.assertEqual((ra,da,ta),(rb,db,tb))
                for k in a:np.testing.assert_array_equal(a[k],b[k])
                np.testing.assert_array_equal(original.drone.coverage_map,adapted.drone.coverage_map)
                self.assertEqual(ia['cw'],ib['cw'])
                if da or ta:break
        finally:original.close();adapted.close()

    def test_neural_policy_and_reward_sources_match_highway(self):
        old=ROOT.parents[1]/'highway_search/OSM_Highway_Paper_Training_48x48_20m/vendor'
        for name in ('sb3_custom/custom_dqn_algorithm.py',
                     'sb3_custom/policies/local_global_feature_extractor.py',
                     'sb3_custom/policies/local_global_softmax_scaling_policy.py',
                     'sb3_custom/policies/softmax_scaling_network.py',
                     'drone_grid_env/envs/state.py','drone_grid_env/envs/reward.py',
                     'drone_grid_env/envs/stopping_criteria.py','drone_grid_env/envs/action.py'):
            self.assertEqual((old/name).read_bytes().replace(b'\r\n',b'\n'),
                             (DATASET/'vendor'/name).read_bytes().replace(b'\r\n',b'\n'),name)


if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('urban_data_contracts',DATASET/'tests/test_training_data.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    suite=unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromModule(module),
        unittest.defaultTestLoader.loadTestsFromTestCase(DensityContracts)])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    reports=ROOT.parent/'reports';reports.mkdir(exist_ok=True)
    (reports/'density_checks.json').write_text(json.dumps({'tests_run':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'passed':result.wasSuccessful()},indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
