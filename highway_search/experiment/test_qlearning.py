"""Checks for tabular TD targets, public-observation encoding and persistence."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from qlearning import ObservationEncoder, QLearningAgent, CorridorEnv, evaluate_q


def blank_obs():
    return {'local_map':np.zeros((3,11,11),np.uint8),
            'global_map':np.zeros((3,32,32),np.uint8),
            'flying_time':np.array([255],np.uint8)}


class QLearningContracts(unittest.TestCase):
    def test_terminal_target_excludes_bootstrap(self):
        a=QLearningAgent(alpha=.1,gamma=.95)
        a.q[0,2]=1.;a.q[1,:]=100.
        a.update(0,2,2.,1,True)
        self.assertAlmostEqual(float(a.q[0,2]),1.1,places=6)
        self.assertEqual(a.visits[0,2],1)

    def test_nonterminal_target_and_online_update_count(self):
        a=QLearningAgent(alpha=.1,gamma=.95)
        a.q[0,2]=1.;a.q[1,4]=4.
        td=a.update(0,2,2.,1,False)
        self.assertAlmostEqual(td,4.8)
        self.assertAlmostEqual(float(a.q[0,2]),1.48,places=6)
        self.assertEqual(a.timesteps,1)

    def test_observed_prior_direction_battery_and_corridor(self):
        enc=ObservationEncoder()
        for r,c,sector in [(15,25,0),(5,15,2),(15,5,4),(25,15,6)]:
            obs=blank_obs();obs['global_map'][0,r,c]=80
            self.assertEqual(enc.features(obs)[1],sector)
            self.assertTrue(0<=enc.encode(obs)<enc.n_states)
        obs=blank_obs()
        self.assertEqual(enc.features(obs)[0],15)
        self.assertEqual(enc.features(obs)[1],8)
        self.assertEqual(enc.features(obs)[-1],5)
        before=enc.encode(obs)
        obs['local_map'][1,5,4]=255
        self.assertEqual(enc.features(obs)[0],14)
        self.assertNotEqual(before,enc.encode(obs))
        obs['flying_time'][:]=0
        self.assertEqual(enc.features(obs)[-1],0)

    def test_discovery_depletes_prior_feature_without_true_map(self):
        a=blank_obs();a['global_map'][0,15,25]=100
        enc=ObservationEncoder()
        self.assertEqual(enc.features(a)[3],4)
        a['global_map'][2,15,25]=100
        self.assertEqual(enc.features(a)[1],8)
        self.assertEqual(enc.features(a)[3],0)
        with self.assertRaises(ValueError):
            enc.encode({'local_map':np.zeros((3,10,10)),'global_map':a['global_map'],
                        'flying_time':a['flying_time']})

    def test_checkpoint_preserves_q_visits_and_rng(self):
        a=QLearningAgent(seed=55)
        a.update(0,1,3.,1,True)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'agent.npz';a.save(path);b=QLearningAgent.load(path)
            np.testing.assert_array_equal(a.q,b.q)
            np.testing.assert_array_equal(a.visits,b.visits)
            self.assertEqual(a.timesteps,b.timesteps)
            self.assertEqual([a.act(1,.3) for _ in range(30)],
                             [b.act(1,.3) for _ in range(30)])

    def test_batched_greedy_evaluation_does_not_update_table(self):
        a=QLearningAgent()
        obs=blank_obs();state=a.encoder.encode(obs);a.q[state,3]=8.
        batch={k:np.stack([v,v]) for k,v in obs.items()}
        before=a.q.copy()
        actions,q,_=a.predict(batch,deterministic=True)
        np.testing.assert_array_equal(actions,[3,3])
        self.assertEqual(q.shape,(2,5))
        np.testing.assert_array_equal(before,a.q)
        self.assertEqual(a.timesteps,0)

    def test_production_reward_and_episode_contract(self):
        env=CorridorEnv(split='validation',stop_mode='land')
        try:
            obs,_=env.reset(seed=1234,options={'scenario_index':0})
            self.assertEqual(env.drone.position.tolist(),[36,0])
            start_bat=env.drone.battery_level
            _,reward,done,truncated,_=env.step(0)
            self.assertEqual(reward,-1.)
            self.assertAlmostEqual(env.drone.battery_level,start_bat-.2)
            self.assertFalse(done or truncated)
            _,reward,done,truncated,_=env.step(4)
            self.assertEqual(reward,0.)
            self.assertTrue(done)
            self.assertFalse(truncated)
        finally:
            env.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
