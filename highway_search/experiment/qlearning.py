"""Tabular Q-learning baseline for the unchanged highway corridor environment.

Only observation compression and the learning algorithm differ from the DQN
experiment. No ground-truth map/count, action masking, route repair or new
reward is supplied to the agent. Validation selects a checkpoint before test.
"""
from pathlib import Path
from collections import deque
import argparse
import csv
import hashlib
import json
import random
import shutil
import time
import traceback

import numpy as np
import torch
import yaml

from adapter import CorridorEnv, DATASET, ROOT
from run import evaluate, write_json


class ObservationEncoder:
    """Finite aggregation of the same public observations given to the DQN.

    This compression is lossy: a Q table cannot represent the full image state.
    The residual-prior heuristic is a feature, not a reward or forced action.
    """

    version = 'highway_observation_aggregation_v1'
    names = ('free_neighbor_mask', 'residual_prior_sector', 'prior_distance_bin',
             'remaining_prior_fraction_bin', 'local_found_density_bin', 'battery_bin')
    radices = (16, 9, 4, 5, 4, 6)
    n_states = int(np.prod(radices))  # 69,120 rows; five actions in each row.

    def __init__(self):
        # A 3x3 pooled cell has center 3*j+1 in the 95x95 centered map.
        # The drone is at (47,47), so its offset from that center is explicit.
        rr, cc = np.indices((32, 32))
        dy, dx = 3*rr+1-47, 3*cc+1-47
        self.distance = np.hypot(dy, dx).ravel()
        self.sectors = (np.floor((np.arctan2(-dy, dx) % (2*np.pi)) /
                                (np.pi/4) + .5).astype(int) % 8).ravel()
        self.near_weight = 1/(1+self.distance)

    def features(self, obs):
        local = np.asarray(obs['local_map'])
        global_map = np.asarray(obs['global_map'])
        if local.shape != (3,11,11) or global_map.shape != (3,32,32):
            raise ValueError('Expected production local/global observation shapes')
        mask = sum((int(local[1,r,c] == 0) << a)
                   for a,(r,c) in enumerate(((5,4),(5,6),(4,5),(6,5))))
        prior = global_map[0].astype(np.float32).ravel()
        found = global_map[2].astype(np.float32).ravel()
        residual = np.maximum(prior-found, 0.)
        total = float(residual.sum())
        if total > 0:
            scores = np.bincount(self.sectors, weights=residual*self.near_weight, minlength=8)
            direction = int(scores.argmax())
            weights = residual*(self.sectors == direction)
            distance = float(np.dot(weights, self.distance)/weights.sum())
            distance_bin = int(np.searchsorted([5.,12.,24.], distance, side='right'))
        else:
            direction, distance_bin = 8, 0
        ratio = total/max(float(prior.sum()), 1.)
        remaining_bin = int(np.searchsorted([.1,.35,.65,.9], ratio, side='right'))
        found_count = int(np.count_nonzero(local[2]))
        density_bin = int(np.searchsorted([0,3,10], found_count, side='left'))
        battery = int(np.asarray(obs['flying_time']).reshape(-1)[0])
        battery_bin = min(5, battery*6//256)
        return mask, direction, distance_bin, remaining_bin, density_bin, battery_bin

    def encode(self, obs):
        state = 0
        for value, radix in zip(self.features(obs), self.radices):
            if not 0 <= value < radix:
                raise ValueError('Observation feature outside declared state space')
            state = state*radix+value
        return state


class QLearningAgent:
    def __init__(self, alpha=.1, gamma=.95, seed=1234):
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError('Invalid alpha or gamma')
        self.encoder = ObservationEncoder()
        self.q = np.zeros((self.encoder.n_states,5), dtype=np.float32)
        self.visits = np.zeros_like(self.q, dtype=np.uint32)
        self.alpha, self.gamma = float(alpha), float(gamma)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.timesteps = 0
        self.eval_predictions = self.eval_unseen_states = 0

    def act(self, state, epsilon):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(5))
        values = self.q[state]
        # Random tie-breaking during training; no actions are masked.
        return int(self.rng.choice(np.flatnonzero(values == values.max())))

    def update(self, state, action, reward, next_state, terminated):
        target = float(reward)
        if not terminated:
            target += self.gamma*float(self.q[next_state].max())
        td = target-float(self.q[state,action])
        self.q[state,action] += self.alpha*td
        self.visits[state,action] += 1
        self.timesteps += 1
        return td

    def predict(self, observation, deterministic=True):
        if not deterministic:
            raise ValueError('Evaluation must be greedy; use act() for training')
        batched = np.asarray(observation['local_map']).ndim == 4
        observations = [{k:v[i] for k,v in observation.items()}
                        for i in range(len(observation['local_map']))] if batched else [observation]
        ids = np.array([self.encoder.encode(o) for o in observations], dtype=int)
        values = self.q[ids]
        actions = values.argmax(axis=1)  # Fixed lowest-index tie-break at evaluation.
        self.eval_predictions += len(ids)
        self.eval_unseen_states += int((~self.visits[ids].any(axis=1)).sum())
        return (actions if batched else actions[0]), values, None

    def save(self, path):
        metadata = {'alpha':self.alpha, 'gamma':self.gamma, 'seed':self.seed,
                    'timesteps':self.timesteps, 'encoder_version':self.encoder.version,
                    'rng_state':self.rng.bit_generator.state}
        with Path(path).open('wb') as f:
            np.savez_compressed(f, q=self.q, visits=self.visits,
                                metadata=np.array(json.dumps(metadata)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['metadata'].item()))
            agent = cls(meta['alpha'], meta['gamma'], meta['seed'])
            if meta['encoder_version'] != agent.encoder.version or z['q'].shape != agent.q.shape:
                raise ValueError('Checkpoint and encoder are incompatible')
            agent.q[:] = z['q']
            agent.visits[:] = z['visits']
        agent.timesteps = meta['timesteps']
        agent.rng.bit_generator.state = meta['rng_state']
        return agent


def evaluate_q(agent, split, episodes):
    agent.eval_predictions = agent.eval_unseen_states = 0
    summary, rows = evaluate(agent, split, 'land', count=episodes, deterministic=True)
    summary.update(policy='tabular_q_learning', encoder_version=agent.encoder.version,
                   timesteps=agent.timesteps, unseen_state_action_fraction=(
                       agent.eval_unseen_states/max(1,agent.eval_predictions)))
    return summary, rows


def sparse_probe(agent, output):
    """Reuse the previously requested 10-target case only after selection."""
    scene = ROOT.parent/'results/sparse10_seed17179873140_20261031_retry001/scenario.npz'
    if not scene.exists():
        return
    from sparse_probe import FixedSceneEnv
    with np.load(scene) as z:
        env = FixedSceneEnv(z['object_map'], z['prior_map'], int(z['scenario_seed']))
    try:
        obs, initial = env.reset(seed=1234)
        invalid = 0
        for step in range(1,1001):
            action, _, _ = agent.predict(obs, deterministic=True)
            old = env.drone.position.copy()
            obs, _, done, trunc, info = env.step(int(action))
            invalid += int(action < 4 and np.array_equal(old,env.drone.position))
            if done or trunc:
                break
        else:
            raise AssertionError('Sparse episode did not terminate')
        path = env.drone.flight_path.array.tolist()
        write_json(output/'sparse10_summary.json', {
            'scenario_seed':17179873140,'episode_seed':1234,'n_objects':10,
            'initial_found':int(initial['cw']),'found':int(info['cw']),
            'found_fraction':float(info['cwp']),'reward':float(info['rew']),
            'path_m':float(info['path_m']),'steps':step,'invalid_moves':invalid,
            'battery_exhausted':bool(info['bat'] <= 0),'road_coverage':float(info['road_coverage']),
            'policy':'tabular_q_learning','selected_training_step':agent.timesteps,'path_rc':path})
    finally:
        env.close()


def write_comparison(output, q_summary, actual_steps):
    source = ROOT.parent/'results/final_20261031/test_summary.json'
    if not source.exists():
        return
    dqn = json.loads(source.read_text())
    result = {'qlearning':q_summary,'dqn':dqn,
              'same_environment_and_fixed_test_scenarios':q_summary['episodes'] == 1000,
              'same_training_budget':actual_steps == 4362984,
              'qlearning_training_steps':actual_steps,'dqn_training_steps':4362984,
              'difference_in_qlearning':'Lossy discrete aggregation of the public observations; table-based one-step TD, epsilon-greedy exploration.',
              'validation_selection':'Q-learning greedy mean reward; historical DQN stochastic mean reward.'}
    write_json(output/'comparison.json', result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=500000)
    p.add_argument('--alpha',type=float,default=.1)
    p.add_argument('--gamma',type=float,default=.95)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--eval-every',type=int,default=50000)
    p.add_argument('--validation-episodes',type=int,default=120)
    p.add_argument('--test-episodes',type=int,default=1000)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    if args.smoke:
        args.steps, args.eval_every = 1024, 512
        args.validation_episodes, args.test_episodes = 4, 8
    if min(args.steps,args.eval_every,args.validation_episodes,args.test_episodes) <= 0:
        p.error('Steps, interval and episode counts must be positive')
    if args.validation_episodes > 120 or args.test_episodes > 1000:
        p.error('Episode count exceeds the existing fixed split')
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    agent = QLearningAgent(args.alpha,args.gamma,args.seed)
    config = yaml.safe_load((DATASET/'configs/author_env_config_land.yaml').read_text())
    settings = dict(vars(args),output=str(output),method='tabular_q_learning',
        actions=['west','east','north','south','LAND'],corridor_constraint_preserved=True,
        additional_obstacles_or_no_fly_zones=False,reward_config=config['rewards'],
        encoder={'version':agent.encoder.version,'features':agent.encoder.names,
                 'radices':agent.encoder.radices,'n_states':agent.encoder.n_states,
                 'description':'Residual=max(global_prior-global_found,0); eight sector masses weighted by 1/(1+distance); finite aggregation of observed maps, no ground truth.'},
        epsilon={'initial':1.,'final':.05,'linear_decay_fraction':.8},
        observation_information='Same public observations as DQN, compressed lossily; no privileged object-map/count.',
        checkpoint_selection='Highest greedy validation mean reward; fixed indices and reset seeds.',
        test_protocol='Frozen checkpoint; greedy, lowest-index tie-break; same fixed test indices and seeds.',
        q_initialization=0.,updates_per_transition=1,training_environments=1)
    write_json(output/'settings.json',settings)
    source = output/'source'
    source.mkdir()
    hashes = {}
    for src in (Path(__file__),ROOT/'adapter.py',DATASET/'configs/author_env_config_land.yaml',
                DATASET/'preprocess.py'):
        shutil.copy2(src,source/src.name)
        hashes[src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
    write_json(output/'source_manifest.json',hashes)
    env = CorridorEnv(split='train',online=True,stop_mode='land')
    recent = deque(maxlen=100)
    start = time.perf_counter()
    best_reward = -float('inf')
    episodes = 0
    obs,_ = env.reset(seed=args.seed)
    state = agent.encoder.encode(obs)
    training_file = (output/'training_episodes.csv').open('w',newline='')
    writer = csv.DictWriter(training_file,fieldnames=['episode','timesteps','reward','found_fraction',
        'path_m','steps','battery_exhausted','epsilon'])
    writer.writeheader()
    try:
        for step in range(1,args.steps+1):
            epsilon = 1.-.95*min(1.,(step-1)/max(1.,args.steps*.8))
            action = agent.act(state,epsilon)
            next_obs,reward,done,truncated,info = env.step(action)
            next_state = agent.encoder.encode(next_obs)
            agent.update(state,action,reward,next_state,done)
            if done or truncated:
                episodes += 1
                row={'episode':episodes,'timesteps':step,'reward':float(info['rew']),
                     'found_fraction':float(info['cwp']),'path_m':float(info['path_m']),
                     'steps':int(info['stp']),'battery_exhausted':bool(info['bat']<=0),'epsilon':epsilon}
                writer.writerow(row)
                recent.append(row)
                obs,_ = env.reset()
                state = agent.encoder.encode(obs)
            else:
                obs,state = next_obs,next_state
            if step % 10000 == 0 or step == args.steps:
                training_file.flush()
                status={'status':'training','timesteps':step,'target_timesteps':args.steps,
                    'gradient_updates':None,'tabular_updates':agent.timesteps,'episodes':episodes,
                    'epsilon':epsilon,'elapsed_seconds':time.perf_counter()-start,
                    'visited_states':int(agent.visits.any(axis=1).sum()),
                    'recent_mean_found_fraction':float(np.mean([r['found_fraction'] for r in recent])) if recent else None,
                    'recent_mean_reward':float(np.mean([r['reward'] for r in recent])) if recent else None}
                write_json(output/'status.json',status)
                with (output/'progress.jsonl').open('a') as f:
                    f.write(json.dumps(status)+'\n')
                print(json.dumps(status),flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                q_before = hashlib.sha256(agent.q.tobytes()).hexdigest()
                val,_ = evaluate_q(agent,'validation',args.validation_episodes)
                assert q_before == hashlib.sha256(agent.q.tobytes()).hexdigest()
                with (output/'validation.jsonl').open('a') as f:
                    f.write(json.dumps(val)+'\n')
                if val['mean_reward'] > best_reward:
                    best_reward = val['mean_reward']
                    agent.save(output/'best_qtable.npz')
                    write_json(output/'best_validation.json',val)
                agent.save(output/'checkpoint.npz')
                print('Validation '+json.dumps(val),flush=True)
        agent.save(output/'last_qtable.npz')
        selected = QLearningAgent.load(output/'best_qtable.npz')
        write_json(output/'status.json',{'status':'evaluating_test','timesteps':agent.timesteps,
            'selected_training_step':selected.timesteps,'test_episodes':args.test_episodes})
        test,rows = evaluate_q(selected,'test',args.test_episodes)
        write_json(output/'test_summary.json',test)
        write_json(output/'test_episodes.json',rows)
        with (output/'test_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
            keys=['scenario_index','scenario_seed','found_fraction','reward','path_m','steps',
                  'road_coverage','invalid_moves','battery_exhausted']
            w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
        if not args.smoke:
            sparse_probe(selected,output)
            write_comparison(output,test,args.steps)
        write_json(output/'status.json',{'status':'complete','smoke':args.smoke,'timesteps':agent.timesteps,
            'tabular_updates':agent.timesteps,'selected_training_step':selected.timesteps,
            'episodes':episodes,'elapsed_seconds':time.perf_counter()-start})
        print('Test '+json.dumps(test),flush=True)
    except BaseException:
        agent.save(output/'interrupted_qtable.npz')
        write_json(output/'status.json',{'status':'interrupted_or_failed','timesteps':agent.timesteps,
                   'error':traceback.format_exc(),'exact_resumption_supported':False})
        raise
    finally:
        training_file.close()
        env.close()


if __name__ == '__main__':
    main()
