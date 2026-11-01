"""One frozen-model evaluation of the first seed yielding exactly 10 road targets.

The original scene generator, prior, sensor, action, reward and termination
rules are preserved. Only scenario selection differs from the fixed test split.
No fitting, checkpoint selection or retry based on the outcome is performed.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import random
import sys

import gymnasium as gym
import numpy as np
import torch

from adapter import CorridorEnv, DATASET, ROOT, geometry
from highway_env import heldout_layout_hashes
from preprocess import generate_episode
from run import CustomDQN, write_json


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k:native(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)):
        return [native(v) for v in value]
    return value


class FixedSceneEnv(CorridorEnv):
    """Keep the production environment components; reset to an explicit scene."""

    def __init__(self, objects, prior, scenario_seed):
        self.fixed_objects = objects.copy()
        self.fixed_prior = prior.copy()
        self.fixed_seed = scenario_seed
        super().__init__(split='validation', stop_mode='land')

    def reset(self, seed=None, options=None):
        # This mirrors HighwaySearchEnv.reset, replacing only world scene loading.
        # Fixed-split reset with scenario_index also consumes no scene RNG draws.
        gym.Env.reset(self, seed=seed)
        self._steps = 0
        self._total_reward = 0.
        self.action_values = None
        self.world.rng = self.np_random
        self.world.scenario_seed = self.fixed_seed
        self.world.scenario_index = -1
        self.world._object_map = self.fixed_objects.copy()
        self.world._prior_knowledge_map = self.fixed_prior.copy()
        self.drone._coverage_map = None
        self.drone.reset(rng=self.np_random)
        self.stopping_criteria.reset()
        return self.state_space.get_state(), self._info()


def first_sparse_seed(count):
    family = 4 << 32
    for index in range(1_000_000):
        seed = family + index
        n = max(1, int(np.round(np.random.default_rng(seed).normal(100, 30))))
        if n == count:
            return seed, index
    raise RuntimeError('No eligible seed in the predeclared search range')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--objects', type=int, default=10)
    p.add_argument('--episode-seed', type=int, default=1234)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output.resolve()
    torch.set_num_threads(2)
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)

    fraction, road, allowed, portals = geometry()
    seed, search_index = first_sparse_seed(args.objects)
    objects, prior, coarse, detail = generate_episode(fraction, seed)
    assert detail['n_objects'] == args.objects == int(objects.sum())
    assert not objects[~road].any()
    layout_hash = hashlib.sha256(objects.tobytes()).digest()
    assert layout_hash not in heldout_layout_hashes()
    np.savez_compressed(out/'scenario.npz', object_map=objects, prior_map=prior,
        prior_coarse=coarse, road=road, allowed=allowed, road_fraction=fraction,
        scenario_seed=np.uint64(seed))

    model_path = ROOT.parent/'results/final_20261031/selected_model.zip'
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    expected_sha = 'b49f9d6a19dd7b2182927b8b8a63ec7766ea8cadbb1af0a284437143f39f0ee4'
    assert model_sha == expected_sha
    env = FixedSceneEnv(objects, prior, seed)
    model = CustomDQN.load(model_path, env=env, device=args.device)
    model.policy.set_training_mode(False)
    obs, initial = env.reset(seed=args.episode_seed)
    start_rc = env.drone.position.tolist()
    actions = []
    for step in range(1, 1001):
        action, q, _ = model.predict(obs, deterministic=True)
        action = int(action)
        old = env.drone.position.copy()
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append({'step':step, 'action':action, 'reward':reward,
            'battery':info['bat'], 'found':info['cw'], 'found_fraction':info['cwp'],
            'path_m':info['path_m'], 'position_rc':env.drone.position.tolist(),
            'invalid_move':bool(action < 4 and np.array_equal(old, env.drone.position)),
            'q_values':np.asarray(q).reshape(-1).tolist()})
        if terminated or truncated:
            break
    else:
        raise AssertionError('Production battery limit did not terminate episode')

    path = env.drone.flight_path.array.astype(int)
    assert allowed[path[:,0],path[:,1]].all()
    assert (np.abs(np.diff(path,axis=0)).sum(axis=1)==1).all()
    assert info['path_m'] == (len(path)-1)*20
    found = np.zeros((48,48), dtype=bool)
    coords = env.drone.found_object_positions.astype(int)
    if len(coords):
        found[coords[:,0],coords[:,1]] = True
    true_found = objects & found
    assert int(true_found.sum()) == info['cw']
    invalid = sum(a['invalid_move'] for a in actions)
    land_actions = sum(a['action']==4 for a in actions)
    assert len(actions) == len(path)-1+invalid+land_actions
    stop_reason = 'LAND' if actions[-1]['action']==4 else 'battery_exhausted'
    summary = {
        'experiment':'one_sparse_scene_frozen_model_probe',
        'scenario_seed':seed, 'seed_family':4, 'seed_search_index':search_index,
        'seed_selection_rule':'first index >=0 with round(Normal(100,30)) == requested count; no inference used for selection',
        'episode_seed':args.episode_seed, 'n_objects':args.objects,
        'road_cells':int(road.sum()), 'target_road_fraction':float(objects.sum()/road.sum()),
        'scenario_details':detail, 'model_sha256':model_sha,
        'model_selection_training_step':3752496, 'model_training_stop_step':4362984,
        'deterministic':True, 'training_performed':False,
        'initial_found':initial['cw'], 'found':info['cw'], 'missed':args.objects-info['cw'],
        'found_fraction':info['cwp'], 'reward':info['rew'], 'path_m':info['path_m'],
        'steps':len(actions), 'valid_moves':len(path)-1, 'invalid_moves':invalid,
        'land_actions':land_actions, 'stop_reason':stop_reason,
        'remaining_battery':info['bat'], 'battery_exhausted':bool(info['bat']<=0),
        'road_coverage':info['road_coverage'], 'start_rc':start_rc, 'end_rc':path[-1].tolist(),
        'path_rc':path.tolist(), 'true_found_rc':np.argwhere(true_found).tolist(),
        'missed_rc':np.argwhere(objects & ~found).tolist(),
        'false_positive_found_rc':np.argwhere(found & ~objects).tolist(),
        'heldout_exact_layout_duplicate':False, 'all_paths_within_corridor':True,
        'sensor':'original sigma=.2, FP=.0001, FN=.05, 11x11 FOV',
        'prior':'original sigma=.5, FP=.001, FN=.20; 12x12 block prior',
        'notes':'Single unusually sparse synthetic scenario on the training geography; no average-performance claim.'
    }
    summary = native(summary)
    actions = native(actions)
    write_json(out/'summary.json', summary)
    write_json(out/'actions.json', actions)
    np.savez_compressed(out/'outcome.npz', true_found=true_found, found_positions=found,
        coverage_map=env.drone.coverage_map, path_rc=path)
    with (out/'steps.csv').open('w',newline='',encoding='utf-8-sig') as f:
        keys=['step','action','reward','battery','found','found_fraction','path_m','position_rc','invalid_move']
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(actions)
    write_json(out/'runtime.json', {'python':sys.version,'torch':torch.__version__,
        'sb3':__import__('stable_baselines3').__version__,'device':str(model.device),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    env.close()
    print(json.dumps({k:v for k,v in summary.items() if k not in
        ['path_rc','true_found_rc','missed_rc','false_positive_found_rc']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
