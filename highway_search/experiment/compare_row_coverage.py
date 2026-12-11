"""Frozen DQN versus geometry-only row coverage, exactly matched highway tests."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
from math import ceil
from fractions import Fraction
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
import yaml
from adapter import ROOT, DATASET, geometry, load_split
from evaluation_env import EvaluationEnv as CorridorEnv
from row_coverage import RowCoveragePlanner, path_actions
from run import CustomDQN, isolated_rng, write_json

OUT = ROOT.parent/'results/row_coverage_10m'
METRICS = ('found_fraction', 'steps', 'path_m', 'movement_steps', 'invalid_moves',
           'road_coverage', 'battery_exhausted', 'reward')


def action_budget(initial, flying, landing):
    """Upper bound from the cheapest action, without float rounding at integers."""
    cost = min(Fraction(str(flying)), Fraction(str(landing)))
    if cost <= 0:
        raise ValueError('Action energy costs must be positive')
    return ceil(Fraction(str(initial)) / cost)


def milestones(horizon):
    return sorted({t for t in (50, 100, 200, 300, 375, 500, 600, 750, horizon) if t <= horizon})


def finish_record(env, i, steps, invalid, curve, actions):
    info = env._info()
    curve = np.array(curve, float)
    assert np.all(np.diff(curve) >= -1e-12)
    config = env.drone.config
    horizon = action_budget(config.initial_battery_level, config.battery_usage_flying,
                            config.battery_usage_landing)
    assert steps <= horizon
    curve = np.pad(curve, (0, horizon+1-len(curve)), mode='edge')
    path = env.drone.flight_path.array.astype(int)
    return {'scenario_index': i, 'scenario_seed': int(info['scenario_seed']),
            'reset_seed': 1234+i, 'start_rc': path[0].tolist(),
            'number_of_objects': int(env.world.number_of_objects),
            'found_fraction': float(info['cwp']), 'steps': steps,
            'movement_steps': len(path)-1, 'path_m': float(info['path_m']),
            'invalid_moves': invalid, 'road_coverage': float(info['road_coverage']),
            'battery_exhausted': bool(info['bat'] <= 0), 'reward': float(info['rew']),
            'curve': curve.tolist(), 'actions': actions, 'path_rc': path.tolist(),
            'first_80_step': next((j for j, v in enumerate(curve[:steps+1]) if v >= .8), None),
            'first_90_step': next((j for j, v in enumerate(curve[:steps+1]) if v >= .9), None)}


def baseline_batch(indices, plans):
    rows = []
    env = CorridorEnv(split='test', stop_mode='land')
    try:
        for i in indices:
            _, info = env.reset(seed=1234+i, options={'scenario_index': i})
            key = ','.join(map(str, env.drone.position))
            planned = path_actions(plans[key]['path_rc']) + [4]
            curve, invalid, actions = [info['cwp']], 0, []
            for action in planned:
                old = env.drone.position.copy()
                _, _, done, trunc, info = env.step(action)
                invalid += int(action < 4 and np.array_equal(old, env.drone.position))
                actions.append(action)
                curve.append(info['cwp'])
                if done or trunc:
                    break
            assert done and invalid == 0
            r = finish_record(env, i, len(actions), invalid, curve, actions)
            r['planned_movement_steps'] = len(planned)-1
            assert r['battery_exhausted'] or r['road_coverage'] == 1.0
            rows.append(r)
    finally:
        env.close()
    return rows


def baseline(count, plans, output, workers=2):
    if count <= 12:
        return baseline_batch(range(count), plans)
    # Independent CPU evaluation only. Fixed per-scene RNG makes scheduling
    # immaterial; neither training nor environment dynamics is changed.
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(baseline_batch, range(i,min(i+25,count)), plans)
                 for i in range(0,count,25)]
        for task in as_completed(tasks):
            rows.extend(task.result())
            print(f'row_coverage {len(rows)}/{count}', flush=True)
            write_json(output/'status.json', {'phase':'row_coverage','episodes':len(rows)})
    return sorted(rows, key=lambda r:r['scenario_index'])


def dqn(count, output, model_path):
    torch.set_num_threads(2)
    envs = [CorridorEnv(split='test', stop_mode='land') for _ in range(min(12, count))]
    model = CustomDQN.load(model_path, env=envs[0], device='cuda')
    rows = []
    try:
        with isolated_rng():
            for offset in range(0, count, len(envs)):
                active = []
                for j, i in enumerate(range(offset, min(offset+len(envs), count))):
                    obs, info = envs[j].reset(seed=1234+i, options={'scenario_index': i})
                    active.append([j, i, obs, 0, [info['cwp']], []])
                while active:
                    batch = {k: np.stack([r[2][k] for r in active]) for k in active[0][2]}
                    actions, _, _ = model.predict(batch, deterministic=True)
                    nxt = []
                    for row, action in zip(active, actions):
                        j, i, _, invalid, curve, history = row
                        env = envs[j]
                        old = env.drone.position.copy()
                        obs, _, done, trunc, info = env.step(int(action))
                        invalid += int(action < 4 and np.array_equal(old, env.drone.position))
                        curve.append(info['cwp'])
                        history.append(int(action))
                        if done or trunc:
                            rows.append(finish_record(env, i, len(history), invalid, curve, history))
                        else:
                            nxt.append([j, i, obs, invalid, curve, history])
                    active = nxt
                if offset % 120 == 0:
                    print(f'dqn {len(rows)}/{count}', flush=True)
                    write_json(output/'status.json', {'phase': 'dqn', 'episodes': len(rows)})
    finally:
        for env in envs:
            env.close()
    return sorted(rows, key=lambda r:r['scenario_index'])


def summarize(rows):
    result = {'episodes': len(rows)}
    for k in METRICS:
        a = np.array([r[k] for r in rows], float)
        result['mean_'+k] = float(a.mean())
        result['std_'+k] = float(a.std(ddof=1)) if len(a)>1 else 0.0
    for t in milestones(len(rows[0]['curve'])-1):
        a = np.array([r['curve'][t] for r in rows])
        result[f'found_at_{t}'] = {'mean': float(a.mean()), 'std': float(a.std(ddof=1)) if len(a)>1 else 0.0}
    for threshold in (80, 90):
        reached = [r[f'first_{threshold}_step'] for r in rows if r[f'first_{threshold}_step'] is not None]
        result[f'reached_{threshold}'] = len(reached)
        result[f'mean_first_{threshold}_among_reached'] = float(np.mean(reached)) if reached else None
    result['all_found_episodes'] = sum(r['found_fraction'] == 1 for r in rows)
    mean_curve = np.array([r['curve'] for r in rows]).mean(axis=0)
    for threshold in (80, 90):
        indices = np.flatnonzero(mean_curve >= threshold/100)
        result[f'population_mean_reaches_{threshold}_at'] = int(indices[0]) if len(indices) else None
    return result


def audit(a, b):
    _, road, allowed, _ = geometry()
    seeds = load_split('test')['scenario_seed']
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x['scenario_index'] == y['scenario_index']
        assert x['scenario_seed'] == y['scenario_seed'] == int(seeds[x['scenario_index']])
        assert x['start_rc'] == y['start_rc']
        assert x['number_of_objects'] == y['number_of_objects']
        assert x['curve'][0] == y['curve'][0]
        for row in (x, y):
            path = np.array(row['path_rc'])
            assert allowed[path[:,0], path[:,1]].all()
            assert np.all(np.abs(np.diff(path,axis=0)).sum(axis=1) == 1)
            assert row['path_m'] == (len(path)-1)*10
            assert row['movement_steps'] + row['invalid_moves'] + row['actions'].count(4) == row['steps']
            covered = np.zeros_like(road)
            for r,c in path:
                covered[max(0,r-2):r+3,max(0,c-2):c+3] = True
            assert np.isclose(covered[road].mean(), row['road_coverage'])
    return {'paired_scenes':len(a), 'same_scenes_starts_initial_detections': True,
            'all_paths_legal_and_cardinal': True, 'all_step_distance_coverage_accounting_passed': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--model', type=Path, required=True, help='Checkpoint trained on the 10 m highway map')
    args = parser.parse_args()
    if not 1 <= args.count <= 1000 or args.workers < 1:
        parser.error('count must be 1..1000 and workers must be positive')
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    sha = hashlib.sha256(args.model.read_bytes()).hexdigest()
    config_file = DATASET / 'configs/author_env_config_land.yaml'
    config = yaml.safe_load(config_file.read_text())['drone']
    horizon = action_budget(config['initial_battery_level'], config['battery_usage_flying'],
                            config['battery_usage_landing'])
    _, road, allowed, portals = geometry()
    planner = RowCoveragePlanner(allowed, road)
    plans = {','.join(map(str,p)): planner.plan(p) for p in portals}
    write_json(output/'coverage_plans.json', plans)
    write_json(output/'settings.json', {'test_episodes':args.count, 'fov_cells':5, 'grid_m':10,
        'row_policy':'geometry-only clipped FoV-width boustrophedon with BFS connectors and geometric gap completion',
        'orientation_rule':'minimum complete geometric route length among 8 sweep orders for each start',
        'stop_rule':'row: complete geometric road coverage then LAND; DQN: frozen learned LAND',
        'maximum_actions':horizon, 'land_in_action_count':True,
        'battery':{k:config[k] for k in ('initial_battery_level', 'battery_usage_flying', 'battery_usage_landing')},
        'env_config_sha256':hashlib.sha256(config_file.read_bytes()).hexdigest(),
        'dqn_checkpoint':str(args.model),
        'curve_rule':'step0 includes initial detections; after stopping carry final discovery forward',
        'dqn_sha256':sha, 'test_sha256':hashlib.sha256((DATASET/'data/test.npz').read_bytes()).hexdigest(),
        'not_exact_fields2cover_binary':True, 'target_map_used_by_planner':'public road geometry only, no disease or prior'})
    row = baseline(args.count, plans, output, args.workers)
    write_json(output/'row_episodes.json', row)
    learned = dqn(args.count, output, args.model)
    write_json(output/'dqn_episodes.json', learned)
    checked = audit(row, learned)
    write_json(output/'audit.json', checked)
    comparison = {'row_coverage':summarize(row), 'dqn':summarize(learned), 'paired_differences_dqn_minus_row':{}}
    rng = np.random.default_rng(20261104)
    bootstrap = rng.integers(0, len(row), size=(5000,len(row)))
    for key in ('found_fraction', 'steps', 'path_m'):
        delta = np.array([y[key]-x[key] for x,y in zip(row,learned)])
        ci = np.quantile(delta[bootstrap].mean(axis=1), [.025,.975])
        comparison['paired_differences_dqn_minus_row'][key] = {
            'mean':float(delta.mean()), 'paired_scene_bootstrap95':ci.tolist(),
            'positive':int((delta>0).sum()), 'zero':int((delta==0).sum()), 'negative':int((delta<0).sum())}
    write_json(output/'comparison_summary.json', comparison)
    with (output/'paired_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields = ['scenario_index','scenario_seed','start_rc','number_of_objects']
        fields += [prefix+key for prefix in ('row_', 'dqn_') for key in METRICS]
        fields += [prefix+f'found_at_{t}' for prefix in ('row_', 'dqn_') for t in milestones(horizon)]
        w = csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for a,b in zip(row, learned):
            record = {k:a[k] for k in fields[:4]}
            for prefix, r in (('row_',a), ('dqn_',b)):
                record.update({prefix+k:r[k] for k in METRICS})
                record.update({prefix+f'found_at_{t}':r['curve'][t] for t in milestones(horizon)})
            w.writerow(record)
    with (output/'discovery_curves.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f); w.writerow(['action_step','row_mean','row_sd','dqn_mean','dqn_sd'])
        a = np.array([r['curve'] for r in row]); b = np.array([r['curve'] for r in learned])
        for t in range(horizon+1):
            w.writerow([t,a[:,t].mean(),a[:,t].std(ddof=1),b[:,t].mean(),b[:,t].std(ddof=1)])
    write_json(output/'status.json', {'status':'complete', 'episodes':len(row), 'elapsed_seconds':time.perf_counter()-started})
    print(json.dumps(comparison,indent=2),flush=True)


if __name__ == '__main__':
    main()
