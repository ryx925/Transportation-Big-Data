"""Use the author's CustomDQN and policy, with checkpointing and held-out evaluation."""
from pathlib import Path
from functools import partial
from contextlib import contextmanager
import argparse
import json
import random
import time
import traceback
import shutil
import numpy as np
import torch
import yaml
from adapter import CorridorEnv, DATASET, ROOT, load_split
from sb3_custom.custom_dqn_algorithm import CustomDQN
from sb3_custom.policies import LocalGlobalSoftmaxScalingPolicy
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def make_env(mode, rank, output):
    env = CorridorEnv(split='train', online=True, stop_mode=mode)
    env.reset(seed=1234 + rank)
    return Monitor(env, str(output / f'env_{rank:02d}.monitor.csv'),
                   info_keywords=('cwp', 'path_m', 'road_coverage'))


@contextmanager
def isolated_rng():
    state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def evaluate(model, split, mode, count=None, deterministic=True):
    """Fixed scenario indices, batched inference; no test episode used for selection."""
    count = len(load_split(split)['scenario_seed']) if count is None else count
    records = []
    with isolated_rng():
        random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)
        envs = [CorridorEnv(split=split, stop_mode=mode) for _ in range(min(12, count))]
        try:
            for offset in range(0, count, len(envs)):
                active = []
                for j, i in enumerate(range(offset, min(offset + len(envs), count))):
                    obs, _ = envs[j].reset(seed=1234 + i, options={'scenario_index': i})
                    active.append([j, i, obs, 0, {t: None for t in (100, 200, 300, 375, 500, 600, 750)}, 0])
                while active:
                    batch = {k: np.stack([row[2][k] for row in active]) for k in active[0][2]}
                    if model is None:
                        actions = np.random.randint(0, envs[0].action_space.n, len(active))
                    else:
                        actions, _, _ = model.predict(batch, deterministic=deterministic)
                    next_active = []
                    for row, action in zip(active, actions):
                        j, i, _, steps, milestones, invalid = row
                        env = envs[j]
                        old = env.drone.position.copy()
                        obs, reward, done, trunc, info = env.step(int(action))
                        invalid += int(int(action) < 4 and np.array_equal(old, env.drone.position))
                        steps += 1
                        if steps in milestones:
                            milestones[steps] = info['cwp']
                        if done or trunc:
                            for k in milestones:
                                if milestones[k] is None:
                                    milestones[k] = info['cwp']
                            records.append({'scenario_index': i, 'scenario_seed': info['scenario_seed'],
                                'found_fraction': info['cwp'], 'reward': info['rew'],
                                'path_m': info['path_m'], 'steps': steps,
                                'road_coverage': info['road_coverage'], 'invalid_moves': invalid,
                                'battery_exhausted': bool(info['bat'] <= 0),
                                'found_at_steps': milestones,
                                'path_rc': env.drone.flight_path.array.tolist()})
                        else:
                            next_active.append([j, i, obs, steps, milestones, invalid])
                    active = next_active
        finally:
            for env in envs:
                env.close()
    records.sort(key=lambda x: x['scenario_index'])
    result = {'split': split, 'episodes': count, 'deterministic': deterministic,
              'policy': 'random' if model is None else 'author_dqn',
              'milestone_rule': 'After termination, final found fraction is carried forward'}
    for name in ('found_fraction', 'reward', 'path_m', 'steps', 'road_coverage', 'invalid_moves', 'battery_exhausted'):
        a = np.array([r[name] for r in records], dtype=float)
        result['mean_' + name] = float(a.mean())
        result['std_' + name] = float(a.std(ddof=1)) if len(a) > 1 else 0.
    return result, records


class Tracking(BaseCallback):
    def __init__(self, output, mode):
        super().__init__()
        self.output, self.mode = output, mode
        self.last_status = self.last_eval = self.last_save = 0
        self.best = -float('inf')
        self.start = time.perf_counter()
        self.deadline = float('inf')

    def _on_step(self):
        if self.num_timesteps - self.last_status >= 1000:
            self.last_status = self.num_timesteps
            loss = float(self.model.logger.name_to_value.get('train/loss', float('nan')))
            episodes = list(self.model.ep_info_buffer)
            result = {'status': 'running', 'timesteps': self.num_timesteps, 'target_timesteps': 10000000,
                      'gradient_updates': int(self.model._n_updates),
                      'loss': loss if np.isfinite(loss) else None,
                      'elapsed_seconds': time.perf_counter() - self.start,
                      'mean_recent_reward': float(np.mean([e['r'] for e in episodes])) if episodes else None,
                      'mean_recent_found_fraction': float(np.mean([e['cwp'] for e in episodes])) if episodes else None}
            write_json(self.output / 'status.json', result)
            with (self.output / 'progress.jsonl').open('a') as f:
                f.write(json.dumps(result) + '\n')
            print(json.dumps(result), flush=True)
        if self.num_timesteps - self.last_save >= 50000:
            self.last_save = self.num_timesteps
            self.model.save(self.output / 'checkpoint')
        if self.num_timesteps - self.last_eval >= 10000:
            self.last_eval = self.num_timesteps
            # Author training YAML uses stochastic evaluation for model selection.
            result, _ = evaluate(self.model, 'validation', self.mode, deterministic=False)
            result['timesteps'] = self.num_timesteps
            with (self.output / 'validation.jsonl').open('a') as f:
                f.write(json.dumps(result) + '\n')
            if result['mean_reward'] > self.best:
                self.best = result['mean_reward']
                self.model.save(self.output / 'best_model')
                write_json(self.output / 'best_validation.json', result)
            print('Validation ' + json.dumps(result), flush=True)
        return time.monotonic() < self.deadline or self.best == -float('inf')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--steps', type=int)
    p.add_argument('--resume-from', type=Path, help='Completed run directory; --steps counts additional transitions')
    p.add_argument('--train-hours', type=float)
    p.add_argument('--single-process', action='store_true')
    p.add_argument('--stop-mode', choices=['land', 'all_objects'], default='land')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    source = args.resume_from.resolve() if args.resume_from else None
    if source:
        previous = json.loads((source / 'settings.json').read_text())
        if not (source / 'run_report.json').is_file() or not (source / 'last_model.zip').is_file():
            p.error('Final training checkpoint is not ready')
        if (previous['stop_mode'], previous['mode']) != (args.stop_mode, 'smoke' if args.smoke else 'paper_parameters'):
            p.error('Match the original stop mode and training mode')
    deadline = time.monotonic() + args.train_hours * 3600 if args.train_hours else float('inf')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env_config = yaml.safe_load((DATASET / f'configs/author_env_config_{args.stop_mode}.yaml').read_text())
    for name in (f'author_env_config_{args.stop_mode}.yaml', f'author_dqn_{args.stop_mode}.yaml'):
        shutil.copy2(DATASET / 'configs' / name, output / name)
    torch.set_num_threads(2)
    params = yaml.safe_load((DATASET / f'configs/author_dqn_{args.stop_mode}.yaml').read_text())['DroneGridEnv-v0']
    n = 1 if args.smoke else params['n_envs']
    factories = [partial(make_env, args.stop_mode, i, output) for i in range(n)]
    env = DummyVecEnv(factories) if n == 1 or args.single_process else SubprocVecEnv(factories, start_method='spawn')
    kwargs = dict(params['policy_kwargs'])
    kwargs['features_extractor_kwargs'] = {'verbose': False, **kwargs['features_extractor_kwargs']}
    settings = {k: params[k] for k in ['learning_rate', 'buffer_size', 'learning_starts', 'batch_size',
                 'gamma', 'tau', 'target_update_interval', 'train_freq', 'gradient_steps']}
    if args.smoke:
        settings.update(buffer_size=1024, learning_starts=32, batch_size=16, train_freq=4, gradient_steps=1)
    steps = args.steps or (512 if args.smoke else params['n_timesteps'])
    write_json(output / 'settings.json', {'mode': 'smoke' if args.smoke else 'paper_parameters',
        'stop_mode': args.stop_mode, 'steps': steps, 'n_envs': n, 'seed': 1234, 'device': args.device,
        'settings': settings, 'policy_kwargs': kwargs, 'train_hours': args.train_hours, 'single_process': args.single_process,
        'environment_config': env_config, 'grid_m': 10,
        'torch': torch.__version__, 'stable_baselines3': __import__('stable_baselines3').__version__})
    if source:
        model = CustomDQN.load(source / 'last_model.zip', env=env, device=args.device)
        replay = source / 'last_replay.pkl'
        if replay.is_file():
            model.load_replay_buffer(replay)
        else:
            model.learning_starts = model.num_timesteps + settings['learning_starts']
        for name in ('best_model.zip', 'best_validation.json'):
            if (source / name).is_file():
                shutil.copy2(source / name, output / name)
        write_json(output / 'resume.json', {'source': str(source), 'restored_steps': model.num_timesteps,
            'restored_updates': model._n_updates, 'replay_restored': replay.is_file(),
            'warmup_until': model.learning_starts})
    else:
        model = CustomDQN(LocalGlobalSoftmaxScalingPolicy, env, **settings,
        exploration_initial_eps=0., exploration_final_eps=0., exploration_fraction=1.,
        policy_kwargs=kwargs, seed=1234, device=args.device, verbose=0)
    before = [t.detach().cpu().clone() for t in model.q_net.parameters()]
    start = time.perf_counter()
    try:
        tracker = Tracking(output, args.stop_mode)
        if source:
            tracker.last_status = tracker.last_eval = tracker.last_save = model.num_timesteps
            if (output / 'best_validation.json').is_file():
                tracker.best = json.loads((output / 'best_validation.json').read_text())['mean_reward']
        tracker.deadline = deadline
        model.learn(total_timesteps=steps, reset_num_timesteps=source is None, callback=None if args.smoke else tracker)
        model.save(output / 'last_model')
        model.save_replay_buffer(output / 'last_replay.tmp')
        (output / 'last_replay.tmp').replace(output / 'last_replay.pkl')
        loss = float(model.logger.name_to_value.get('train/loss', float('nan')))
        result = {'status': 'training_complete', 'smoke': args.smoke, 'timesteps': model.num_timesteps,
            'gradient_updates': model._n_updates, 'loss': loss if np.isfinite(loss) else None,
            'parameters_changed': any(not torch.equal(a, b.detach().cpu()) for a, b in zip(before, model.q_net.parameters())),
            'q_network_parameters': sum(t.numel() for t in model.q_net.parameters()),
            'elapsed_seconds': time.perf_counter() - start}
        probe = CorridorEnv(split='validation', stop_mode=args.stop_mode)
        # Author CustomDQN.__init__ reads action_space even on SB3 load. Pass an
        # explicit environment, as the supplied package's loader also does.
        restored = CustomDQN.load(output / 'last_model', env=probe, device=args.device)
        obs, _ = probe.reset(seed=7)
        action, values, _ = restored.predict(obs, deterministic=True)
        result['reload_action'] = int(action)
        result['reload_q_shape'] = list(values.shape)
        probe.close()
        write_json(output / 'run_report.json', result)
        if args.smoke:
            assert result['parameters_changed'] and result['gradient_updates'] > 0 and np.isfinite(loss)
        else:
            # Only select using validation; untouched test data is used once at end.
            write_json(output / 'status.json', {**result, 'status': 'testing', 'test_episodes': 1000})
            selected = CustomDQN.load(output / 'best_model', env=probe, device=args.device)
            summary, records = evaluate(selected, 'test', args.stop_mode, deterministic=True)
            write_json(output / 'test_summary.json', summary)
            write_json(output / 'test_episodes.json', records)
            result['status'] = 'complete'
        write_json(output / 'status.json', result)
        print(json.dumps(result), flush=True)
    except BaseException:
        model.save(output / 'interrupted_model')
        write_json(output / 'status.json', {'status': 'failed', 'timesteps': model.num_timesteps,
                                          'error': traceback.format_exc()})
        raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
