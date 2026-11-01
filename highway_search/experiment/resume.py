"""Recover author DQN weights and optimizer; record the replay discontinuity."""
from pathlib import Path
from functools import partial
import shutil
import time
import traceback
import torch
from run import CustomDQN, Tracking, SubprocVecEnv, make_env, write_json, evaluate
from adapter import ROOT, CorridorEnv

OLD = ROOT.parent / 'runs/paper_land_seed1234_20261030'
OUT = ROOT.parent / 'runs/paper_land_seed1234_resume001'


class RecoveryTracking(Tracking):
    def __init__(self, output, model):
        super().__init__(output, 'land')
        self.last_status = self.last_eval = self.last_save = model.num_timesteps
        self.last_recovery = model.num_timesteps
        self.slot = 0
        import json
        self.best = json.loads((output / 'best_validation.json').read_text())['mean_reward']

    def _on_step(self):
        result = super()._on_step()
        if self.num_timesteps - self.last_recovery >= 50000:
            slot = self.output / f'recovery_{self.slot}'
            self.model.save(str(slot))
            self.model.save_replay_buffer(str(slot) + '.pkl')
            write_json(self.output / 'recovery.json', {'model': str(slot) + '.zip',
                'replay': str(slot) + '.pkl', 'timesteps': self.num_timesteps,
                'gradient_updates': self.model._n_updates,
                'note': 'Model, optimizer and replay saved; environment episode/RNG states are not captured'})
            self.slot = 1 - self.slot
            self.last_recovery = self.num_timesteps
        return result


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    for name in ['settings.json', 'best_model.zip', 'best_validation.json']:
        shutil.copy2(OLD / name, OUT / name)
    env = SubprocVecEnv([partial(make_env, 'land', i, OUT) for i in range(12)], start_method='spawn')
    model = CustomDQN.load(OLD / 'checkpoint', env=env, device='cuda')
    start_steps = int(model.num_timesteps)
    # Prior checkpoint has no replay. Follow the paper's 50%-buffer warm-up again.
    model.learning_starts = start_steps + 25000
    write_json(OUT / 'resume.json', {'source': str(OLD / 'checkpoint.zip'),
        'restored_steps': start_steps, 'restored_updates': model._n_updates,
        'weights_and_optimizer_restored': True, 'replay_restored': False,
        'warmup_until': model.learning_starts, 'target_steps': 10000000,
        'exact_continuation': False})
    write_json(OUT / 'status.json', {'status': 'rebuilding_replay', 'timesteps': start_steps,
        'gradient_updates': model._n_updates, 'warmup_until': model.learning_starts})
    try:
        model.learn(total_timesteps=10000000 - start_steps, reset_num_timesteps=False,
                    callback=RecoveryTracking(OUT, model))
        model.save(OUT / 'last_model')
        model.save_replay_buffer(OUT / 'last_replay.pkl')
        probe = CorridorEnv(split='validation')
        best = CustomDQN.load(OUT / 'best_model', env=probe, device='cuda')
        summary, records = evaluate(best, 'test', 'land', deterministic=True)
        write_json(OUT / 'test_summary.json', summary)
        write_json(OUT / 'test_episodes.json', records)
        write_json(OUT / 'status.json', {'status': 'complete', 'timesteps': model.num_timesteps,
            'gradient_updates': model._n_updates})
    except BaseException:
        model.save(OUT / 'interrupted_model')
        model.save_replay_buffer(OUT / 'interrupted_replay.pkl')
        write_json(OUT / 'status.json', {'status': 'failed', 'timesteps': model.num_timesteps,
            'error': traceback.format_exc()})
        raise
    finally:
        env.close()


if __name__ == '__main__':
    main()
