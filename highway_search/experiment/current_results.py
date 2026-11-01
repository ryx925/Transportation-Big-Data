"""Read-only interim analysis on validation data; keep test split untouched."""
from pathlib import Path
import json
import shutil
import zipfile
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from adapter import ROOT, geometry, CorridorEnv
from run import evaluate, write_json, CustomDQN


def main():
    torch.set_num_threads(2)
    run = ROOT.parent / 'runs/paper_land_seed1234_resume001'
    out = ROOT.parent / 'results/interim_20261031'
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / 'best_model_snapshot.zip'
    shutil.copy2(run / 'best_model.zip', snapshot)
    with zipfile.ZipFile(snapshot) as archive:
        assert archive.testzip() is None
    best = json.loads((run / 'best_validation.json').read_text())
    progress = json.loads((run / 'status.json').read_text())
    env = CorridorEnv(split='validation')
    model = CustomDQN.load(snapshot, env=env, device='cpu')
    summary, records = evaluate(model, 'validation', 'land', deterministic=False)
    write_json(out / 'validation_summary.json', summary)
    write_json(out / 'validation_episodes.json', records)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    val = []
    for folder in ['paper_land_seed1234_20261030', 'paper_land_seed1234_resume001']:
        f = ROOT.parent / 'runs' / folder / 'validation.jsonl'
        val.extend(json.loads(s) for s in f.read_text().splitlines() if s.strip())
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    x = np.array([v['timesteps'] for v in val]) / 1e6
    axes[0].plot(x, [v['mean_found_fraction'] * 100 for v in val], color='#247e9d', lw=1.2)
    axes[0].set(ylabel='Mean targets found (%)', ylim=(0, 100), title='Highway search: interim validation results (120 fixed scenarios)')
    axes[1].plot(x, [v['mean_reward'] for v in val], color='#247e9d', lw=1.2)
    axes[1].scatter(best['timesteps']/1e6, best['mean_reward'], color='#c67827', zorder=3, label='Selected best model')
    axes[1].set(ylabel='Mean episode reward', xlabel='Cumulative training transitions (millions)')
    axes[1].legend(frameon=False, loc='lower right')
    for ax in axes:
        ax.axvline(.700056, ls='--', lw=.8, color='#8a9096')
        ax.grid(alpha=.15)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out / 'training_curves.png', dpi=180)
    plt.close(fig)
    # Rank-only illustrative selection; all 120 episode results are also saved.
    ranked = sorted(records, key=lambda r:r['found_fraction'])
    chosen = [ranked[0], ranked[len(ranked)//2], ranked[-1]]
    _, road, allowed, portals = geometry()
    base = np.zeros((48,48), int); base[allowed] = 1; base[road] = 2
    with np.load(ROOT.parent/'OSM_Highway_Paper_Training_48x48_20m/data/validation.npz') as z:
        objects = z['object_maps']
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), constrained_layout=True)
        for ax, record, label in zip(axes, chosen, ['Lowest recall', 'Median recall', 'Highest recall']):
            ax.imshow(base, origin='upper', cmap=ListedColormap(['#ffffff','#e3edf1','#8fb9c8']), vmin=0, vmax=2, interpolation='nearest')
            points = np.argwhere(objects[record['scenario_index']])
            path = np.array(record['path_rc'])
            ax.scatter(points[:,1], points[:,0], s=9, color='#cc792f', label='Simulated target cells')
            ax.plot(path[:,1],path[:,0],color='#273c57',lw=1.2,label='Flight path')
            ax.scatter(path[0,1],path[0,0],s=45,marker='^',color='#37805a',zorder=5,label='Start')
            ax.scatter(path[-1,1],path[-1,0],s=35,marker='x',color='#b34145',zorder=6,label='End')
            ax.set_title(f"{label} | scenario {record['scenario_index']}\nFound {record['found_fraction']:.1%} | path {record['path_m']:.0f} m")
            ax.set(xlabel='Column (20 m/cell)',ylabel='Row (north at top)')
        axes[0].legend(fontsize=8, loc='lower right', framealpha=.85)
        fig.savefig(out / 'example_paths.png', dpi=160)
        plt.close(fig)
    write_json(out / 'snapshot.json', {'training': progress, 'saved_best_validation': best,
        'recheck_validation': summary, 'route_selection': 'lowest, median and highest found fraction among all 120 validation episodes',
        'claims': 'Interim synthetic validation only; no baseline comparison, no untouched test evaluation'})
    print(json.dumps(summary), flush=True)
    env.close()


if __name__ == '__main__':
    main()
