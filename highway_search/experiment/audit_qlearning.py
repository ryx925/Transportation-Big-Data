"""Recompute a completed Q-learning run and align it with the frozen DQN test."""
from pathlib import Path
import argparse
import json
import numpy as np

from adapter import ROOT, geometry, load_split
from qlearning import QLearningAgent
from run import write_json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    args=p.parse_args()
    out=args.output.resolve()
    status=json.loads((out/'status.json').read_text())
    settings=json.loads((out/'settings.json').read_text())
    assert status['status']=='complete'
    summary=json.loads((out/'test_summary.json').read_text())
    rows=json.loads((out/'test_episodes.json').read_text())
    assert len(rows)==settings['test_episodes']==summary['episodes']
    assert [r['scenario_index'] for r in rows]==list(range(len(rows)))
    for metric in ('found_fraction','reward','path_m','steps','road_coverage','invalid_moves','battery_exhausted'):
        a=np.array([r[metric] for r in rows],dtype=float)
        assert np.isclose(a.mean(),summary['mean_'+metric])
        assert np.isclose(a.std(ddof=1),summary['std_'+metric])
    _,road,allowed,_=geometry()
    seeds=load_split('test')['scenario_seed']
    for r in rows:
        assert r['scenario_seed']==int(seeds[r['scenario_index']])
        path=np.array(r['path_rc'],dtype=int)
        assert allowed[path[:,0],path[:,1]].all()
        assert (np.abs(np.diff(path,axis=0)).sum(axis=1)==1).all()
        assert np.isclose(r['path_m'],20*(len(path)-1))
        land_count=r['steps']-(len(path)-1)-r['invalid_moves']
        assert land_count in (0,1)
        if not r['battery_exhausted']:
            assert land_count==1
        coverage=np.zeros((48,48),bool)
        for rr,cc in path:
            coverage[max(0,rr-5):min(48,rr+6),max(0,cc-5):min(48,cc+6)]=True
        assert np.isclose(np.count_nonzero(coverage&road)/road.sum(),r['road_coverage'])
    last=QLearningAgent.load(out/'last_qtable.npz')
    selected=QLearningAgent.load(out/'best_qtable.npz')
    assert int(last.visits.sum())==last.timesteps==settings['steps']==status['timesteps']
    assert int(selected.visits.sum())==selected.timesteps==status['selected_training_step']
    val=[json.loads(line) for line in (out/'validation.jsonl').read_text().splitlines() if line.strip()]
    best=json.loads((out/'best_validation.json').read_text())
    assert max(v['mean_reward'] for v in val)==best['mean_reward']
    assert selected.timesteps==best['timesteps']
    dqn_dir=ROOT.parent/'results/final_20261031'
    dqn=json.loads((dqn_dir/'test_summary.json').read_text())
    dqn_rows=json.loads((dqn_dir/'test_episodes.json').read_text())[:len(rows)]
    assert [r['scenario_seed'] for r in rows]==[r['scenario_seed'] for r in dqn_rows]
    qa={'test_episodes_checked':len(rows),'metric_means_and_sample_sd_match':True,
        'all_routes_within_original_corridor':True,'all_moves_cardinal':True,
        'road_coverage_recomputed_from_fov':True,'same_test_indices_and_seeds_as_dqn':True,
        'q_updates_match_environment_steps':True,'best_selected_only_by_validation_reward':True,
        'selected_training_step':selected.timesteps,'actual_training_steps':last.timesteps,
        'visited_states':int(last.visits.any(axis=1).sum()),'state_space_size':selected.encoder.n_states,
        'test_unseen_state_action_fraction':summary['unseen_state_action_fraction']}
    write_json(out/'audit.json',qa)
    text=f'''# 高速场景Q-learning初步实验结果

采用原高速走廊，无新增城市障碍或禁飞区。奖励、病害生成、先验、检测与停止规则直接复用。

训练{last.timesteps:,}条transition，seed={settings['seed']}，每条transition一次查表更新；alpha={settings['alpha']}、gamma={settings['gamma']}。使用69,120种有损离散状态、5动作，epsilon从1降至0.05。按固定验证集平均奖励选择{selected.timesteps:,}步Q表，再冻结评估。

| 指标 | Q-learning | 历史DQN |
|---|---:|---:|
| 固定测试场景 | {len(rows)} | {dqn['episodes']} |
| 平均病害格发现率 | {summary['mean_found_fraction']:.2%} | {dqn['mean_found_fraction']:.2%} |
| 发现率场景间SD（百分点） | {100*summary['std_found_fraction']:.2f} | {100*dqn['std_found_fraction']:.2f} |
| 平均有效飞行路径（米） | {summary['mean_path_m']:.2f} | {dqn['mean_path_m']:.2f} |
| 平均动作数 | {summary['mean_steps']:.2f} | {dqn['mean_steps']:.2f} |
| 平均无效移动 | {summary['mean_invalid_moves']:.2f} | {dqn['mean_invalid_moves']:.2f} |
| 电量耗尽 | {summary['mean_battery_exhausted']:.2%} | {dqn['mean_battery_exhausted']:.2%} |
| 平均道路视野覆盖 | {summary['mean_road_coverage']:.2%} | {dqn['mean_road_coverage']:.2%} |
| 平均奖励 | {summary['mean_reward']:.2f} | {dqn['mean_reward']:.2f} |

Q-learning训练中实际访问{qa['visited_states']:,}个离散状态；测试动作中{summary['unseen_state_action_fraction']:.2%}落在训练未访问状态。贪心并列时按动作编码取首个，因此未访问状态可能导致重复无效动作；这些回合均保留在汇总内。

该实验与DQN共用测试布局、索引和重置种子，但Q-learning训练预算为{last.timesteps:,}步、历史DQN为4,362,984步；状态表示与探索方式也不同，不能据此得出同预算下单一算法因素的优劣。Q-learning验证是贪心策略，DQN历史验证为随机Softmax，均按验证平均奖励选模。

所有测试指标已由逐回合数据重算；路线合法性、道路视野覆盖与动作计数已核验。数据位于test_metrics.csv与test_episodes.json，检查结果位于audit.json。
'''
    sparse=out/'sparse10_summary.json'
    if sparse.exists():
        sp=json.loads(sparse.read_text())
        text+=f'''\n附加同种子稀疏场景17179873140（10个病害格）：Q-learning发现{sp['found']}/10、路径{sp['path_m']:.0f}米、{sp['steps']}次动作；已有DQN为10/10、1,100米、56次动作。该场景只在验证选模完成后用于诊断。\n'''
    (out/'RESULTS.md').write_text(text,encoding='utf-8')
    print(json.dumps(qa,indent=2))


if __name__=='__main__':
    main()
