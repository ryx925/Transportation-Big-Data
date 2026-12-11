"""Export full three-method curves, paired effects and an offline report."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def main(out):
    summary=json.loads((out/'comparison_summary.json').read_text())
    methods={k:json.loads((out/f).read_text()) for k,f in (
        ('prior_greedy','prior_greedy_episodes.json'),('row_coverage','row_episodes.json'),('dqn','dqn_episodes.json'))}
    arrays={k:np.array([r['curve'] for r in v]) for k,v in methods.items()}
    with (out/'discovery_curves.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['action_step']+[k+s for k in methods for s in ('_mean','_sd')])
        for t in range(751):
            w.writerow([t]+[v for a in arrays.values() for v in (a[:,t].mean(),a[:,t].std(ddof=1))])
    n=len(methods['prior_greedy']);rng=np.random.default_rng(1234)
    indices=rng.integers(0,n,size=(5000,n))
    paired={}
    for other in ('row_coverage','dqn'):
        delta=arrays['prior_greedy'][:,-1]-arrays[other][:,-1]
        paired[other]={'mean_difference':float(delta.mean()),
            'bootstrap95':np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist(),
            'better':int((delta>1e-12).sum()),'same':int((abs(delta)<=1e-12).sum()),'worse':int((delta< -1e-12).sum())}
    for k,a in arrays.items():
        summary[k]['mean_discovery_over_budget']=float(np.trapezoid(a.mean(axis=0))/750)
    summary['paired_greedy_minus_baseline']=paired
    (out/'comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    labels={'prior_greedy':'先验引导贪心','row_coverage':'逐行覆盖','dqn':'DQN'}
    with (out/'episode_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=['scenario_index','scenario_seed','found_fraction','steps','path_m','invalid_moves','road_coverage','battery_exhausted']
        w=csv.DictWriter(f,fieldnames=['method']+keys);w.writeheader()
        for k,rows in methods.items():
            for r in rows:w.writerow({'method':k,**{key:r[key] for key in keys}})
    table=''.join(f"<tr><td>{labels[k]}</td><td>{s['mean_found_fraction']:.2%}</td><td>{s['mean_steps']:.2f}</td><td>{s['mean_path_m']:.1f}</td><td>{s['mean_road_coverage']:.2%}</td><td>{s['mean_discovery_over_budget']:.2%}</td></tr>" for k in methods for s in [summary[k]])
    pg=methods['prior_greedy']
    text=f'''<!doctype html><meta charset="utf-8"><title>高速路先验贪心对照</title>
<style>body{{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.8 "Microsoft YaHei",sans-serif;color:#20333d}}img{{width:100%}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:right;padding:10px;border-bottom:1px solid #ddd}}td:first-child,th:first-child{{text-align:left}}</style>
<h1>高速路10米栅格：先验引导贪心搜索</h1>
<p>1,000个相同场景和起点；5×5格视野；初始电量75、移动耗电0.1、降落耗电0.2；最多750动作，无返航约束。DQN和逐行覆盖复用已校验的逐步记录，先验贪心重新执行全部场景。</p>
<table><tr><th>方法</th><th>最终发现率</th><th>平均动作步数</th><th>平均路程/米</th><th>道路覆盖率</th><th>归一化曲线面积</th></tr>{table}</table>
<img src="discovery_comparison.png" alt="动作步数与病害发现率">
<p>浅色带为1,000个场景均值的逐点近似95%置信区间，不含训练种子不确定性；曲线未平滑。第0步包含起点探测；提前结束后保持终点发现率。曲线面积为0～750步积分除以750。</p>
<h2>搜索规则</h2><p>道路格初始权重为0.01+公开粗先验/255。候选目标评分为5×5视野内剩余权重之和除以最短可行路径步数加1；选择最高分目标，沿四邻域最短路径飞行，到达目标后重规划。每个有效移动都会更新观测：视野内权重乘0.2，已检测坐标清零。无可达正收益目标时降落，否则由环境电量终止。</p>
<p>权重和衰减是预先固定的启发式，不是校准概率。决策器只接收公开道路掩码、可飞掩码、初始先验、位置、电量和局部检测；真实病害图与发现率只供环境评估。DQN使用其训练的观测编码，贪心使用绝对坐标地图，规划表示并不相同。</p>
<h2>行为与耗时</h2><p>先验贪心有{sum(r['invalid_moves']>0 for r in pg)}个无效移动场景，{sum(r['battery_exhausted'] for r in pg)}个场景耗尽电量，{sum(r['found_fraction']==1 for r in pg)}个场景发现全部病害。每场景目标选择及最短路计算平均{summary['prior_greedy']['mean_planning_seconds']:.3f}秒（4进程并行运行时测量，不含环境、初始化和观测更新）。</p>
<p>固定模型与场景下，先验贪心相比逐行覆盖的平均发现率差为{paired['row_coverage']['mean_difference']*100:.2f}个百分点，相比DQN为{paired['dqn']['mean_difference']*100:.2f}个百分点。配对Bootstrap区间见comparison_summary.json，重采样5,000次。</p>
<p>配对场景、起点、初始发现、路径合法性、动作与距离计数、道路覆盖率均已校验。原始逐步记录、CSV、PNG/PDF/SVG和源脚本一并保留。</p>'''
    (out/'结果说明.html').write_text(text,encoding='utf-8')
    print(json.dumps({k:{m:v for m,v in summary[k].items() if m.startswith(('mean_','found_at_'))} for k in methods},indent=2))


if __name__=='__main__':main(Path(sys.argv[1]))
