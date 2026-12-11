"""Evaluate prior greedy against the completed, paired highway baselines."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
import time
import hashlib
import shutil
import numpy as np
from adapter import geometry,DATASET
from evaluation_env import EvaluationEnv
from prior_greedy import PriorGreedy
from compare_row_coverage import finish_record,summarize,audit
from run import write_json


def batch(indices,method='prior_greedy'):
    from heuristic_baselines import CoverageGreedy,RecedingHorizon
    cls={'prior_greedy':PriorGreedy,'coverage_greedy':CoverageGreedy,'receding_horizon':RecedingHorizon}[method]
    env=EvaluationEnv(split='test')
    _,road,allowed,_=geometry()
    rows=[]
    try:
        for i in indices:
            obs,info=env.reset(seed=1234+i,options={'scenario_index':i})
            # Explicit public interface: no true object map or evaluator metrics.
            planner=cls(road,allowed,env.world.prior_knowledge.copy())
            planner.observe(info['position_rc'],obs['local_map'][0]>0)
            curve=[info['cwp']];actions=[];invalid=0;seconds=0.
            while True:
                before=info['position_rc']
                t=time.perf_counter()
                action=planner.act(before,env.drone.battery_level,env.drone.config.battery_usage_flying)
                seconds+=time.perf_counter()-t
                obs,_,done,trunc,info=env.step(action)
                invalid+=int(action<4 and before==info['position_rc'])
                actions.append(action);curve.append(info['cwp'])
                if action<4 and before!=info['position_rc']:
                    planner.observe(info['position_rc'],obs['local_map'][0]>0)
                if done or trunc:break
            row=finish_record(env,i,len(actions),invalid,curve,actions)
            row.update(planning_seconds=seconds,replans=planner.plans)
            assert invalid==0
            rows.append(row)
    finally:env.close()
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=1000)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--method',choices=['prior_greedy','coverage_greedy','receding_horizon'],default='prior_greedy')
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    settings=json.loads((a.reference/'settings.json').read_text())
    assert settings['battery']=={'initial_battery_level':75,'battery_usage_flying':.1,'battery_usage_landing':.2}
    assert hashlib.sha256((DATASET/'configs/author_env_config_land.yaml').read_bytes()).hexdigest()==settings['env_config_sha256']
    settings.update(test_episodes=a.count,prior_greedy={'floor':.01,'miss_decay':.2,
        'score':'sum of residual prior weights within 5x5 endpoint FoV / (shortest path length + 1)',
        'replan':'on target arrival, observations updated along every path step',
        'stopping':'same environment exhaustion or no positive reachable gain; no return constraint',
        'calibration':'heuristic intensity weights; miss decay is not a calibrated Bayesian posterior',
        'selection':'parameters fixed before testing; no test tuning'})
    write_json(a.output/'settings.json',settings)
    settings['evaluated_method']=a.method
    settings['remaining_baselines']={'coverage_greedy':'new road coverage in endpoint 5x5 FoV / (shortest path +1); covered weights become zero; ignores prior and detections',
        'receding_horizon':{'horizon':20,'execute_steps':5,'candidate_bands':[5,20,'beyond20'],'candidates_per_band':8,
        'score':'sum of residual prior weight * (1 - 0.2 ** future_view_count), along each candidate path truncated to 20 actions',
        'search':'up to 24 deterministic shortest-path candidate prefixes, approximate horizon planner, not exhaustive optimal MPC',
        'parameters':'fixed before testing, same prior floor and miss decay as prior greedy'}}
    write_json(a.output/'settings.json',settings)
    started=time.perf_counter();rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(batch,range(i,min(i+20,a.count)),a.method) for i in range(0,a.count,20)]
        for f in as_completed(futures):
            rows.extend(f.result());print(f'{a.method} {len(rows)}/{a.count}',flush=True)
            write_json(a.output/'status.json',{'phase':a.method,'episodes':len(rows)})
    rows.sort(key=lambda r:r['scenario_index'])
    write_json(a.output/(a.method+'_episodes.json'),rows)
    methods={a.method:rows}
    references=[('row_coverage','row_episodes.json'),('dqn','dqn_episodes.json')]
    if a.method!='prior_greedy':references.append(('prior_greedy','prior_greedy_episodes.json'))
    for method,file in references:
        other=json.loads((a.reference/file).read_text())[:a.count]
        write_json(a.output/file,other);methods[method]=other
        write_json(a.output/f'audit_{method}.json',audit(rows,other))
    summary={k:summarize(v) for k,v in methods.items()}
    summary[a.method]['mean_planning_seconds']=float(np.mean([r['planning_seconds'] for r in rows]))
    write_json(a.output/'comparison_summary.json',summary)
    shutil.copy2(a.reference/'coverage_plans.json',a.output/'coverage_plans.json')
    write_json(a.output/'status.json',{'status':'complete','episodes':len(rows),'elapsed_seconds':time.perf_counter()-started})
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
