"""Matched urban heuristic evaluation, with visible-only coverage and priors."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from adapter import UrbanSearchEnv,DATASET
from urban10m import geometry,load_split
from urban_planners import VisibleGreedy,VisibleRolling,VisibleRowPlanner,path_actions


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--count',type=int,default=1000)
    p.add_argument('--fast-coverage',action='store_true',help='Use verified incremental visibility union during evaluation')
    p.add_argument('--methods',nargs='+',choices=['row_coverage','coverage_greedy','prior_greedy','receding_horizon'],
                   default=['row_coverage','coverage_greedy','prior_greedy','receding_horizon'])
    args=p.parse_args()
    if not 1<=args.count<=len(load_split('test')['scenario_seed']):p.error('Invalid test count')
    args.output.mkdir(parents=True,exist_ok=False)
    maps=geometry();road=maps['road_fraction']>0;allowed=~maps['no_fly_mask'];visibility=maps['visibility_lookup']
    env=UrbanSearchEnv(split='test');plans={};results={}
    if args.fast_coverage:
        from fast_evaluation_env import enable_fast_coverage
        enable_fast_coverage(env)
    try:
        for method in args.methods:
            rows=[]
            for i in range(args.count):
                obs,info=env.reset(seed=1234+i,options={'scenario_index':i})
                pos=tuple(info['position_rc']);start=pos;planned=[];planner=None
                t=time.perf_counter()
                if method=='row_coverage':
                    if pos not in plans:
                        route=VisibleRowPlanner(allowed,road,visibility).plan(pos)
                        plans[pos]=path_actions(route['path_rc'])+[4]
                    planned=iter(plans[pos])
                else:
                    cls=VisibleRolling if method=='receding_horizon' else VisibleGreedy
                    kw={'coverage':True} if method=='coverage_greedy' else {}
                    planner=cls(road,allowed,env.world.prior_knowledge.copy(),visibility,**kw)
                    planner.observe(pos,obs['local_map'][0]>0)
                curve=[info['cwp']];actions=[];invalid=0
                while True:
                    action=next(planned) if planner is None else planner.act(pos,env.drone.battery_level,.1)
                    before=pos;obs,_,done,trunc,info=env.step(action);pos=tuple(info['position_rc'])
                    invalid+=int(action<4 and pos==before)
                    actions.append(action);curve.append(info['cwp'])
                    if planner is not None and pos!=before:planner.observe(pos,obs['local_map'][0]>0)
                    if done or trunc:break
                assert invalid==0 and len(actions)<=750
                path=env.drone.flight_path.array.astype(int)
                assert allowed[path[:,0],path[:,1]].all()
                assert np.all(np.abs(np.diff(path,axis=0)).sum(axis=1)==1)
                assert info['path_m']==10*(len(path)-1)
                assert np.all(np.diff(curve)>=-1e-12)
                curve+= [curve[-1]]*(751-len(curve))
                rows.append({'scenario_index':i,'scenario_seed':int(info['scenario_seed']),'start_rc':start,
                    'found_fraction':info['cwp'],'steps':len(actions),'path_m':info['path_m'],
                    'invalid_moves':invalid,'road_coverage':info['road_coverage'],'battery_exhausted':info['bat']<=0,
                    'curve':curve,'actions':actions,'path_rc':path.tolist(),'evaluation_seconds':time.perf_counter()-t})
                print(method,i+1,args.count,flush=True)
            results[method]=rows
            (args.output/(method+'_episodes.json')).write_text(json.dumps(rows))
        first=next(iter(results.values()))
        for rows in results.values():
            for a,b in zip(first,rows):
                assert (a['scenario_seed'],a['start_rc'],a['curve'][0])==(b['scenario_seed'],b['start_rc'],b['curve'][0])
        summary={k:{'episodes':len(v),**{'mean_'+m:float(np.mean([r[m] for r in v])) for m in
            ('found_fraction','steps','path_m','road_coverage','battery_exhausted')}} for k,v in results.items()}
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
        (args.output/'settings.json').write_text(json.dumps({'dataset':str(DATASET),'cell_m':10,'fov':5,
            'maximum_actions':750,'prior_updates':'visible cells only','path_and_pairing_audit_passed':True},indent=2))
    finally:env.close()


if __name__=='__main__':main()
