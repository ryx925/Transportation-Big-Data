"""Full paired row-coverage evaluation; identical dynamics, independent layouts in workers."""
import argparse,json,time,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
from adapter import UrbanSearchEnv,DATASET
from urban10m import geometry,load_split
from urban_planners import VisibleRowPlanner,path_actions
from fast_evaluation_env import enable_fast_coverage

PLANS={}
def batch(indices):
    env=enable_fast_coverage(UrbanSearchEnv(split='test'));maps=geometry();allowed=~maps['no_fly_mask'];rows=[]
    try:
        for i in indices:
            obs,info=env.reset(seed=1234+i,options={'scenario_index':i});start=tuple(info['position_rc'])
            curve=[float(info['cwp'])];actions=[];invalid=0;t=time.perf_counter()
            for action in PLANS[start]:
                before=env.drone.position.copy();obs,_,done,trunc,info=env.step(action)
                invalid+=int(action<4 and np.array_equal(before,env.drone.position))
                actions.append(action);curve.append(float(info['cwp']))
                if done or trunc:break
            assert done or trunc
            path=env.drone.flight_path.array.astype(int)
            assert invalid==0 and len(actions)<=750 and allowed[path[:,0],path[:,1]].all()
            assert np.all(np.abs(np.diff(path,axis=0)).sum(axis=1)==1)
            assert info['path_m']==10*(len(path)-1) and np.all(np.diff(curve)>=-1e-12)
            curve += [curve[-1]]*(751-len(curve))
            rows.append({'scenario_index':i,'scenario_seed':int(info['scenario_seed']),'start_rc':start,
              'found_fraction':info['cwp'],'steps':len(actions),'path_m':info['path_m'],'invalid_moves':invalid,
              'road_coverage':info['road_coverage'],'battery_exhausted':info['bat']<=0,'curve':curve,
              'actions':actions,'path_rc':path.tolist(),'evaluation_seconds':time.perf_counter()-t})
        return rows
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True);assert not (a.output/'row_coverage_episodes.json').exists()
    started=time.time();maps=geometry();metadata=json.loads((DATASET/'geography/metadata.json').read_text())
    for start in metadata['starts_rc']:
        start=tuple(start);route=VisibleRowPlanner(~maps['no_fly_mask'],maps['road_fraction']>0,maps['visibility_lookup']).plan(start)
        PLANS[start]=path_actions(route['path_rc'])+[4]
        print('planned start',start,'actions',len(PLANS[start]),flush=True)
    (a.output/'routes.json').write_text(json.dumps({str(k):v for k,v in PLANS.items()}))
    records=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('fork')) as pool:
        futures=[pool.submit(batch,list(range(i,min(1000,i+20)))) for i in range(0,1000,20)]
        for future in as_completed(futures):
            records.extend(future.result())
            (a.output/'status.json').write_text(json.dumps({'status':'evaluating','episodes':len(records),'total':1000,'elapsed_seconds':time.time()-started}))
            print('row coverage',len(records),1000,flush=True)
    records.sort(key=lambda r:r['scenario_index']);assert len(records)==1000
    (a.output/'row_coverage_episodes.json').write_text(json.dumps(records))
    summary={'row_coverage':{'episodes':1000,**{'mean_'+k:float(np.mean([r[k] for r in records])) for k in ('found_fraction','steps','path_m','road_coverage','battery_exhausted')}}}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    (a.output/'settings.json').write_text(json.dumps({'dataset':str(DATASET),'cell_m':10,'fov':5,'maximum_actions':750,
      'planner':'geometry-only boustrophedon with shortest-path connections and visible-only geometric completion',
      'uses_disease_truth_or_prior':False,'coverage_cache_parity_actions':2250,'workers':a.workers,
      'seeding':'reset(seed=1234+scenario_index)','path_audit_passed':True},indent=2))
    (a.output/'status.json').write_text(json.dumps({'status':'complete','episodes':1000,'elapsed_seconds':time.time()-started}))
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
