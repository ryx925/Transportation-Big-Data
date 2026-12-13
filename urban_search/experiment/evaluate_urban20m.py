"""Frozen 20m urban DQN replay and geometry-only row coverage, no training."""
import argparse, json, time, sys, hashlib, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'urban_search/datasets/urban_density10_20_20261101'
sys.path.insert(0,str(DATA))
from highway_env import HighwaySearchEnv, UrbanDrone
from urban_planners import VisibleRowPlanner, path_actions

class CachedDrone(UrbanDrone):
    def reset(self,rng=None):
        self.union=None;self.count=0
        return super().reset(rng)
    @property
    def coverage_map(self):
        if getattr(self,'union',None) is None:self.union=np.zeros((58,58),np.uint8);self.count=0
        path=self.flight_path.array
        for r,c in path[self.count:]:
            r,c=int(r),int(c)
            self.union[r:r+11,c:c+11]|=self._world.visibility[r,c].astype(np.uint8)*255
        self.count=len(path)
        return self.union[5:53,5:53]

def env(fast=True):
    e=HighwaySearchEnv(split='test')
    if fast:e.drone.__class__=CachedDrone;e.drone.union=None;e.drone.count=0
    return e

PLANS={}
def episode(e,i,actions=None,model=None):
    obs,info=e.reset(seed=1234+i,options={'scenario_index':i})
    start=e.drone.position.tolist();curve=[float(info['cwp'])];used=[];invalid=0
    if actions is None and model is None:actions=PLANS[tuple(start)]
    for j in range(375):
        action=int(model.predict(obs,deterministic=True)[0]) if model is not None else actions[j]
        before=e.drone.position.copy();obs,reward,done,trunc,info=e.step(action)
        invalid+=int(action<4 and np.array_equal(before,e.drone.position))
        used.append(action);curve.append(float(info['cwp']))
        if done or trunc:break
    assert done or trunc
    path=e.drone.flight_path.array.astype(int)
    if model is None:
        assert invalid==0 and (~e.world.no_fly_zone_map)[path[:,0],path[:,1]].all()
        assert np.all(np.abs(np.diff(path,axis=0)).sum(axis=1)==1)
    assert np.all(np.diff(curve)>=-1e-12)
    record={'scenario_index':i,'scenario_seed':int(info['scenario_seed']),'start_rc':start,
      'found_fraction':info['cwp'],'found':int(info['cw']),'reward':info['rew'],
      'steps':len(used),'path_m':info['path_m'],'invalid_moves':invalid,
      'road_coverage':float(np.count_nonzero(e.drone.coverage_map & (e.world.fraction>0))/683),
      'battery_exhausted':info['bat']<=0,'actions':used,'path_rc':path.tolist(),
      'curve':curve+[curve[-1]]*(376-len(curve))}
    return record

def batch(indices):
    e=env()
    try:return [episode(e,i) for i in indices]
    finally:e.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);beg=time.time()
    e=env();cfg=e.drone.config
    assert tuple(e.drone.fov)==(11,11) and cfg.initial_battery_level==75 and cfg.battery_usage_flying==.2
    allowed=~e.world.no_fly_zone_map;road=e.world.fraction>0;visibility=e.world.visibility
    starts=json.loads((DATA/'geography/metadata.json').read_text())['starts_rc']
    for start in starts:
        plan=VisibleRowPlanner(allowed,road,visibility).plan(tuple(start))
        PLANS[tuple(start)]=path_actions(plan['path_rc'])+[4]
        print('Plan',start,len(PLANS[tuple(start)]),flush=True)
    e.close()
    # Parity against the untouched historical environment, including reset/revisits.
    fast=env();original=env(False);checked=0
    for i in (0,1,17):
        x,ix=fast.reset(seed=1234+i,options={'scenario_index':i});y,iy=original.reset(seed=1234+i,options={'scenario_index':i})
        actions=PLANS[tuple(fast.drone.position)]
        for action in actions[:375]:
            for k in x:np.testing.assert_array_equal(x[k],y[k])
            assert ix==iy
            x,rx,dx,tx,ix=fast.step(action);y,ry,dy,ty,iy=original.step(action)
            assert (rx,dx,tx)==(ry,dy,ty) and ix==iy
            for k in x:np.testing.assert_array_equal(x[k],y[k])
            checked+=1
            if dx:break
    fast.close();original.close();print('Parity',checked,flush=True)
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('fork')) as pool:
        for f in as_completed([pool.submit(batch,list(range(i,min(i+20,1000)))) for i in range(0,1000,20)]):
            rows.extend(f.result());(a.output/'status.json').write_text(json.dumps({'status':'row_evaluating','done':len(rows),'total':1000}))
            print('Row',len(rows),1000,flush=True)
    rows.sort(key=lambda r:r['scenario_index'])
    (a.output/'row_coverage_episodes.json').write_text(json.dumps(rows))
    # Reuse saved model, preserving its original architecture and CUDA inference.
    import run, torch
    torch.set_num_threads(2)
    modelpath=ROOT/'urban_search/runs/urban_land_density10_20_seed1234_20261101/best_model.zip'
    referencepath=modelpath.parent/'test_episodes.json'
    reference=json.loads(referencepath.read_text())
    e=env();model=run.CustomDQN.load(modelpath,env=e,device='cuda');before=(model.num_timesteps,model._n_updates)
    dq=[]
    for i in range(1000):
        rec=episode(e,i,model=model);ref=reference[i]
        for k in ('scenario_index','scenario_seed','found','steps','invalid_moves'):assert rec[k]==ref[k],(i,k,rec[k],ref[k])
        for k in ('found_fraction','reward','path_m','road_coverage'):assert np.isclose(rec[k],ref[k],atol=1e-10),(i,k)
        assert rec['start_rc']==ref['path_rc'][0]
        assert rec['scenario_seed']==rows[i]['scenario_seed'] and rec['start_rc']==rows[i]['start_rc'] and rec['curve'][0]==rows[i]['curve'][0]
        dq.append(rec)
        if (i+1)%100==0:print('DQN',i+1,1000,flush=True)
    e.close();assert before==(model.num_timesteps,model._n_updates)
    (a.output/'dqn_episodes.json').write_text(json.dumps(dq))
    summary={}
    for name,records in [('row_coverage',rows),('dqn',dq)]:
        summary[name]={'episodes':len(records),**{'mean_'+k:float(np.mean([r[k] for r in records])) for k in ('found_fraction','steps','path_m','road_coverage','battery_exhausted')}}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
    (a.output/'settings.json').write_text(json.dumps({'cell_m':20,'grid':[48,48],'fov':11,'battery':75,'flying_cost':.2,'landing_cost':.2,'cap':375,'seed':1234,'cache_parity_actions':checked,'paired_layouts':1000,'dqn_reference_all_matched':True,'training_unchanged':True,'selected_model_step':before[0],'model_sha256':hashlib.sha256(modelpath.read_bytes()).hexdigest(),'planner_uses_truth_or_prior':False,'dataset':str(DATA)},indent=2))
    (a.output/'status.json').write_text(json.dumps({'status':'complete','episodes':1000,'elapsed_seconds':time.time()-beg}))
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
