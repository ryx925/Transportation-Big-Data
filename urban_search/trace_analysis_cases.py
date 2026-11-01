"""Reproduce preselected cases with the frozen model and original batch order."""
from pathlib import Path
import hashlib
import json
import random
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiment'))
from adapter import UrbanSearchEnv
from run import CustomDQN

RUN=ROOT/'runs/urban_land_density10_20_seed1234_20261101'
OUT=ROOT/'results/analysis_20261101'


def main():
    torch.set_num_threads(2)
    random.seed(1234);np.random.seed(1234);torch.manual_seed(1234)
    selected=json.loads((OUT/'case_selection.json').read_text())
    expected=json.loads((RUN/'test_episodes.json').read_text())
    wanted={r['scenario_index']:r['role'] for r in selected}
    digest=hashlib.sha256((RUN/'best_model.zip').read_bytes()).hexdigest()
    assert digest==json.loads((OUT/'analysis_summary.json').read_text())['selected_model_sha256']
    probe=UrbanSearchEnv(split='validation')
    model=CustomDQN.load(RUN/'best_model.zip',env=probe,device='cuda')
    envs=[UrbanSearchEnv(split='test') for _ in range(12)]
    cases=[]
    try:
        for offset in sorted({i//12*12 for i in wanted}):
            active=[];traces={}
            for j,i in enumerate(range(offset,min(offset+12,1000))):
                obs,info=envs[j].reset(seed=1234+i,options={'scenario_index':i})
                active.append([j,i,obs])
                if i in wanted:traces[i]=[]
            while active:
                batch={k:np.stack([row[2][k] for row in active]) for k in active[0][2]}
                actions,q,_=model.predict(batch,deterministic=True)
                remaining=[]
                for row,action,values in zip(active,actions,q):
                    j,i,_=row;env=envs[j];old=env.drone.position.copy()
                    obs,reward,done,trunc,info=env.step(int(action))
                    if i in wanted:
                        traces[i].append({'step':len(traces[i])+1,'action':int(action),
                            'invalid':bool(action<4 and np.array_equal(old,env.drone.position)),
                            'position_rc':env.drone.position.tolist(),'found':int(info['cw']),
                            'reward':float(reward),'battery':float(info['bat']),
                            'q_values':np.asarray(values).tolist()})
                    if done or trunc:
                        if i in wanted:
                            ref=expected[i]
                            assert env.drone.flight_path.array.tolist()==ref['path_rc']
                            assert len(traces[i])==ref['steps'] and int(info['cw'])==ref['found']
                            assert np.isclose(info['rew'],ref['reward'])
                            found=np.zeros((48,48),bool)
                            pos=env.drone.found_object_positions.astype(int)
                            if len(pos):found[pos[:,0],pos[:,1]]=True
                            actual=found&env.world.object_map
                            assert int(actual.sum())==ref['found']
                            np.savez_compressed(OUT/f'case_{i}.npz',
                                object_map=env.world.object_map,found_map=actual,
                                coverage_map=env.drone.coverage_map>0,prior_map=env.world.prior_knowledge)
                            (OUT/f'case_{i}_actions.json').write_text(json.dumps(traces[i],indent=2))
                            streak=max_streak=0
                            for step in traces[i]:
                                streak=streak+1 if step['invalid'] else 0
                                max_streak=max(max_streak,streak)
                            cases.append({'role':wanted[i],'scenario_index':i,'found':ref['found'],
                                'n_objects':ref['n_objects'],'path_m':ref['path_m'],
                                'steps':ref['steps'],'invalid_moves':ref['invalid_moves'],
                                'max_consecutive_invalid_actions':max_streak,
                                'last_action':traces[i][-1]['action'],'matches_original_test':True})
                    else:remaining.append([j,i,obs])
                active=remaining
    finally:
        probe.close()
        for env in envs:env.close()
    assert len(cases)==len(wanted)
    cases.sort(key=lambda r:next(j for j,c in enumerate(selected) if c['scenario_index']==r['scenario_index']))
    (OUT/'case_traces_summary.json').write_text(json.dumps(cases,indent=2))
    print(json.dumps(cases,indent=2))


if __name__=='__main__':main()
