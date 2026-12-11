"""Replay new baseline records in the original uncached environment."""
from pathlib import Path
import json
from adapter import CorridorEnv


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'results'
    env=CorridorEnv(split='test')
    try:
        for method in ['coverage_greedy','receding_horizon']:
            out=root/('highway10m_energy01_'+method)
            rows=json.loads((out/(method+'_episodes.json')).read_text())
            actions=0
            for i in [0,423,999]:
                record=rows[i]
                _,info=env.reset(seed=1234+i,options={'scenario_index':i})
                assert abs(info['cwp']-record['curve'][0])<1e-12
                for t,action in enumerate(record['actions'],1):
                    _,_,done,_,info=env.step(action)
                    assert abs(info['cwp']-record['curve'][t])<1e-12
                    assert done==(t==record['steps'])
                    actions+=1
                assert env.drone.flight_path.array.tolist()==record['path_rc']
                assert abs(info['rew']-record['reward'])<1e-9
                assert abs(info['road_coverage']-record['road_coverage'])<1e-12
                print(method,'original environment replay PASS',i,flush=True)
            (out/'original_env_replay.json').write_text(json.dumps({'scenarios':[0,423,999],
                'actions':actions,'all_step_discoveries_paths_rewards_and_coverage_match':True},indent=2))
    finally:env.close()
