"""Check Windows spawn-based vector environments without launching long training."""
from pathlib import Path
from functools import partial
import json
import numpy as np
import bootstrap
from stable_baselines3.common.vec_env import SubprocVecEnv
from train import make_env

def main():
    env=SubprocVecEnv([partial(make_env,'land',i) for i in range(2)],start_method='spawn')
    obs=env.reset()
    next_obs,rewards,dones,info=env.step(np.array([0,1]))
    result={'processes':2,'reset_shapes':{k:list(v.shape) for k,v in obs.items()},
        'step_shapes':{k:list(v.shape) for k,v in next_obs.items()},
        'finite_rewards':bool(np.isfinite(rewards).all()),'status':'passed'}
    assert obs['global_map'].shape==(2,3,32,32) and obs['local_map'].shape==(2,3,11,11)
    env.close()
    p=Path(__file__).resolve().parent/'reports/parallel_environment_check.json'
    p.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__': main()
