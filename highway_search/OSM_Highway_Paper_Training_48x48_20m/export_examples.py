"""Export real environment-produced transitions as a small inspectable example."""
from pathlib import Path
import numpy as np
from highway_env import HighwaySearchEnv

ROOT=Path(__file__).resolve().parent

def main():
    env=HighwaySearchEnv(split='train',online=False)
    rng=np.random.default_rng(123)
    obs,_=env.reset(seed=1,options={'scenario_index':0})
    records={prefix+key:[] for prefix in ['obs_','next_'] for key in obs}
    records.update(action=[],reward=[],terminated=[],truncated=[],scenario_seed=[])
    for _ in range(256):
        action=int(rng.integers(0,5))
        nxt,reward,terminated,truncated,info=env.step(action)
        for name in obs:
            records['obs_'+name].append(obs[name])
            records['next_'+name].append(nxt[name])
        for name,val in [('action',action),('reward',reward),('terminated',terminated),
                         ('truncated',truncated),('scenario_seed',info['scenario_seed'])]:
            records[name].append(val)
        obs=nxt
        if terminated or truncated: obs,_=env.reset()
    arrays={key:np.asarray(value) for key,value in records.items()}
    arrays['action']=arrays['action'].astype(np.int64)
    arrays['reward']=arrays['reward'].astype(np.float32)
    arrays['scenario_seed']=arrays['scenario_seed'].astype(np.uint64)
    np.savez_compressed(ROOT/'data/example_transitions_256.npz',**arrays)
    env.close()
    print('Exported 256 online-environment transitions; these are examples, not an offline training corpus.')

if __name__=='__main__': main()
