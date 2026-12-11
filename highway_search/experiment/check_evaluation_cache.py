"""Check cached coverage against full recomputation along real sweep routes."""
import json
import numpy as np
from adapter import CorridorEnv
from evaluation_env import EvaluationEnv
from row_coverage import path_actions

if __name__ == '__main__':
    from pathlib import Path
    plans=json.loads((Path(__file__).resolve().parents[1]/'results/highway10m_row_dqn_20261210/coverage_plans.json').read_text())
    a,b=CorridorEnv(split='test'),EvaluationEnv(split='test')
    for i in (0,1):
        x,xi=a.reset(seed=1234+i,options={'scenario_index':i})
        y,yi=b.reset(seed=1234+i,options={'scenario_index':i})
        key=','.join(map(str,a.drone.position))
        actions=path_actions(plans[key]['path_rc'])[:750]
        for step,action in enumerate(actions):
            x,rx,dx,tx,xi=a.step(action)
            y,ry,dy,ty,yi=b.step(action)
            assert (rx,dx,tx)==(ry,dy,ty),(i,step)
            assert xi==yi,(i,step)
            for k in x:np.testing.assert_array_equal(x[k],y[k])
        assert dx and dy
    a.close();b.close()
    print('PASS: 1,500 actions; observations, rewards, terminal flags and all metrics identical')
