"""Original urban building/visibility environment with density-controlled resets."""
from pathlib import Path
import math
import sys

import numpy as np
import gymnasium as gym

ROOT=Path(__file__).resolve().parent
DATASET=ROOT.parent/'datasets/urban_density10_20_20261101'
sys.path.insert(0,str(DATASET))
import bootstrap
from highway_env import DatasetWorld,HighwaySearchEnv,UrbanDrone,load_split
from drone_grid_env.envs.state import StateSpace
from drone_grid_env.envs.reward import RewardSpace
from drone_grid_env.envs.stopping_criteria import StoppingCriteria
from drone_grid_env.envs.action import ActionSpace


class DensityWorld(DatasetWorld):
    def reset(self,rng=None,scenario_index=None):
        eligible=int(np.count_nonzero(self.fraction))
        low,high=math.ceil(.10*eligible),math.floor(.20*eligible)
        # DatasetWorld preserves the original scene RNG, noise and held-out
        # exclusion. Rejection selects seeds without modifying accepted scenes.
        for _ in range(100):
            super().reset(rng=rng,scenario_index=scenario_index)
            n=int(np.count_nonzero(self._object_map))
            if low<=n<=high:
                return
            if not self.online:
                raise ValueError('Fixed split does not satisfy the density contract')
        raise RuntimeError('Unable to sample a scene inside density bounds')


class UrbanSearchEnv(HighwaySearchEnv):
    def __init__(self,split='train',online=False,stop_mode='land'):
        gym.Env.__init__(self)
        if split not in ('train','validation','test') or stop_mode!='land':
            raise ValueError((split,stop_mode))
        self.config_file=DATASET/'configs/author_env_config_land.yaml'
        self.world=DensityWorld(self.config_file,split,online,rng=self.np_random)
        self.drone=UrbanDrone.from_config_file(self.config_file,self.world,rng=self.np_random)
        self.state_space=StateSpace.from_config_file(self.config_file,self.world,self.drone)
        self.reward_space=RewardSpace.from_config_file(self.config_file)
        self.stopping_criteria=StoppingCriteria.from_config_file(self.config_file)
        self.observation_space=self.state_space.get_space()
        self.action_space=ActionSpace.get_space(self.config_file)
        self._steps=0;self._total_reward=0.;self.action_values=None

    def _info(self):
        info=super()._info()
        road=self.world.fraction>0
        info['road_coverage']=float(np.count_nonzero(self.drone.coverage_map&road)/road.sum())
        info['position_rc']=self.drone.position.tolist()
        info['n_objects']=int(self.world.number_of_objects)
        info['target_fraction']=float(self.world.number_of_objects/road.sum())
        return info
