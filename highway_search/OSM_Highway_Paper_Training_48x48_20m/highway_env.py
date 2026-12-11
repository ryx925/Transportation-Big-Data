"""Headless Gymnasium environment using the original paper's core components."""
from pathlib import Path
import hashlib
from functools import lru_cache
import numpy as np
import gymnasium as gym
import bootstrap
from drone_grid_env.envs.world.sim_world import SimWorld
from drone_grid_env.envs.drone import Drone
from drone_grid_env.envs.state import StateSpace
from drone_grid_env.envs.reward import RewardSpace
from drone_grid_env.envs.stopping_criteria import StoppingCriteria
from drone_grid_env.envs.action import ActionSpace
from drone_grid_env.envs.utils import count_gt_classified_objects
from preprocess import generate_episode,FAMILIES

ROOT=Path(__file__).resolve().parent

@lru_cache(maxsize=3)
def load_split(split, root=ROOT):
    with np.load(root/f'data/{split}.npz',allow_pickle=False) as z:
        return {name:z[name] for name in z.files}

@lru_cache(maxsize=1)
def heldout_layout_hashes(root=ROOT):
    return {hashlib.sha256(m.tobytes()).digest() for split in ['validation','test']
            for m in load_split(split,root)['object_maps']}

class DatasetWorld(SimWorld):
    def __init__(self,config_file,split,online=False,rng=None):
        reference=SimWorld.from_config_file(config_file,rng=np.random.default_rng(0))
        self.__dict__.update(reference.__dict__)
        self.split=split
        self.online=online
        self.dataset_root=Path(config_file).parent.parent
        self.fraction=np.load(self.dataset_root/'data/road_fraction.npy')
        self.rng=rng if rng is not None else np.random.default_rng()
        self.reset(self.rng)

    def reset(self,rng=None,scenario_index=None):
        if rng is not None: self.rng=rng
        if self.online:
            if self.split!='train': raise ValueError('Online generation is limited to training')
            for _ in range(100):
                seed=(FAMILIES['train']<<32)+int(self.rng.integers(0,2**32))
                objects,prior,_,_=generate_episode(self.fraction,seed)
                if hashlib.sha256(objects.tobytes()).digest() not in heldout_layout_hashes(self.dataset_root): break
            else: raise RuntimeError('Could not sample an independent training layout')
            self.scenario_index=-1
        else:
            z=load_split(self.split,self.dataset_root)
            self.scenario_index=int(self.rng.integers(len(z['scenario_seed']))) if scenario_index is None else int(scenario_index)
            if not 0<=self.scenario_index<len(z['scenario_seed']): raise IndexError(self.scenario_index)
            seed=int(z['scenario_seed'][self.scenario_index])
            objects=z['object_maps'][self.scenario_index]
            prior=z['prior_maps'][self.scenario_index]
        self.scenario_seed=seed
        self._object_map=objects.copy().astype(np.bool_)
        self._prior_knowledge_map=prior.copy().astype(np.uint8)
        self._no_fly_zone_map=np.zeros(self.size,dtype=np.bool_)

class HighwaySearchEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,split='train',online=False,stop_mode='land'):
        if split not in FAMILIES: raise ValueError(split)
        if stop_mode not in ['land','all_objects']: raise ValueError(stop_mode)
        super().__init__()
        self.config_file=ROOT/f'configs/author_env_config_{stop_mode}.yaml'
        self.world=DatasetWorld(self.config_file,split,online,rng=self.np_random)
        self.drone=Drone.from_config_file(self.config_file,self.world,rng=self.np_random)
        self.state_space=StateSpace.from_config_file(self.config_file,self.world,self.drone)
        self.reward_space=RewardSpace.from_config_file(self.config_file)
        self.stopping_criteria=StoppingCriteria.from_config_file(self.config_file)
        self.observation_space=self.state_space.get_space()
        self.action_space=ActionSpace.get_space(self.config_file)
        self._steps=0;self._total_reward=0.;self.action_values=None

    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        self._steps=0;self._total_reward=0.;self.action_values=None
        self.world.reset(rng=self.np_random,scenario_index=(options or {}).get('scenario_index'))
        self.drone.reset(rng=self.np_random)
        self.stopping_criteria.reset()
        return self.state_space.get_state(),self._info()

    def step(self,action):
        if not self.action_space.contains(action): raise ValueError(action)
        with self.reward_space.calculate_reward(self.world,self.drone,self.stopping_criteria,int(action)):
            if ActionSpace.is_movement_action(action): self.drone.fly(action)
            if action==ActionSpace.LAND: self.drone.land()
            terminated=self.drone.battery_level<=0 or self.stopping_criteria.can_terminate(self.world,self.drone,action)
        reward=float(self.reward_space.get_reward())
        self._steps+=1;self._total_reward+=reward
        return self.state_space.get_state(),reward,bool(terminated),False,self._info()

    def _info(self):
        found=count_gt_classified_objects(self.world,self.drone)
        return {'rew':self._total_reward,'bat':self.drone.battery_level,'cw':found,
            'cwp':found/self.world.number_of_objects,'cov':np.count_nonzero(self.drone.coverage_map)/self.drone.coverage_map.size,
            'stp':self._steps,'pl':self.drone.flight_path.total_distance,
            'path_m':self.drone.flight_path.total_distance*(960/self.world.size[1]),
            'scenario_seed':self.world.scenario_seed,'action_values':self.action_values}

    def set_action_values(self,values): self.action_values=np.asarray(values).ravel()
