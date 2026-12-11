"""Urban environment with dynamic FoV, opaque buildings and visible coverage."""
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np
import gymnasium as gym
from drone_grid_env.envs.world.sim_world import SimWorld
from drone_grid_env.envs.drone import Drone
from drone_grid_env.envs.state import StateSpace
from drone_grid_env.envs.reward import RewardSpace
from drone_grid_env.envs.stopping_criteria import StoppingCriteria
from drone_grid_env.envs.action import ActionSpace
from drone_grid_env.envs.utils import count_gt_classified_objects
from urban_generation import generate_episode,FAMILIES

DATASET=Path(__file__).resolve().parents[1]/'datasets/urban_10m_fov5_density10_20'


@lru_cache(maxsize=3)
def load_split(split):
    with np.load(DATASET/f'data/{split}.npz') as z:return {k:z[k] for k in z.files}


@lru_cache(maxsize=1)
def heldout_layout_hashes():
    return {hashlib.sha256(m.tobytes()).digest() for s in ('validation','test') for m in load_split(s)['object_maps']}


@lru_cache(maxsize=1)
def geometry():
    return {k:np.load(DATASET/f'data/{k}.npy') for k in ('road_fraction','no_fly_mask','visibility_lookup')}


class DatasetWorld(SimWorld):
    def __init__(self,config_file,split,online=False,rng=None):
        reference=SimWorld.from_config_file(config_file,rng=np.random.default_rng(0))
        self.__dict__.update(reference.__dict__)
        self.split,self.online=split,online
        maps=geometry();self.fraction=maps['road_fraction'];self.static_no_fly=maps['no_fly_mask']
        self.visibility=maps['visibility_lookup'];self.rng=rng if rng is not None else np.random.default_rng()
        self.reset(self.rng)

    def reset(self,rng=None,scenario_index=None):
        if rng is not None:self.rng=rng
        if self.online:
            if self.split!='train':raise ValueError('Only training may generate online scenes')
            for _ in range(100):
                seed=(FAMILIES['train']<<32)+int(self.rng.integers(0,2**32))
                objects,prior,_,_=generate_episode(self.fraction,seed)
                if hashlib.sha256(objects.tobytes()).digest() not in heldout_layout_hashes():break
            else:raise RuntimeError('Holdout exclusion exhausted')
            self.scenario_index=-1
        else:
            z=load_split(self.split)
            i=int(self.rng.integers(len(z['scenario_seed']))) if scenario_index is None else int(scenario_index)
            if not 0<=i<len(z['scenario_seed']):raise IndexError(i)
            self.scenario_index=i;seed=int(z['scenario_seed'][i]);objects=z['object_maps'][i];prior=z['prior_maps'][i]
        self.scenario_seed=seed;self._object_map=objects.copy().astype(bool)
        self._prior_knowledge_map=prior.copy();self._no_fly_zone_map=self.static_no_fly

    def create_observation(self,coordinate_local,fov):
        r,c=map(int,coordinate_local);h,w=map(int,fov);rh,rw=h//2,w//2
        visible=self.visibility[r,c]
        if visible.shape!=(h,w):raise ValueError('Visibility/FoV mismatch: rebuild lookup')
        gt=np.pad(self.object_map,((rh,rh),(rw,rw)))[r:r+h,c:c+w]&visible
        coordinates=self.get_coordinates_with_uncertainty(gt,self.config.observation_uncertainty)
        obs=np.zeros((h,w),np.float32);obs[coordinates[:,0],coordinates[:,1]]=1
        obs[~visible]=0
        return obs


class UrbanDrone(Drone):
    def _valid_new_position(self,p):
        return super()._valid_new_position(p) and not self._world.no_fly_zone_map[tuple(p)]

    def reset(self,rng=None):
        self._coverage_map=None;super().reset(rng)

    @property
    def coverage_map(self):
        if self._coverage_map is None:
            h,w=self._world.size;fh,fw=map(int,self.fov);rh,rw=fh//2,fw//2
            result=np.zeros((h+2*rh,w+2*rw),np.uint8)
            for position in self.flight_path:
                r,c=map(int,position)
                result[r:r+fh,c:c+fw]|=self._world.visibility[r,c].astype(np.uint8)*255
            self._coverage_map=result[rh:rh+h,rw:rw+w].copy()
        return self._coverage_map


class HighwaySearchEnv(gym.Env):
    metadata={'render_modes':[]}
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self._steps=0;self._total_reward=0.;self.action_values=None
        self.world.reset(rng=self.np_random,scenario_index=(options or {}).get('scenario_index'))
        self.drone.reset(rng=self.np_random);self.stopping_criteria.reset()
        return self.state_space.get_state(),self._info()

    def step(self,action):
        if not self.action_space.contains(action):raise ValueError(action)
        with self.reward_space.calculate_reward(self.world,self.drone,self.stopping_criteria,int(action)):
            if ActionSpace.is_movement_action(action):self.drone.fly(action)
            if action==ActionSpace.LAND:self.drone.land()
            done=self.drone.battery_level<=0 or self.stopping_criteria.can_terminate(self.world,self.drone,action)
        reward=float(self.reward_space.get_reward());self._steps+=1;self._total_reward+=reward
        return self.state_space.get_state(),reward,bool(done),False,self._info()

    def _info(self):
        found=count_gt_classified_objects(self.world,self.drone)
        return {'rew':self._total_reward,'bat':self.drone.battery_level,'cw':found,
            'cwp':found/self.world.number_of_objects,'cov':np.count_nonzero(self.drone.coverage_map)/np.prod(self.world.size),
            'stp':self._steps,'pl':self.drone.flight_path.total_distance,
            'path_m':self.drone.flight_path.total_distance*10,'scenario_seed':self.world.scenario_seed,
            'action_values':self.action_values}

    def set_action_values(self,values):self.action_values=np.asarray(values).ravel()
