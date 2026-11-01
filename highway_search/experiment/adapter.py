"""Road corridor adaptation around the verified author implementation.

The provided package supplies unmodified author learning, state, reward and
detector components. This module changes geography and movement validity only.
"""
from pathlib import Path
from functools import lru_cache
import sys
import numpy as np
import gymnasium as gym
from scipy.ndimage import binary_dilation, label

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / 'OSM_Highway_Paper_Training_48x48_20m'
sys.path.insert(0, str(DATASET))
import bootstrap
from highway_env import DatasetWorld, HighwaySearchEnv, load_split
from drone_grid_env.envs.drone import Drone
from drone_grid_env.envs.state import StateSpace
from drone_grid_env.envs.reward import RewardSpace
from drone_grid_env.envs.stopping_criteria import StoppingCriteria
from drone_grid_env.envs.action import ActionSpace
from drone_grid_env.envs.utils import Zone


@lru_cache(maxsize=1)
def geometry():
    fraction = np.load(DATASET / 'data/road_fraction.npy')
    road = fraction > 0
    # One ring of eight adjacent grid cells; cardinal expansion is 20 m.
    # Diagonal cell-center expansion is sqrt(2)*20 m, not a Euclidean buffer.
    allowed = binary_dilation(road, structure=np.ones((3, 3), bool), iterations=1)
    boundary = np.zeros_like(road)
    boundary[[0, -1], :] = True
    boundary[:, [0, -1]] = True
    portal_labels, count = label(road & boundary, structure=np.ones((3, 3), bool))
    portals = []
    for i in range(1, count + 1):
        cells = np.argwhere(portal_labels == i)
        portals.append(cells[np.argmin(((cells - cells.mean(axis=0)) ** 2).sum(axis=1))].tolist())
    if not portals:
        raise ValueError('No road entrance on the map boundary')
    components, n = label(allowed)  # four-connectivity, matching the author actions
    portal_components = {int(components[tuple(p)]) for p in portals}
    if n != 1 or portal_components != {1}:
        raise ValueError('Corridor must be four-connected and accessible from every entrance')
    return fraction, road, allowed, portals


class CorridorWorld(DatasetWorld):
    def reset(self, rng=None, scenario_index=None):
        super().reset(rng=rng, scenario_index=scenario_index)
        _, _, allowed, portals = geometry()
        self._no_fly_zone_map = ~allowed.copy()
        self.start_landing_zones = [Zone(int(r), int(c), 1, 1) for r, c in portals]
        self._start_landing_map = None


class CorridorDrone(Drone):
    def _valid_new_position(self, new_position):
        return super()._valid_new_position(new_position) and not self._world.no_fly_zone_map[tuple(new_position)]


class CorridorEnv(HighwaySearchEnv):
    def __init__(self, split='train', online=False, stop_mode='land'):
        gym.Env.__init__(self)
        if split not in ('train', 'validation', 'test') or stop_mode not in ('land', 'all_objects'):
            raise ValueError((split, stop_mode))
        self.config_file = DATASET / f'configs/author_env_config_{stop_mode}.yaml'
        self.world = CorridorWorld(self.config_file, split, online, rng=self.np_random)
        self.drone = CorridorDrone.from_config_file(self.config_file, self.world, rng=self.np_random)
        self.state_space = StateSpace.from_config_file(self.config_file, self.world, self.drone)
        self.reward_space = RewardSpace.from_config_file(self.config_file)
        self.stopping_criteria = StoppingCriteria.from_config_file(self.config_file)
        self.observation_space = self.state_space.get_space()
        self.action_space = ActionSpace.get_space(self.config_file)
        self._steps = 0
        self._total_reward = 0.
        self.action_values = None

    def reset(self, seed=None, options=None):
        # Author Drone.reset does not clear this cache; avoid stale coverage after
        # an episode with immediate LAND. State/detection/reward remain original.
        self.drone._coverage_map = None
        return super().reset(seed=seed, options=options)

    def _info(self):
        info = super()._info()
        _, road, allowed, _ = geometry()
        info['road_coverage'] = float(np.count_nonzero(self.drone.coverage_map & road) / road.sum())
        info['allowed_cells'] = int(allowed.sum())
        info['position_rc'] = self.drone.position.tolist()
        return info
