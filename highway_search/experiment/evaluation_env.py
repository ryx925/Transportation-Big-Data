"""Evaluation-only incremental coverage cache; training dynamics are unchanged."""
import numpy as np
from adapter import CorridorEnv, CorridorDrone


class CachedCoverageDrone(CorridorDrone):
    def fly(self, action):
        covered = self.coverage_map.copy()
        old = self.position.copy()
        super().fly(action)
        if not np.array_equal(old, self.position):
            r, c = map(int, self.position)
            h, w = map(int, self.fov // 2)
            covered[max(0,r-h):r+h+1,max(0,c-w):c+w+1] = 255
        self._coverage_map = covered


class EvaluationEnv(CorridorEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Preserve the original instance and all StateSpace references and RNG.
        self.drone.__class__ = CachedCoverageDrone
