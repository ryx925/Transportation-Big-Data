import numpy as np
from .maps import DIRECTIONS, neighbors, flood


class CoverageEnv:
    def __init__(self, region, start, max_steps=None, frontier_mode='new', milestones=(.25, .5, .75)):
        self.region = np.asarray(region, bool)
        self.start = tuple(map(int, start))
        if not self.region[self.start] or not np.array_equal(flood(self.region, [self.start]), self.region):
            raise ValueError('Coverage region must be connected to start')
        self.max_steps = max_steps or 4 * int(self.region.sum())
        self.frontier_mode = frontier_mode
        self.milestones = milestones
        self.frontier = np.zeros(self.region.shape, bool)
        for p0 in np.argwhere(self.region):
            p = tuple(p0)
            ns = list(neighbors(p, self.region.shape))
            self.frontier[p] = len(ns) < 4 or any(not self.region[q] for q in ns)
        self.reset()

    def reset(self, start=None):
        self.position = tuple(map(int, start)) if start is not None else self.start
        if not self.region[self.position]:
            raise ValueError('Start outside assigned region')
        self.visited = np.zeros_like(self.region)
        self.visited[self.position] = True
        self.path = [self.position]
        self.steps = self.revisits = self.invalid = 0
        self.paid_milestones = set()
        self.done = int(self.region.sum()) == 1
        return self.observe()

    def observe(self):
        position = np.zeros(self.region.shape, np.float32)
        position[self.position] = 1
        return np.stack((self.region.astype(np.float32), self.visited.astype(np.float32), position))

    def metrics(self):
        return dict(coverage=float(self.visited.sum()/self.region.sum()),
                    redundancy=self.revisits/max(1, self.steps), steps=self.steps,
                    invalid_moves=self.invalid, visited_cells=int(self.visited.sum()),
                    total_cells=int(self.region.sum()), complete=bool(np.all(self.visited[self.region])))

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode ended; call reset')
        old = self.position
        dr, dc = DIRECTIONS[int(action)]
        p = old[0]+dr, old[1]+dc
        valid = 0 <= p[0] < self.region.shape[0] and 0 <= p[1] < self.region.shape[1] and self.region[p]
        new = bool(valid and not self.visited[p])
        reward = -0.05  # per-step cost, added to mutually exclusive event reward
        if not valid:
            self.invalid += 1
            reward -= 2.0
        else:
            self.position = p
            if new:
                reward += 2.0
            else:
                uncovered_near_old = any(self.region[q] and not self.visited[q] for q in neighbors(old, self.region.shape))
                reward -= 0.5 if uncovered_near_old else 0.05
            self.visited[p] = True
            if self.frontier[p] and (new or self.frontier_mode == 'every'):
                reward += 0.5
        # Equation (5) counts repeated occupied positions, including failed moves.
        self.revisits += int(not new)
        self.steps += 1
        self.path.append(self.position)
        coverage = self.metrics()['coverage']
        for threshold in self.milestones:
            if coverage >= threshold and threshold not in self.paid_milestones:
                self.paid_milestones.add(threshold)
                reward += 1.0
        terminated = bool(np.all(self.visited[self.region]))
        if terminated:
            reward += 20.0
        truncated = self.steps >= self.max_steps and not terminated
        self.done = terminated or truncated
        return self.observe(), reward, terminated, truncated, self.metrics()
