"""Geometry-only, corridor-constrained boustrophedon coverage baseline.

Paper principle: parallel FoV-width swaths, alternating directions, complete
coverage then LAND. Highway adaptation: clip swaths to feasible cells, connect
with cardinal BFS, and cover geometric gaps left by clipping. No object/prior
map, detector outputs, rewards or test performance enters route planning.
"""
from collections import deque
from functools import lru_cache
import numpy as np

DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0))


class RowCoveragePlanner:
    def __init__(self, allowed, target, fov=11):
        self.allowed = np.asarray(allowed, bool).copy()
        self.target = np.asarray(target, bool).copy()
        assert fov % 2 == 1 and np.all(~self.target | self.allowed)
        self.fov, self.radius = fov, fov // 2
        self.h, self.w = self.allowed.shape

    @lru_cache(maxsize=None)
    def tree(self, start):
        parent = {start: None}
        q = deque([start])
        while q:
            r, c = q.popleft()
            for dr, dc in DELTAS:
                cell = r + dr, c + dc
                if (0 <= cell[0] < self.h and 0 <= cell[1] < self.w
                        and self.allowed[cell] and cell not in parent):
                    parent[cell] = (r, c)
                    q.append(cell)
        return parent

    def connect(self, start, goal):
        parent = self.tree(start)
        if goal not in parent:
            raise ValueError(f'Unreachable sweep waypoint: {goal}')
        out = [goal]
        while out[-1] != start:
            out.append(parent[out[-1]])
        return out[::-1]

    def mark(self, covered, cell):
        r, c = cell
        k = self.radius
        covered[max(0, r-k):min(self.h, r+k+1),
                max(0, c-k):min(self.w, c+k+1)] = True

    def candidate(self, start, transpose=False, reverse_bands=False, reverse_first=False):
        target = self.target.T if transpose else self.target
        allowed = self.allowed.T if transpose else self.allowed
        n, m = target.shape
        # Equal-width bands; the final partial band's center is clamped inward
        # so the full FoV reaches the far edge. Boundary overlap is unavoidable.
        centers = list(dict.fromkeys(min(lo+self.radius, n-1-self.radius)
                                     for lo in range(0, n, self.fov)))
        if reverse_bands:
            centers.reverse()
        covered = np.zeros_like(self.target)
        route = [start]
        self.mark(covered, start)
        waypoints = []
        for i, rr in enumerate(centers):
            cols = np.flatnonzero(allowed[rr])
            if (i % 2 == 1) ^ reverse_first:
                cols = cols[::-1]
            waypoints.extend((int(cc), rr) if transpose else (rr, int(cc)) for cc in cols)
        # Sweep completion is a geometric condition, never true target recall.
        for goal in waypoints:
            if not np.any(self.target & ~covered):
                break
            segment = self.connect(route[-1], goal)
            for cell in segment[1:]:
                route.append(cell)
                self.mark(covered, cell)
                if not np.any(self.target & ~covered):
                    break
        main_steps = len(route)-1
        # Clipping a swath to a narrow/curved corridor can leave edge fragments.
        # Complete them in the same band order and alternating within-band
        # direction, using only public road geometry. Every connector counts.
        gaps = []
        cells = [tuple(map(int, p)) for p in np.argwhere(target)]
        cells.sort(key=lambda p: ((-(p[0]//self.fov) if reverse_bands else p[0]//self.fov),
                                  -p[1] if ((p[0]//self.fov)%2 == 1)^reverse_first else p[1], p[0]))
        for p in cells:
            goal = (p[1], p[0]) if transpose else p
            if covered[goal]:
                continue
            gaps.append(goal)
            segment = self.connect(route[-1], goal)
            for cell in segment[1:]:
                route.append(cell)
                self.mark(covered, cell)
        assert np.all(covered[self.target])
        return {'path_rc': route, 'transpose': transpose, 'reverse_bands': reverse_bands,
                'reverse_first': reverse_first, 'swath_centers': centers,
                'main_steps': main_steps, 'gap_waypoints': gaps,
                'movement_steps': len(route)-1}

    def plan(self, start):
        start = tuple(map(int, start))
        assert self.allowed[start]
        candidates = [self.candidate(start, t, b, d)
                      for t in (False, True) for b in (False, True) for d in (False, True)]
        selected = min(candidates, key=lambda r: r['movement_steps'])
        selected['candidate_lengths'] = [r['movement_steps'] for r in candidates]
        path = np.asarray(selected['path_rc'])
        assert self.allowed[path[:, 0], path[:, 1]].all()
        assert np.all(np.abs(np.diff(path, axis=0)).sum(axis=1) == 1)
        return selected


def path_actions(path):
    return [DELTAS.index(tuple(b-a)) for a, b in zip(np.asarray(path)[:-1], np.asarray(path)[1:])]


if __name__ == '__main__':
    import json
    from adapter import geometry
    _, road, allowed, portals = geometry()
    planner = RowCoveragePlanner(allowed, road)
    for start in portals:
        r = planner.plan(start)
        print(json.dumps({k:v for k,v in r.items() if k != 'path_rc'}), flush=True)
