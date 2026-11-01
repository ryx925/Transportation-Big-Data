"""Deterministic diagnostics. These are not claimed as the paper's STC implementation."""
from collections import deque
from .maps import neighbors, DIRECTIONS


def nearest_unvisited(env):
    """Shortest path to the nearest unvisited cell; known-map greedy baseline."""
    queue = deque([env.position])
    parent = {env.position: None}
    target = None
    while queue:
        p = queue.popleft()
        if not env.visited[p]:
            target = p
            break
        for q in neighbors(p, env.region.shape):
            if env.region[q] and q not in parent:
                parent[q] = p
                queue.append(q)
    if target is None:
        return 0
    while parent[target] != env.position:
        target = parent[target]
    delta = target[0]-env.position[0], target[1]-env.position[1]
    return DIRECTIONS.index(delta)
