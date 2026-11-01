from collections import deque
import heapq
import numpy as np

DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def neighbors(p, shape):
    for dr, dc in DIRECTIONS:
        q = p[0] + dr, p[1] + dc
        if 0 <= q[0] < shape[0] and 0 <= q[1] < shape[1]:
            yield q


def flood(mask, seeds):
    seen = np.zeros(mask.shape, bool)
    queue = deque()
    for p in seeds:
        p = tuple(p)
        if mask[p] and not seen[p]:
            seen[p] = True
            queue.append(p)
    while queue:
        p = queue.popleft()
        for q in neighbors(p, mask.shape):
            if mask[q] and not seen[q]:
                seen[q] = True
                queue.append(q)
    return seen


def preprocess(grid):
    """Paper Algorithm 1: boundary-seeded reachability (iterative DFS equivalent)."""
    free = grid == 0
    border = [(r, c) for r, c in np.argwhere(free)
              if r in (0, grid.shape[0]-1) or c in (0, grid.shape[1]-1)]
    reachable = flood(free, border)
    out = grid.copy()
    out[free & ~reachable] = 3
    return out


def make_map(size=20, seed=42):
    if size < 8:
        raise ValueError('Map size must be >= 8')
    rng = np.random.default_rng(seed)
    grid = np.zeros((size, size), np.int8)
    # Reproducible synthetic benchmark, not a digitization of the paper figures.
    for _ in range(max(3, size // 4)):
        h, w = rng.integers(1, max(3, size // 5), size=2)
        r, c = rng.integers(1, size - max(h, w) - 1, size=2)
        grid[r:r+h, c:c+w] = 1
    # One explicitly enclosed free cell exercises the paper's preprocessing.
    r = size // 2
    grid[r-1:r+2, r-1:r+2] = 1
    grid[r, r] = 0
    grid[1:3, size-4:size-2] = 2  # synthetic no-fly zone, not real regulation
    return grid


def select_starts(free, count, seed=42):
    coords = np.argwhere(free)
    if count < 1 or count > len(coords):
        raise ValueError('Invalid number of UAVs')
    rng = np.random.default_rng(seed)
    starts = [tuple(map(int, coords[rng.integers(len(coords))]))]
    while len(starts) < count:
        distances = np.min(np.stack([np.sum((coords-p)**2, axis=1) for p in starts]), axis=0)
        starts.append(tuple(map(int, coords[np.argmax(distances)])))
    return starts


def graph_distance(free, start):
    distance = np.full(free.shape, np.inf)
    distance[start] = 0
    queue = deque([start])
    while queue:
        p = queue.popleft()
        for q in neighbors(p, free.shape):
            if free[q] and np.isinf(distance[q]):
                distance[q] = distance[p] + 1
                queue.append(q)
    return distance


def validate_partition(free, labels, starts):
    if np.any(labels[~free] != -1) or np.any(labels[free] < 0):
        raise ValueError('Partition contains missing or forbidden assignments')
    for i, p in enumerate(starts):
        mask = labels == i
        if not mask[p] or not np.array_equal(flood(mask, [p]), mask):
            raise ValueError(f'Region {i} is not connected to its start')


def connected_initialization(free, starts):
    labels = np.full(free.shape, -1, np.int16)
    queue = []
    for i, p in enumerate(starts):
        labels[p] = i
        heapq.heappush(queue, (0, i, p))
    while queue:
        distance, i, p = heapq.heappop(queue)
        for q in neighbors(p, free.shape):
            if free[q] and labels[q] == -1:
                labels[q] = i
                heapq.heappush(queue, (distance+1, i, q))
    validate_partition(free, labels, starts)
    return labels


def partition(free, starts, max_iterations=2000, tolerance=1):
    """DARP cost assignment, signed load updates and anchor-connectivity corrections.

    The paper's abbreviated Algorithm 2 omits a concrete connectivity rule and uses
    an absolute load correction; implementation choices are recorded in README.
    Always return a validated connected assignment and expose residual imbalance.
    """
    count = len(starts)
    distance = np.stack([graph_distance(free, p) + 1 for p in starts])
    if np.any(np.all(~np.isfinite(distance), axis=0)[free]):
        raise ValueError('Every free component must contain a UAV start')
    ideal = int(free.sum()) / count
    cost = distance.copy()
    best = connected_initialization(free, starts)
    best_error = np.max(np.abs(np.bincount(best[free], minlength=count)-ideal))
    used = 0
    for iteration in range(max_iterations):
        used = iteration + 1
        labels = np.argmin(cost, axis=0).astype(np.int16)
        labels[~free] = -1
        for i, p in enumerate(starts):
            labels[p] = i
        sizes = np.bincount(labels[free], minlength=count)
        connected = True
        for i, p in enumerate(starts):
            own = labels == i
            anchor = flood(own, [p])
            detached = own & ~anchor
            if detached.any():
                connected = False
                # Penalize detached islands; lower costs along graph paths to anchor.
                cost[i, detached] *= 1.15
                for target in np.argwhere(detached)[::max(1, int(detached.sum())//8)]:
                    q = tuple(target)
                    while distance[i, q[0], q[1]] > 1:
                        cost[i, q[0], q[1]] *= 0.98
                        options = [x for x in neighbors(q, free.shape) if free[x]]
                        q = min(options, key=lambda x: distance[i, x[0], x[1]])
        error = float(np.max(np.abs(sizes - ideal)))
        if connected and error < best_error:
            best, best_error = labels.copy(), error
        if connected and error <= tolerance:
            best, best_error = labels.copy(), error
            break
        for i in range(count):
            cost[i, free] *= np.exp(0.03 * (sizes[i]-ideal)/ideal)
        # Keep anchor cells permanently assigned to their owning UAV.
        for i, p in enumerate(starts):
            cost[:, p[0], p[1]] = 1e12
            cost[i, p[0], p[1]] = 0
        cost[:, ~free] = np.inf
    # Improve connected result by safe boundary transfers when cost iterations stall.
    best = balance_boundaries(best, free, starts)
    sizes = np.bincount(best[free], minlength=count)
    validate_partition(free, best, starts)
    return best, dict(iterations=used, sizes=sizes.tolist(), ideal=ideal,
                      max_absolute_error=float(np.max(abs(sizes-ideal))),
                      balanced=bool(np.max(abs(sizes-ideal)) <= tolerance),
                      boundary_refinement=True)


def balance_boundaries(labels, free, starts):
    labels = labels.copy()
    anchors = set(starts)
    count = len(starts)
    for _ in range(int(free.sum()) * 2):
        sizes = np.bincount(labels[free], minlength=count)
        candidates = []
        for p0 in np.argwhere(free):
            p = tuple(p0)
            if p in anchors:
                continue
            donor = int(labels[p])
            for recipient in {int(labels[q]) for q in neighbors(p, free.shape) if free[q]}:
                gain = sizes[donor] - sizes[recipient] - 1
                if gain > 0:
                    candidates.append((-gain, p, donor, recipient))
        changed = False
        for _, p, donor, recipient in sorted(candidates):
            own = labels == donor
            own[p] = False
            if flood(own, [starts[donor]]).sum() == own.sum():
                labels[p] = recipient
                changed = True
                break
        if not changed:
            break
    return labels
