"""Per-drone horizontal routing. No access to simulator geometry."""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from scipy.ndimage import uniform_filter

MAX_RANGE = 3.2
BEAMS = 60
RESOLUTION = 0.22
SIZE = 88


@lru_cache
def grid_edges():
    width = SIZE
    x, y = np.indices((width, width))
    ids = x * width + y
    source, destination, corner_x, corner_y, length = [], [], [], [], []
    for dx, dy in [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]:
        i, j = x + dx, y + dy
        valid = (i >= 0) & (j >= 0) & (i < width) & (j < width)
        source.extend(ids[valid])
        destination.extend((i * width + j)[valid])
        corner_x.extend((i * width + y)[valid])
        corner_y.extend((x * width + j)[valid])
        length.extend(np.full(valid.sum(), RESOLUTION * np.hypot(dx, dy)))
    order = np.lexsort((destination, source))
    return tuple(np.asarray(a)[order] for a in (source, destination, corner_x, corner_y, length))


@njit(cache=True)
def record_scan(state, base, pos, rays, ranges):
    _, n, k = rays.shape
    # Accumulate each drone's own cells. Preserve occupied cells even when a
    # later ray grazes the same coarse cell on its way through free space.
    for i in range(len(pos)):
        for ray in range(n):
            ux, uy = rays[i, ray]
            distance = ranges[i, ray]
            along = 0.06
            while along < distance - 0.14:
                x = int(np.floor((pos[i, 0] + along * ux - base[i, 0]) / RESOLUTION))
                y = int(np.floor((pos[i, 1] + along * uy - base[i, 1]) / RESOLUTION))
                if 0 <= x < SIZE and 0 <= y < SIZE and state[i, x, y] == 0:
                    state[i, x, y] = -1
                along += 0.10
            if distance < MAX_RANGE - 0.055:
                x = int(np.floor((pos[i, 0] + distance * ux - base[i, 0]) / RESOLUTION))
                y = int(np.floor((pos[i, 1] + distance * uy - base[i, 1]) / RESOLUTION))
                if 0 <= x < SIZE and 0 <= y < SIZE:
                    state[i, x, y] = 1


@njit(cache=True)
def integrate(evidence, base, pos, rays, ranges):
    """Store signed evidence so contradictory scans can reopen a blocked cell."""
    cells = evidence.shape[1]
    for agent in range(len(pos)):
        for beam in range(ranges.shape[1]):
            ux, uy = rays[agent, beam]
            dist = ranges[agent, beam]
            along = 0.08
            while along < dist - 0.18:
                x = int(np.floor((pos[agent, 0] + along * ux - base[agent, 0]) / RESOLUTION))
                y = int(np.floor((pos[agent, 1] + along * uy - base[agent, 1]) / RESOLUTION))
                if 0 <= x < cells and 0 <= y < cells:
                    evidence[agent, x, y] = max(-8, evidence[agent, x, y] - 1)
                along += 0.17
            if dist < MAX_RANGE - 0.055:
                # Place a hit just inside the obstacle rather than inflating into scanned free space.
                hit = dist + 0.045
                x = int(np.floor((pos[agent, 0] + hit * ux - base[agent, 0]) / RESOLUTION))
                y = int(np.floor((pos[agent, 1] + hit * uy - base[agent, 1]) / RESOLUTION))
                if 0 <= x < cells and 0 <= y < cells:
                    evidence[agent, x, y] = min(13, evidence[agent, x, y] + 5)


class _Grid:
    def __init__(self, pos, goals):
        self.origin = (pos[:, :2] + goals[:, :2]) / 2 - SIZE * RESOLUTION / 2
        self.goal = goals.copy()
        self.gaps = np.full((len(pos), SIZE, SIZE), 10.0)
        self.cells = np.arange(len(pos))

    def ij(self, points):
        ndim = points.ndim - 2
        tile = self.origin.reshape((len(self.origin),) + (1,) * ndim + (2,))
        return np.floor((points - tile) / RESOLUTION).astype(np.int32).clip(0, SIZE - 1)

    def clearance(self, points):
        coordinate = self.ij(points)
        agents = self.cells.reshape((len(self.cells),) + (1,) * (points.ndim - 2))
        return self.gaps[agents, coordinate[..., 0], coordinate[..., 1]]

    @staticmethod
    def velocity(pos, goals, waypoint):
        direction = waypoint - pos
        xy = np.linalg.norm(direction[:, :2], axis=1)
        speed = np.minimum(1.15, 2.2 * xy)
        direction[:, :2] *= (speed / np.maximum(xy, 1.0e-8))[:, None]
        direction[:, 2] = np.clip(1.8 * direction[:, 2], -0.5, 0.5)
        return direction


class FilterRoute(_Grid):
    """The comparison baseline retains every occupied cell."""

    def __init__(self, pos, goals):
        super().__init__(pos, goals)
        self.grid = np.zeros(self.gaps.shape, dtype=np.int8)
        self.paths = np.full((len(pos), SIZE * SIZE), -9999, dtype=np.int32)

    def observe(self, pos, rays, ranges, reached):
        record_scan(self.grid, self.origin, pos, rays, ranges)
        source, dest, cx, cy, length = grid_edges()
        goal_ij = self.ij(self.goal[:, :2])
        for i in np.flatnonzero(~reached):
            blocked = self.grid[i] > 0
            if blocked.any():
                self.gaps[i] = distance_transform_edt(~blocked) * RESOLUTION - 0.45 * RESOLUTION
            free = (self.gaps[i] > 0.12).ravel()
            keep = free[source] & free[dest] & free[cx] & free[cy]
            weights = length[keep] * (1.0 + 0.10 * (self.grid[i].ravel()[dest[keep]] == 0))
            graph = csr_matrix(
                (weights, (source[keep], dest[keep])), shape=(SIZE * SIZE, SIZE * SIZE)
            )
            a, b = goal_ij[i]
            g = a * SIZE + b
            if not free[g]:
                nearest = np.flatnonzero(free)
                g = nearest[np.argmin((nearest // SIZE - a) ** 2 + (nearest % SIZE - b) ** 2)]
            _, self.paths[i] = dijkstra(graph, indices=g, directed=True, return_predecessors=True)

    def target(self, pos, goals):
        guess = goals.copy()
        current_ij = self.ij(pos[:, :2])
        current = current_ij[:, 0] * SIZE + current_ij[:, 1]
        # If near an occupied-cell boundary, start from a nearby reachable cell
        # instead of asking the policy to fly through the detected wall.
        bad = self.paths[self.cells, current] < 0
        if bad.any():
            offsets = np.array([(a, b) for a in range(-2, 3) for b in range(-2, 3)])
            grid = (current_ij[bad, None] + offsets).clip(0, SIZE - 1)
            linear = grid[:, :, 0] * SIZE + grid[:, :, 1]
            valid = self.paths[self.cells[bad, None], linear] >= 0
            cost = (offsets**2).sum(-1) + np.where(valid, 0, 1.0e6)
            current[bad] = linear[np.arange(bad.sum()), cost.argmin(-1)]
        best = current.copy()
        for _ in range(7):
            further = self.paths[self.cells, current]
            current = np.where(further >= 0, further, current)
            dest = self.origin + RESOLUTION * (
                np.column_stack((current // SIZE, current % SIZE)) + 0.5
            )
            samples = (
                pos[:, None, :2]
                + np.linspace(0.18, 1.0, 8)[None, :, None] * (dest - pos[:, :2])[:, None, :]
            )
            clear = self.clearance(samples).min(axis=1) > 0.10
            best = np.where(clear, current, best)
        center = self.origin + RESOLUTION * (np.column_stack((best // SIZE, best % SIZE)) + 0.5)
        goal_samples = (
            pos[:, None, :2]
            + np.linspace(0.03, 1.0, 50)[None, :, None] * (goals[:, :2] - pos[:, :2])[:, None, :]
        )
        straight = (self.clearance(goal_samples).min(axis=1) > 0.12) & (
            np.linalg.norm(goals[:, :2] - pos[:, :2], axis=1) < 3.0
        )
        guess[~straight, :2] = center[~straight]
        return guess


class GuardRoute(_Grid):
    """Update signed range evidence and trace a clearance-weighted path."""

    def __init__(self, pos, goals):
        super().__init__(pos, goals)
        self.evidence = np.zeros(self.gaps.shape, dtype=np.int8)
        self.visits = np.zeros(self.gaps.shape, dtype=np.float32)
        self.lookahead = np.column_stack((pos[:, :2], goals[:, 2]))

    def target(self, pos, goals):
        return self.lookahead.copy()

    @staticmethod
    def center(grid_origin, cells):
        return grid_origin + RESOLUTION * (np.column_stack((cells // SIZE, cells % SIZE)) + 0.5)

    def observe(self, pos, rays, ranges, reached):
        integrate(self.evidence, self.origin, pos, rays, ranges)
        current_cells = self.ij(pos[:, :2])
        final_cells = self.ij(self.goal[:, :2])
        self.visits[self.cells, current_cells[:, 0], current_cells[:, 1]] += 1.0
        self.visits *= 0.992
        for agent in np.flatnonzero(~reached):
            cell = current_cells[agent]
            final = final_cells[agent]
            self.lookahead[agent, :2] = self.plan(agent, pos[agent, :2], cell, final)

    def plan(self, agent, pos, current, goal):
        evidence = self.evidence[agent]
        blocked = evidence >= 2
        gap = distance_transform_edt(~blocked) * RESOLUTION - 0.45 * RESOLUTION
        self.gaps[agent] = gap
        risk = np.maximum(0.32 - gap, 0.0)
        free = gap >= 0.11
        free[tuple(current)] = True
        unknown = evidence == 0
        visited = uniform_filter(self.visits[agent], size=7)
        source, dest, corner_x, corner_y, length = grid_edges()
        free = free.ravel()
        keep = free[source] & free[dest] & free[corner_x] & free[corner_y]
        start_index = current[0] * SIZE + current[1]
        goal_index = goal[0] * SIZE + goal[1]
        if not free[goal_index]:
            all_free = np.flatnonzero(free)
            offsets = np.column_stack((all_free // SIZE, all_free % SIZE)) - goal
            goal_index = all_free[np.argmin((offsets**2).sum(axis=1))]
        # Edge cost uses endpoint averages so that opposite traversals have the same cost.
        penalty = (1.0 + 2.7 * unknown + 8.0 * risk).ravel()
        weights = length[keep] * 0.5 * (penalty[source[keep]] + penalty[dest[keep]])
        graph = csr_matrix((weights, (source[keep], dest[keep])), shape=(SIZE * SIZE, SIZE * SIZE))
        _, parents = dijkstra(graph, indices=goal_index, return_predecessors=True)
        path = [start_index]
        for _ in range(13):
            parent = parents[path[-1]]
            if parent < 0:
                break
            path.append(parent)
        if not path[1:]:
            # Near the actual goal, hand precise positioning back to the underlying controller.
            if np.linalg.norm(self.goal[agent, :2] - pos) < 0.5:
                return self.goal[agent, :2]
            fallback = np.flatnonzero(free & (np.arange(len(free)) != start_index))
            centers = self.center(self.origin[agent], fallback)
            dist = np.linalg.norm(centers - pos, axis=1)
            nearby = np.flatnonzero((dist > 0.32) & (dist < 0.85))
            if not len(nearby):
                return pos
            preference = gap.ravel()[fallback[nearby]] - 0.5 * visited.ravel()[fallback[nearby]]
            return centers[nearby[preference.argmax()]]
        candidates = self.center(self.origin[agent], np.asarray(path[1:]))
        direction = candidates - pos
        sample = pos + direction[:, None] * np.linspace(0.12, 1.0, 16)[None, :, None]
        sample_grid = (
            np.floor((sample - self.origin[agent]) / RESOLUTION).astype(int).clip(0, SIZE - 1)
        )
        gap_along = gap[sample_grid[..., 0], sample_grid[..., 1]].min(axis=1)
        length_from_here = np.linalg.norm(direction, axis=1)
        cuts = np.flatnonzero(
            (gap_along >= min(0.14, gap[tuple(current)])) & (length_from_here < 1.45)
        )
        if len(cuts):
            dest = candidates[cuts[-1]]
        else:
            dest = candidates[0]
        if path[-1] == goal_index and np.linalg.norm(self.goal[agent, :2] - dest) < 0.25:
            dest = self.goal[agent, :2]
        return dest
