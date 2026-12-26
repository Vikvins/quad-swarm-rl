"""Guard and Filter share a velocity interface and a fixed candidate bank."""

from dataclasses import dataclass
import numpy as np
from numba import njit
from .routing import GuardRoute, FilterRoute, BEAMS, MAX_RANGE

TIMES = np.linspace(0.12, 0.9, 7, dtype=np.float32)
DRIFT = 0.2 * (1.0 - np.exp(-TIMES / 0.2))
FOLLOW = TIMES - DRIFT


def candidates(actor, ref):
    out = [
        actor,
        0.66 * actor,
        0.33 * actor,
        np.zeros_like(actor),
        0.5 * (actor + ref),
        ref,
        0.6 * ref,
    ]
    for angle in (0.48, -0.48, 0.95, -0.95):
        turn = ref.copy()
        c, s = np.cos(angle), np.sin(angle)
        turn[:, 0] = c * ref[:, 0] - s * ref[:, 1]
        turn[:, 1] = s * ref[:, 0] + c * ref[:, 1]
        out.append(turn)
    for sign in (-1.0, 1.0):
        evade = 0.6 * ref
        evade[:, 2] = np.clip(evade[:, 2] + sign * 0.42, -0.65, 0.65)
        out.append(evade)
    return np.stack(out, axis=1)


def path(pos, vel, options):
    return (
        pos[:, None, None]
        + vel[:, None, None] * DRIFT[None, None, :, None]
        + options[:, :, None] * FOLLOW[None, None, :, None]
    )


def separation(options_path, neighbor_path, valid):
    diff = options_path[:, :, None] - neighbor_path[:, None]
    dist_sq = np.einsum("nkjti,nkjti->nkjt", diff, diff)
    dist_sq = np.where(valid[:, None, :, None], dist_sq, 9.0)
    return np.sqrt(dist_sq.min(axis=2, initial=9.0))


def risk(gap, limit):
    return np.maximum(limit - gap, 0.0) / np.maximum(limit, 0.02)


@njit(cache=True)
def clearance(hits, pos, paths):
    n, m, t, _ = paths.shape
    result = np.ones((n, m)) * 9.0
    for i in range(n):
        for c in range(m):
            x, y = pos[i, 0], pos[i, 1]
            bound = 9.0
            for k in range(t):
                a, b = paths[i, c, k, 0], paths[i, c, k, 1]
                dx = a - x
                dy = b - y
                den = max(dx * dx + dy * dy, 1.0e-15)
                for j in range(hits.shape[1]):
                    px = hits[i, j, 0] - x
                    py = hits[i, j, 1] - y
                    if abs(px) > abs(dx) + bound or abs(py) > abs(dy) + bound:
                        continue
                    f = min(1.0, max(0.0, (dx * px + dy * py) / den))
                    d = (px - f * dx) ** 2 + (py - f * dy) ** 2
                    if d < bound * bound:
                        bound = np.sqrt(d)
                x, y = a, b
            result[i, c] = bound
    return result


@dataclass(frozen=True)
class Peers:
    """Per-observer peer states in world coordinates, padded with visible=False."""

    position: np.ndarray
    velocity: np.ndarray
    visible: np.ndarray


def simulated_peers(pos, vel):
    """Simulation sensor model. The selector later limits visibility by range and count."""
    n = len(pos)
    shape = (n, n, 3)
    return Peers(np.broadcast_to(pos, shape), np.broadcast_to(vel, shape), ~np.eye(n, dtype=bool))


class FlightLayer:
    """Create a fresh instance per episode. Rows represent independent drones."""

    def __init__(self, start, goals, *, collision_threshold, mode="guard"):
        if mode not in ("guard", "filter"):
            raise ValueError("mode must be guard or filter")
        start = np.asarray(start, dtype=float)
        goals = np.asarray(goals, dtype=float)
        if start.ndim != 2 or start.shape[1] != 3 or start.shape != goals.shape or not len(start):
            raise ValueError("Expected matching (N, 3) start and goal coordinates")
        if not np.isfinite(collision_threshold) or collision_threshold <= 0:
            raise ValueError("Expected a positive peer contact distance in metres")
        self.guard = mode == "guard"
        self.route = (GuardRoute if self.guard else FilterRoute)(start, goals)
        self.threshold = collision_threshold
        self.returns = None
        self.selected = None

    def observe(self, pos, rays, ranges, reached):
        """Integrate a scan at the observation pose. Store endpoints until the next scan."""
        n = len(self.route.goal)
        if (
            pos.shape != (n, 3)
            or rays.shape != (n, BEAMS, 2)
            or ranges.shape != (n, BEAMS)
            or reached.shape != (n,)
        ):
            raise ValueError("Invalid batch or scan shape")
        if not np.all(np.isfinite(ranges)) or np.any(ranges < 0) or np.any(ranges > MAX_RANGE):
            raise ValueError("Ranges must be finite and within the sensor span")
        self.route.observe(pos, rays, ranges, reached)
        hits = pos[:, None, :2] + rays * ranges[:, :, None]
        self.returns = np.where((ranges < MAX_RANGE - 0.055)[:, :, None], hits, 1e6)

    def waypoint(self, pos):
        if self.returns is None:
            raise RuntimeError("Call observe before the first control step")
        return self.route.target(pos, self.route.goal)

    def _approach(self, pos, reached, actor, reference):
        delta = self.route.goal - pos
        samples = pos[:, None, :2] + np.linspace(0.0, 1.0, 7)[None, :, None] * delta[:, None, :2]
        unblocked = self.route.clearance(samples).min(axis=1) >= 0.13
        nearby = (np.linalg.norm(delta[:, :2], axis=1) < 1.1) & (np.abs(delta[:, 2]) < 1.15)
        approach = nearby & unblocked & ~reached
        braking = 1.65 * delta
        speed = np.linalg.norm(braking, axis=1)
        braking *= np.minimum(1.0, 0.70 / np.maximum(speed, 0.001))[:, None]
        return np.where(approach[:, None], braking, actor), np.where(
            approach[:, None], braking, reference
        )

    def choose(self, pos, vel, actor, reached, peers, vertical_ranges):
        """Return selected XYZ velocities. The caller handles holding after arrival."""
        n = len(self.route.goal)
        if (
            pos.shape != (n, 3)
            or vel.shape != pos.shape
            or actor.shape != pos.shape
            or reached.shape != (n,)
            or vertical_ranges.shape != (n, 2)
        ):
            raise ValueError("Inconsistent command batch")
        if (
            peers.position.ndim != 3
            or peers.position.shape[::2] != (n, 3)
            or peers.position.shape != peers.velocity.shape
            or peers.visible.shape != peers.position.shape[:2]
        ):
            raise ValueError("Expected (N,K,3) peer states and (N,K) visibility")
        reference = self.route.velocity(pos, self.route.goal, self.waypoint(pos))
        if self.guard:
            actor, reference = self._approach(pos, reached, actor, reference)
        count = n
        progress_dir = reference / np.maximum(
            np.linalg.norm(reference, axis=-1, keepdims=True), 1.0e-5
        )
        options = candidates(actor, reference).astype(np.float32)
        options[:, 1:] *= np.minimum(
            1.0, 1.5 / np.maximum(np.linalg.norm(options[:, 1:], axis=-1, keepdims=True), 1.0e-5)
        )

        neighbor_position, neighbor_velocity = peers.position, peers.velocity
        distances = np.where(
            peers.visible, np.linalg.norm(neighbor_position - pos[:, None], axis=-1), np.inf
        )
        ids = np.argsort(distances, axis=-1, kind="stable")[:, :8]
        rows = np.arange(count)[:, None]
        first = distances[rows, ids]
        valid = first <= 2.5
        nearest = np.where(valid, first, 3.0).min(axis=-1, initial=3.0)[:, None]
        seen_position = neighbor_position[rows, ids]
        seen_velocity = neighbor_velocity[rows, ids]
        options_path = path(pos, vel, options)
        neighbor = (
            seen_position[:, :, None] + seen_velocity[:, :, None] * TIMES[None, None, :, None]
        )
        peer_gap = separation(options_path, neighbor, valid)

        start_wall = self.route.clearance(pos[:, :2])[:, None]
        scan_wall = self.route.clearance(options_path[..., :2])

        elevation = options_path[..., 2] - pos[:, None, None, 2]
        down, up = vertical_ranges.T
        vertical = np.minimum(down[:, None, None] + elevation, up[:, None, None] - elevation)
        scan_wall = np.minimum(scan_wall, vertical)
        progress = ((options_path[:, :, -1] - pos[:, None]) * progress_dir[:, None]).sum(axis=-1)
        change = np.linalg.norm(options - actor[:, None], axis=-1)
        hard_limit = np.maximum(np.minimum(nearest - 0.006, self.threshold), 0.02)
        soft_limit = np.maximum(np.minimum(nearest - 0.006, self.threshold * 2.2), 0.03)
        wall_limit = np.maximum(np.minimum(start_wall - 0.006, 0.12), 0.02)

        peer_min = peer_gap.min(axis=-1)
        wall_min = scan_wall.min(axis=-1)
        hard_peer = risk(peer_min, hard_limit)
        soft_peer = risk(peer_min, soft_limit)
        wall_risk = risk(wall_min, wall_limit)
        base_preference = np.zeros_like(progress)
        base_preference[:, 0] = 0.16
        nominal_score = (
            2.8 * progress
            - 0.22 * change
            - 3.0 * soft_peer
            - 12.0 * hard_peer
            - 9.0 * wall_risk
            + base_preference
        )

        # Preserve the policy proposal when both clearance and progress suffice.
        selected = nominal_score.argmax(axis=1)
        keep = (
            (wall_min[:, 0] > 0.14)
            & (peer_min[:, 0] > soft_limit[:, 0])
            & ((progress[:, 0] > 0.16) | (np.linalg.norm(reference, axis=-1) < 0.18))
        )
        selected = np.where(keep | reached, 0, selected)

        if self.guard:
            # Inspect every segment, including the one from the current pose.
            j = np.arange(len(pos))
            raw = clearance(self.returns, pos, options_path)
            joint = np.minimum(wall_min, raw)
            eligible = (peer_min >= np.minimum(soft_limit, peer_min[j, selected, None])) & (
                wall_min >= np.minimum(wall_limit, wall_min[j, selected, None])
            )
            score = nominal_score - 9.0 * (risk(joint, wall_limit) - wall_risk)
            alt = np.where(eligible, score, -np.inf).argmax(1)
            switch = (
                (~reached)
                & (raw[j, selected] < np.minimum(wall_limit[:, 0], wall_min[j, selected]))
                & (joint[j, alt] > joint[j, selected] + 1.0e-6)
            )
            selected = np.where(switch, alt, selected)

        self.selected = selected
        return options[np.arange(count), selected].astype(float)
