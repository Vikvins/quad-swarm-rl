"""Fast regression checks. Run from the checkout root with python -m unittest guard.test_control."""

import unittest
import numpy as np
from .control import FlightLayer, Peers, candidates, clearance, path, simulated_peers


class FlightTests(unittest.TestCase):
    def setUp(self):
        self.start = np.array([[0.0, 0.0, 1.0]])
        self.goals = np.array([[2.0, 0.0, 1.0]])
        phi = np.arange(60) * np.pi / 30.0
        self.rays = np.stack([np.cos(phi), np.sin(phi)], axis=-1)[None]
        self.ranges = np.full((1, 60), 3.2)
        self.reached = np.array([False])
        self.layer = FlightLayer(self.start, self.goals, collision_threshold=0.09192388155425119)

    def test_motion_bank(self):
        options = candidates(self.goals, self.start)
        self.assertEqual(options.shape, (1, 13, 3))
        self.assertEqual(path(self.start, self.start, options).shape, (1, 13, 7, 3))
        np.testing.assert_array_equal(options[:, 0], self.goals)

    def test_segment_interior(self):
        # The two endpoints are 0.5 m away, but the segment passes within 2 mm.
        points = np.array([[[0.5, 0.002]]])
        predicted = np.array([[[[1.0, 0.0, 1.0]]]])
        self.assertAlmostEqual(clearance(points, self.start, predicted)[0, 0], 0.002)

    def test_scan_required(self):
        with self.assertRaises(RuntimeError):
            self.layer.waypoint(self.start)
        with self.assertRaises(ValueError):
            self.layer.observe(self.start, self.rays, self.ranges[:, :59], self.reached)

    def test_new_clear_observations(self):
        blocked = self.ranges.copy()
        blocked[0, 0] = 0.94
        self.layer.observe(self.start, self.rays, blocked, self.reached)
        self.assertTrue((self.layer.route.evidence >= 2).any())
        for _ in range(6):
            self.layer.observe(self.start, self.rays, self.ranges, self.reached)
        self.assertFalse((self.layer.route.evidence >= 2).any())

    def test_local_observer(self):
        self.layer.observe(self.start, self.rays, self.ranges, self.reached)
        pos = np.vstack((self.start, [0.65, 0.0, 1.0]))
        vel = np.zeros_like(pos)
        sensed = simulated_peers(pos, vel)
        one = Peers(pos[None, 1:], vel[None, 1:], np.array([[True]]))
        batch = FlightLayer(
            pos, np.vstack((self.goals, [0.65, 1.0, 1.0])), collision_threshold=self.layer.threshold
        )
        batch.observe(
            pos,
            np.repeat(self.rays, 2, axis=0),
            np.repeat(self.ranges, 2, axis=0),
            np.zeros(2, dtype=bool),
        )
        actor = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        vertical = np.array([[1.0, 9.0], [1.0, 9.0]])
        command = batch.choose(pos, vel, actor, np.zeros(2, dtype=bool), sensed, vertical)
        solo = self.layer.choose(self.start, vel[:1], actor[:1], self.reached, one, vertical[:1])
        np.testing.assert_array_equal(command[0], solo[0])

    def test_terminal_braking(self):
        layer = FlightLayer(self.start, np.array([[0.2, 0.0, 1.0]]), collision_threshold=0.09)
        layer.observe(self.start, self.rays, self.ranges, self.reached)
        vel = np.zeros_like(self.start)
        empty = Peers(np.empty((1, 0, 3)), np.empty((1, 0, 3)), np.empty((1, 0), dtype=bool))
        command = layer.choose(
            self.start,
            vel,
            np.array([[1.0, 0.0, 0.0]]),
            self.reached,
            empty,
            np.array([[1.0, 9.0]]),
        )
        np.testing.assert_allclose(command, [[0.33, 0.0, 0.0]])
