"""Run with python -m unittest -v. No network, GUI, or test framework required."""
import unittest

import numpy as np

from apex import (DT, WHEELBASE, BEAMS, HALF_WIDTH, RADIUS, RANGE, Planner, MODES,
                  bicycle, commands, lidar, course, predict, simulate, truth_gap)


class Physics(unittest.TestCase):
    def test_quarter_turn(self):
        x, y, yaw = bicycle((0, 0, 0, 0), 1, np.arctan(WHEELBASE), np.array([np.pi/2]))
        np.testing.assert_allclose([x[0], y[0], yaw[0]], [1, 1, np.pi/2])

    def test_straight_and_mirror(self):
        t = np.linspace(0, 1, 20)
        state = (0, 0, 0, 3)
        x, y, _ = bicycle(state, 3, 0, t)
        np.testing.assert_allclose(x, 3*t)
        np.testing.assert_allclose(y, 0)
        left = bicycle(state, 3, 0.2, t)
        right = bicycle(state, 3, -0.2, t)
        np.testing.assert_allclose(left[0], right[0])
        np.testing.assert_allclose(left[1], -right[1])

    def test_nearest_hit_and_walls(self):
        scan, mask = lidar((0, 0, 0, 3), np.array([[4, 0, 1], [2, 0, 0.5]]),
                           np.random.default_rng(1), 0)
        self.assertEqual(len(scan), 31)
        np.testing.assert_allclose(scan[[0, 15, 30]], [HALF_WIDTH, 1.5, HALF_WIDTH])
        self.assertTrue(mask[15])

    def test_clear_sky_and_behind(self):
        scan, mask = lidar((0, 0, 0, 3), np.array([[-2, 0, 0.5]]),
                           np.random.default_rng(5), 0)
        self.assertFalse(mask[15])
        self.assertEqual(scan[15], RANGE)

    def test_footprint(self):
        drums = np.array([[0., 0., 0.5]])
        for x, expected in [(0.5, -RADIUS), (0.75, 0.), (1., RADIUS)]:
            self.assertAlmostEqual(truth_gap(np.array([x]), np.array([0.]), drums), expected)


class Control(unittest.TestCase):
    def test_unique_candidates_even_at_speed_limits(self):
        for mode in MODES:
            for v in [1.8, 3., 4.8]:
                speeds, angles = commands(mode, v)
                self.assertEqual(len(set(zip(speeds, angles))), 63)
                self.assertLessEqual(max(abs(angles)), 0.31)
                if mode == "adaptive":
                    self.assertGreaterEqual(speeds.min(), max(1.8, v-5*DT))
                    self.assertLessEqual(speeds.max(), min(4.8, v+3*DT))

    def test_rollout_matches_first_executed_step(self):
        state = (1., -0.2, 0.13, 3.)
        for mode in MODES:
            v, a = commands(mode, state[3])
            for predicted, actual in zip(predict(state, v, a), bicycle(state, v, a, np.array([DT]))):
                np.testing.assert_allclose(predicted[:, 0], actual[:, 0])

    def test_centered_clear_lane(self):
        v, a, best, costs = Planner('adaptive').choose(
            (0., 0., 0., 3.), np.full(len(BEAMS), RANGE), np.zeros(len(BEAMS), bool))
        self.assertAlmostEqual(a, 0.)
        self.assertGreater(v, 3.)
        self.assertEqual(best, costs.argmin())

    def test_recording_is_deterministic(self):
        a = simulate(13, 'adaptive', True)
        self.assertEqual(a, simulate(13, 'adaptive', True))
        self.assertEqual(a['frames'][0]['ranges'], simulate(13, 'fixed', True)['frames'][0]['ranges'])
        self.assertFalse(np.array_equal(course(13), course(14)))

    def test_adaptive_brakes_and_accelerates(self):
        speeds = np.array([f["speed"] for f in simulate(13, "adaptive", True)["frames"]])
        self.assertLess(np.diff(speeds).min(), -0.3)
        self.assertGreater(np.diff(speeds).max(), 0.2)
        self.assertLessEqual(speeds.max(), 4.8)
        self.assertGreaterEqual(speeds.min(), 1.8)

    def test_regression(self):
        for mode in MODES:
            for seed in (7, 8, 13, 36):
                with self.subTest(mode=mode, seed=seed):
                    run = simulate(seed, mode)
                    self.assertEqual(run['status'], 'finished')
                    self.assertGreater(run['min_gap'], 0)
                    self.assertGreaterEqual(run['distance'], 40)


if __name__ == '__main__':
    unittest.main()
