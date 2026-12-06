"""Tests for scripts/imu_check.py: the logic is pure (arrays in, verdicts out), so it is tested on synthetic accelerometer data."""
import importlib.util
import os
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("imu_check", os.path.join(HERE, "..", "scripts", "imu_check.py"))
ic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ic)

G = ic.G
GOOD_CAL = {"CAL_ACC0_XOFF": 0.1, "CAL_ACC0_YOFF": -0.15, "CAL_ACC0_ZOFF": -0.5, "CAL_ACC0_XSCALE": 1.0, "CAL_ACC0_YSCALE": 1.004, "CAL_ACC0_ZSCALE": 0.978}


def levels(verdicts):
    return {topic: lvl for lvl, topic, _ in verdicts}


def synthetic(segments, rate=50, noise=0.01, seed=1):
    """segments: [(seconds, xyz)] -> (t, acc). 'move' segments get a wild signal."""
    rng = np.random.default_rng(seed)
    t, acc, t0 = [], [], 100.0
    for sec, xyz in segments:
        n = int(sec * rate)
        ts = t0 + np.arange(n) / rate
        if xyz is None:
            a = rng.normal(0, 4.0, (n, 3))
        else:
            a = np.asarray(xyz) + rng.normal(0, noise, (n, 3))
        t.append(ts)
        acc.append(a)
        t0 += sec
    return np.concatenate(t), np.concatenate(acc)


class Rest(unittest.TestCase):
    def test_the_longest_still_stretch_is_found_and_averaged(self):
        t, acc = synthetic([(10, None), (30, (0.2, 0.3, -9.8)), (5, None), (12, (5, 5, -6)), (4, None)])
        a, b, mean = ic.longest_rest(ic.still_bins(t, acc))
        self.assertAlmostEqual(mean[2], -9.8, delta=0.02)
        self.assertGreaterEqual(b - a, 25)

    def test_a_log_where_the_drone_is_never_still_has_no_rest(self):
        t, acc = synthetic([(40, None)])
        self.assertIsNone(ic.longest_rest(ic.still_bins(t, acc)))

    def test_a_drone_that_is_still_for_less_than_twenty_seconds_has_no_rest(self):
        t, acc = synthetic([(8, None), (12, (0, 0, -9.8)), (8, None)])
        self.assertIsNone(ic.longest_rest(ic.still_bins(t, acc)))

    def test_a_height_that_climbs_while_parked_is_a_drift(self):
        t = np.arange(0, 60, 0.1)
        self.assertAlmostEqual(ic.height_drift(t, -0.05 * t, 0, 60), 3.0, places=2)         # z is NED: -0.05 m/s = 3 m/min up
        self.assertAlmostEqual(ic.height_drift(t, np.zeros_like(t), 0, 60), 0.0, places=3)
        self.assertIsNone(ic.height_drift(t, -0.05 * t, 0, 10))                              # too short to say


class Verdicts(unittest.TestCase):
    def test_a_good_drone_passes_everything(self):
        v = ic.judge(np.array([0.2, 0.4, -9.79]), [0.01, -0.02, 0.03], 0.4, GOOD_CAL, drift=0.1)
        self.assertEqual(set(levels(v).values()), {ic.OK})

    def test_the_morning_of_2026_12_06_fails_on_gravity_and_on_the_z_bias(self):
        v = levels(ic.judge(np.array([0.1, 0.3, -10.15]), [0.02, 0.015, -0.365], 0.4, GOOD_CAL, drift=0.3))
        self.assertEqual(v["gravity"], ic.FAIL)
        self.assertEqual(v["EKF bias"], ic.FAIL)

    def test_a_bias_pinned_at_the_limit_is_said_to_be_pinned(self):
        msg = [m for lvl, t, m in ic.judge(np.array([0, 0, -10.5]), [0, -0.136, -0.40], 0.4, GOOD_CAL) if t == "EKF bias"][0]
        self.assertIn("pinned at EKF2_ABL_LIM", msg)

    def test_a_gravity_error_is_a_warning_before_it_is_a_failure(self):
        self.assertEqual(levels(ic.judge(np.array([0, 0, -9.807 - 0.2]), [0, 0, 0], 0.4, GOOD_CAL))["gravity"], ic.WARN)
        self.assertEqual(levels(ic.judge(np.array([0, 0, -9.807 - 0.5]), [0, 0, 0], 0.4, GOOD_CAL))["gravity"], ic.FAIL)

    def test_xy_bias_with_a_good_z_means_the_drone_was_moved_after_boot(self):
        v = ic.judge(np.array([0, 0, -9.8]), [-0.20, 0.32, -0.01], 0.4, GOOD_CAL)
        self.assertIn("handling", levels(v))
        self.assertIn("do not touch it for 2 minutes", [m for _, t, m in v if t == "handling"][0])
        self.assertNotIn("handling", levels(ic.judge(np.array([0, 0, -9.8]), [0, 0, -0.365], 0.4, GOOD_CAL)))

    def test_a_calibration_with_scales_of_one_point_oh_eight_is_flagged(self):
        cal = dict(GOOD_CAL, CAL_ACC0_XSCALE=1.071, CAL_ACC0_YSCALE=1.082, CAL_ACC0_ZSCALE=1.051)
        msg = [m for lvl, t, m in ic.judge(np.array([0, 0, -9.8]), [0, 0, 0], 0.4, cal) if t == "CAL_ACC0"][0]
        self.assertIn("Yscale 1.082", msg)

    def test_a_parked_drone_whose_height_climbs_is_flagged(self):
        self.assertEqual(levels(ic.judge(np.array([0, 0, -9.8]), [0, 0, 0], 0.4, GOOD_CAL, drift=5.8))["height"], ic.WARN)

    def test_missing_calibration_parameters_are_not_a_crash(self):
        self.assertNotIn("CAL_ACC0", levels(ic.judge(np.array([0, 0, -9.8]), [0, 0, 0], 0.4, {})))


def six_sides(b0, s0, tilt=0.1, noise=0.01, extra=True, flat_again=(0.05, 0.1, -1)):
    """The still data a sensor with offset b0 and scale s0 gives in the six sides (a little tilted), two more tilted poses and flat again: p = b0 + g/s0 * u."""
    dirs = [(1, tilt, 0.2), (-1, 0, -0.2), (0.1, 1, 0.2), (0, -1, 0.2), (0.1, 0.1, 1), (0.05, 0.12, -1)]
    if extra:
        dirs += [(0.7, 0.7, -0.3), (-0.6, 0.5, 0.6)]
    dirs += [flat_again]
    segs = []
    for u in dirs:
        u = np.array(u, float) / np.linalg.norm(u)
        segs += [(3, None), (8, tuple(b0 + G / s0 * u))]
    return synthetic(segs, noise=noise)


class Fit(unittest.TestCase):
    B0, S0 = np.array([0.1, -0.15, -0.5]), np.array([0.99, 1.01, 0.97])

    def poses(self, **kw):
        return ic.segment_poses(*six_sides(self.B0, self.S0, **kw))

    def test_the_poses_are_found_in_a_log_with_motion_between_them(self):
        self.assertEqual(len(self.poses()), 9)
        self.assertEqual(len(ic.distinct(self.poses())[0]), 8)                      # the repeated flat pose is one orientation

    def test_the_fit_recovers_a_known_offset_and_scale(self):
        means, _ = ic.distinct(self.poses())
        b, s, rms = ic.fit_poses(means)
        np.testing.assert_allclose(b, self.B0, atol=0.02)
        np.testing.assert_allclose(s, self.S0, atol=0.01)
        self.assertLess(rms, 0.02)
        self.assertEqual(ic.pose_problems(self.poses()), [])

    def test_a_pose_that_was_not_still_is_caught_by_the_poses_that_were_left_out(self):
        means, _ = ic.distinct(self.poses())
        self.assertLess(ic.held_out_error(means), 0.02)                             # every pose is predicted by the others
        means[3] = means[3] * 0.9                                                   # one side measured while the drone was being moved
        self.assertGreater(ic.held_out_error(means), 0.3)

    def test_six_sides_alone_are_not_enough_because_nothing_would_catch_a_bad_one(self):
        problems = ic.pose_problems(self.poses(extra=False))
        self.assertTrue(any("distinct orientations" in p and "need 8" in p for p in problems))

    def test_the_missing_sides_are_named(self):
        poses = self.poses()
        self.assertEqual(ic.missing_sides(poses), [])
        self.assertEqual(ic.missing_sides(poses[[0, 1, 2, 3, 6, 7, 8]]), ["z+"])    # no upside-down pose

    def test_a_flat_pose_placed_a_degree_differently_is_not_a_problem(self):
        self.assertEqual(ic.pose_problems(self.poses(flat_again=(0.07, 0.12, -1))), [])      # the vector moves a little, its magnitude does not

    def test_a_flat_pose_that_reads_differently_the_second_time_is_a_problem(self):
        t, acc = six_sides(self.B0, self.S0)
        t2, acc2 = six_sides(self.B0, self.S0)
        poses = ic.segment_poses(t, acc)
        poses[-1] = poses[-1] * 1.04                                                # 4 % more: not the same pose
        self.assertTrue(any("differently between two placements" in p for p in ic.pose_problems(poses)))

    def test_the_new_calibration_combines_with_the_one_the_log_was_recorded_with(self):
        """Data in the log are (raw - off) * scale. A delta/factor measured on them gives off' = off + delta/scale, scale' = scale * factor."""
        cal = {"CAL_ACC0_XOFF": 0.4, "CAL_ACC0_YOFF": -0.5, "CAL_ACC0_ZOFF": -0.2, "CAL_ACC0_XSCALE": 1.0, "CAL_ACC0_YSCALE": 1.0, "CAL_ACC0_ZSCALE": 0.98}
        off, sc = ic.combine(cal, np.array([-0.3, 0.4, -0.3]), np.array([1.0, 1.0, 1.0]))
        np.testing.assert_allclose(off, [0.1, -0.1, -0.2 - 0.3 / 0.98])
        raw = np.array([1.0, 2.0, -9.0])
        np.testing.assert_allclose((raw - off) * sc, ((raw - [0.4, -0.5, -0.2]) * [1, 1, 0.98] - [-0.3, 0.4, -0.3]) * 1.0)


if __name__ == "__main__":
    unittest.main()
