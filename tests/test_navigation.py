import math
import unittest

from drone_ai.navigation import Pose, bypass_waypoint, decide, normalize_angle, plan_bypass


class NavigationTests(unittest.TestCase):
    def test_normalize_angle_wraps_into_half_open_interval(self):
        for degrees, expected in [
            (-541, 179), (-180, -180), (0, 0), (179, 179),
            (180, -180), (181, -179), (540, -180), (720, 0),
        ]:
            with self.subTest(degrees=degrees):
                self.assertEqual(normalize_angle(degrees), expected)

    def test_target_distance_is_relative_to_pose(self):
        pose = Pose(1, -2, (0, 0, 0, 1))
        _, _, remaining = decide((6, 6, 6), pose, (4, 2))
        self.assertEqual(remaining, 5.0)

    def test_arrival_at_threshold_precedes_invalid_depth(self):
        pose = Pose(0, 0, (0, 0, 0, 1))
        self.assertEqual(
            decide((math.nan, 6, 6), pose, (0.6, 0)),
            ("ARRIVED", 0, 0.6),
        )

    def test_bypass_prefers_left_on_tie_and_uses_wider_right(self):
        pose = Pose(2, 3, (0, 0, 0, 1))
        offset = 5 / math.sqrt(2)
        for distances, expected_y in [((6, 1, 6), 3 - offset), ((6, 1, 7), 3 + offset)]:
            with self.subTest(distances=distances):
                x, y = plan_bypass(distances, pose)
                self.assertAlmostEqual(x, 2 + offset)
                self.assertAlmostEqual(y, expected_y)

    def test_bypass_offsets_from_current_heading(self):
        pose = Pose(2, 3, (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)))
        x, y = plan_bypass((7, 1, 6), pose)
        offset = 5 / math.sqrt(2)
        self.assertAlmostEqual(x, 2 + offset)
        self.assertAlmostEqual(y, 3 + offset)

    def test_bypass_requires_one_side_above_safe_distance(self):
        self.assertIsNone(plan_bypass((5, 1, 4), Pose(0, 0, (0, 0, 0, 1))))

    def test_scanned_bypass_projects_forward_along_scan_heading(self):
        x, y = bypass_waypoint(Pose(2, 3, (0, 0, 0, 1)), -math.pi / 2)
        self.assertAlmostEqual(x, 2)
        self.assertAlmostEqual(y, -2)
