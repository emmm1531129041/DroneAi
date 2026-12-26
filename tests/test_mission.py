import io
import math
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, call

from drone_ai.mission import run_mission
from drone_ai.navigation import Pose


def pose_at(x=0, y=0, yaw=0):
    half_yaw = math.radians(yaw) / 2
    return Pose(x, y, (0, 0, math.sin(half_yaw), math.cos(half_yaw)))


class MissionTests(unittest.TestCase):
    def run_scenario(self, poses, distances, *, collisions=None, exit_monitor=False, **mission_options):
        flight = Mock()
        flight.has_collided.return_value = False
        flight.has_collided.side_effect = collisions
        flight.read_pose.side_effect = poses
        perceive = Mock(side_effect=[(sample, None) for sample in distances])
        monitor = Mock(return_value=exit_monitor)
        output = io.StringIO()
        with redirect_stdout(output):
            mission = run_mission(flight, perceive, monitor, **mission_options)
        actions = [entry.args[2] for entry in monitor.call_args_list]
        return flight, actions, output.getvalue(), mission

    def test_direct_bypass_then_resume_and_arrive(self):
        offset = 5 / math.sqrt(2)
        flight, actions, output, mission = self.run_scenario(
            [pose_at(), pose_at(offset, -offset), pose_at(10, 0)],
            [(8, 2, 6), (6, 6, 6), (6, 6, 6)],
        )
        self.assertEqual(actions, ["BLOCKED", "ARRIVED", "ARRIVED"])
        flight.hover.assert_called_once_with()
        flight.turn_for_scan.assert_not_called()
        self.assertIn("状态: BYPASS", output)
        self.assertIn("到达绕行点，恢复目标导航", output)
        self.assertIn("成功到达最终目标", output)
        self.assertTrue(mission.completed)

    def test_blocked_navigation_scans_from_post_hover_yaw_then_bypasses(self):
        flight, actions, output, _ = self.run_scenario(
            [pose_at(), pose_at(yaw=30), pose_at(yaw=30), pose_at(), pose_at(5), pose_at(10)],
            [(4, 2, 4), (4, 8, 4), (4, 8, 4), (6, 6, 6), (6, 6, 6)],
        )
        self.assertEqual(actions, ["BLOCKED", "SCAN", "SCAN", "ARRIVED", "ARRIVED"])
        self.assertEqual(flight.mock_calls[2:4], [call.hover(), call.read_pose()])
        flight.turn_for_scan.assert_called_once_with(0.0)
        flight.execute.assert_not_called()
        self.assertIn("扫描成功，生成绕行点: (5.0, 0.0)", output)
        self.assertIn("成功到达最终目标", output)

    def test_scan_stops_when_turn_misses_target(self):
        flight, actions, output, _ = self.run_scenario(
            [pose_at()] * 4,
            [(4, 2, 4), (4, 2, 4), (4, 8, 4)],
        )
        self.assertEqual(actions, ["BLOCKED", "SCAN", "SCAN"])
        flight.turn_for_scan.assert_called_once_with(-30.0)
        self.assertIn("未达到预定扫描角度，终止任务", output)

    def test_scan_checks_last_heading_and_stops_after_twelve_turns(self):
        flight, _, output, _ = self.run_scenario(
            [pose_at()] * 3 + [pose_at(yaw=-30 * step) for step in range(1, 13)],
            [(4, 2, 4)] * 14,
        )
        self.assertEqual(
            flight.turn_for_scan.call_args_list,
            [call(yaw) for yaw in [-30, -60, -90, -120, -150, -180, 150, 120, 90, 60, 30, 0]],
        )
        self.assertIn("SCAN 12", output)
        self.assertIn("扫描失败，终止任务", output)

    def test_switches_waypoints_in_order_with_distinct_default_tolerances(self):
        flight, actions, output, mission = self.run_scenario(
            [pose_at(1.65), pose_at(1.85), pose_at(4.85), pose_at(9.5)],
            [(8, 8, 8)] * 4,
            waypoints=[(2, 0), (5, 0), (10, 0)],
        )
        self.assertEqual(actions, ["FORWARD", "ARRIVED", "ARRIVED", "ARRIVED"])
        flight.execute.assert_called_once()
        self.assertAlmostEqual(flight.execute.call_args.args[2], 0.35)
        self.assertLess(output.index("到达航点 1/3"), output.index("到达航点 2/3"))
        self.assertEqual(mission.waypoint_index, 3)
        self.assertTrue(mission.completed)
        self.assertIsNone(mission.active_target)

    def test_each_arrival_tolerance_can_be_overridden(self):
        flight, actions, _, mission = self.run_scenario(
            [pose_at(1.65), pose_at(3.8), pose_at(3.95)],
            [(8, 8, 8)] * 3,
            waypoints=[(2, 0), (4, 0)],
            intermediate_arrival_distance=0.4,
            final_arrival_distance=0.1,
        )
        self.assertEqual(actions, ["ARRIVED", "FORWARD", "ARRIVED"])
        flight.execute.assert_called_once()
        self.assertTrue(mission.completed)

    def test_direct_bypass_resumes_current_waypoint_before_advancing(self):
        offset = 5 / math.sqrt(2)
        flight, actions, output, mission = self.run_scenario(
            [pose_at(2), pose_at(2), pose_at(2 + offset + 0.3, -offset), pose_at(7), pose_at(10)],
            [(8, 8, 8), (8, 2, 6), (8, 8, 8), (8, 8, 8), (8, 8, 8)],
            waypoints=[(2, 0), (7, 0), (10, 0)],
        )
        self.assertEqual(actions, ["ARRIVED", "BLOCKED", "ARRIVED", "ARRIVED", "ARRIVED"])
        self.assertLess(output.index("到达绕行点"), output.index("到达航点 2/3"))
        flight.hover.assert_called_once_with()
        flight.execute.assert_not_called()
        self.assertEqual(mission.waypoint_index, 3)

    def test_scan_bypass_resumes_the_pending_waypoint(self):
        flight, actions, output, mission = self.run_scenario(
            [pose_at(), pose_at(yaw=30), pose_at(yaw=30), pose_at(), pose_at(5), pose_at(7), pose_at(10)],
            [(4, 2, 4), (4, 8, 4), (4, 8, 4), (8, 8, 8), (8, 8, 8), (8, 8, 8)],
            waypoints=[(7, 0), (10, 0)],
        )
        self.assertEqual(actions, ["BLOCKED", "SCAN", "SCAN", "ARRIVED", "ARRIVED", "ARRIVED"])
        flight.turn_for_scan.assert_called_once_with(0.0)
        self.assertLess(output.index("到达绕行点"), output.index("到达航点 1/2"))
        self.assertTrue(mission.completed)

    def test_collision_after_motion_preserves_progress(self):
        flight, actions, output, mission = self.run_scenario(
            [pose_at(2), pose_at(2)],
            [(8, 8, 8)] * 2,
            collisions=[False, False, True],
            waypoints=[(2, 0), (4, 0)],
        )
        self.assertEqual(actions, ["ARRIVED", "FORWARD"])
        flight.execute.assert_called_once()
        self.assertIn("检测到碰撞，终止任务", output)
        self.assertNotIn("成功到达最终目标", output)
        self.assertEqual(mission.waypoint_index, 1)
        self.assertEqual(mission.active_target, (4, 0))
        self.assertFalse(mission.completed)

    def test_invalid_depth_aborts_during_bypass_without_advancing(self):
        flight, actions, _, mission = self.run_scenario(
            [pose_at(), pose_at()],
            [(8, 2, 6), (8, math.nan, 8)],
            waypoints=[(5, 0), (10, 0)],
        )
        self.assertEqual(actions, ["BLOCKED", "HOVER"])
        flight.execute.assert_not_called()
        self.assertEqual(mission.mode, "BYPASS")
        self.assertEqual(mission.waypoint_index, 0)

    def test_monitor_exit_precedes_waypoint_advancement(self):
        flight, actions, _, mission = self.run_scenario(
            [pose_at(2)],
            [(8, 8, 8)],
            exit_monitor=True,
            waypoints=[(2, 0), (4, 0)],
        )
        self.assertEqual(actions, ["ARRIVED"])
        flight.execute.assert_not_called()
        self.assertEqual(mission.waypoint_index, 0)
        self.assertFalse(mission.completed)

    def test_empty_waypoint_list_finishes_without_flight_commands(self):
        flight, actions, _, mission = self.run_scenario([], [], waypoints=[])
        self.assertEqual(flight.mock_calls, [])
        self.assertEqual(actions, [])
        self.assertTrue(mission.completed)
