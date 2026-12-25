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
    def run_scenario(self, poses, distances):
        flight = Mock()
        flight.has_collided.return_value = False
        flight.read_pose.side_effect = poses
        perceive = Mock(side_effect=[(sample, None) for sample in distances])
        monitor = Mock(return_value=False)
        output = io.StringIO()
        with redirect_stdout(output):
            run_mission(flight, perceive, monitor)
        actions = [entry.args[2] for entry in monitor.call_args_list]
        return flight, actions, output.getvalue()

    def test_direct_bypass_then_resume_and_arrive(self):
        offset = 5 / math.sqrt(2)
        flight, actions, output = self.run_scenario(
            [pose_at(), pose_at(offset, -offset), pose_at(10, 0)],
            [(8, 2, 6), (6, 6, 6), (6, 6, 6)],
        )
        self.assertEqual(actions, ["BLOCKED", "ARRIVED", "ARRIVED"])
        flight.hover.assert_called_once_with()
        flight.turn_for_scan.assert_not_called()
        self.assertIn("状态: BYPASS", output)
        self.assertIn("到达绕行点，恢复目标导航", output)
        self.assertIn("成功到达最终目标", output)

    def test_blocked_navigation_scans_from_post_hover_yaw_then_bypasses(self):
        flight, actions, output = self.run_scenario(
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
        flight, actions, output = self.run_scenario(
            [pose_at()] * 4,
            [(4, 2, 4), (4, 2, 4), (4, 8, 4)],
        )
        self.assertEqual(actions, ["BLOCKED", "SCAN", "SCAN"])
        flight.turn_for_scan.assert_called_once_with(-30.0)
        self.assertIn("未达到预定扫描角度，终止任务", output)

    def test_scan_checks_last_heading_and_stops_after_twelve_turns(self):
        flight, _, output = self.run_scenario(
            [pose_at()] * 3 + [pose_at(yaw=-30 * step) for step in range(1, 13)],
            [(4, 2, 4)] * 14,
        )
        self.assertEqual(
            flight.turn_for_scan.call_args_list,
            [call(yaw) for yaw in [-30, -60, -90, -120, -150, -180, 150, 120, 90, 60, 30, 0]],
        )
        self.assertIn("SCAN 12", output)
        self.assertIn("扫描失败，终止任务", output)
