import io
import math
import unittest
from contextlib import redirect_stdout
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from drone_ai import config
from drone_ai.grid_map_demo import DEMO_GOAL, build_demo_map

demo = import_module("22_astar_flight_demo")


def make_client(start=(0.1, -0.15)):
    """Integrate the commanded XY velocity and yaw without a simulator."""
    client = Mock()
    client.simListSceneObjects.return_value = [config.TEST_OBSTACLE]
    client.simGetCollisionInfo.return_value = SimpleNamespace(has_collided=False)
    client.simGetImages.return_value = [
        SimpleNamespace(height=10, width=3, image_data_float=[25.0] * 30)
    ]
    pose = SimpleNamespace(x=0.0, y=0.0, yaw=0.0)

    def takeoff():
        pose.x, pose.y = start
        return Mock()

    def get_state():
        half_yaw = math.radians(pose.yaw) / 2
        return SimpleNamespace(kinematics_estimated=SimpleNamespace(
            position=SimpleNamespace(x_val=pose.x, y_val=pose.y),
            orientation=SimpleNamespace(
                x_val=0.0, y_val=0.0, z_val=math.sin(half_yaw), w_val=math.cos(half_yaw)
            ),
        ))

    def move(vx, vy, vz, duration, drivetrain, yaw):
        pose.yaw = pose.yaw + yaw.yaw_or_rate * duration if yaw.is_rate else yaw.yaw_or_rate
        heading = math.radians(pose.yaw)
        pose.x += vx * duration * math.cos(heading)
        pose.y += vx * duration * math.sin(heading)
        return Mock()

    client.takeoffAsync.side_effect = takeoff
    client.getMultirotorState.side_effect = get_state
    client.moveByVelocityBodyFrameAsync.side_effect = move
    return client, pose


class AStarFlightDemoTests(unittest.TestCase):
    def run_demo(self, client):
        output = io.StringIO()
        with (
            patch.object(demo.airsim, "MultirotorClient", return_value=client),
            patch.object(demo, "show_monitor", return_value=False),
            patch.object(demo, "close_monitor") as close_monitor,
            redirect_stdout(output),
        ):
            status = demo.main()
        close_monitor.assert_called_once_with()
        return status, output.getvalue()

    def assert_flight_cleanup(self, client):
        self.assertEqual(client.mock_calls[-6:], [
            call.hoverAsync(), call.hoverAsync().join(), call.landAsync(),
            call.landAsync().join(), call.armDisarm(False), call.enableApiControl(False),
        ])

    def test_routes_from_post_takeoff_pose_and_finishes_at_exact_goal(self):
        start = (0.1, -0.15)
        client, pose = make_client(start)
        with patch.object(demo, "run_mission", wraps=demo.run_mission) as run_mission:
            status, output = self.run_demo(client)

        self.assertEqual(status, 0, output)
        waypoints = run_mission.call_args.args[3]
        grid_map = build_demo_map().inflate()
        self.assertEqual(waypoints[0], grid_map.grid_to_world(*grid_map.world_to_grid(*start)))
        self.assertEqual(waypoints[-1], DEMO_GOAL)
        self.assertTrue(all(not grid_map.grid[grid_map.world_to_grid(*point)] for point in waypoints))
        error = math.dist((pose.x, pose.y), DEMO_GOAL)
        self.assertLessEqual(error, config.ARRIVAL_DISTANCE)
        self.assertIn(f"规划起点 {start}，目标 {DEMO_GOAL}", output)
        self.assertIn(f"航点数量 {len(waypoints)}", output)
        self.assertIn(f"航点 {len(waypoints)} (10.000, 0.000)", output)
        self.assertIn(f"任务完成，到达 {len(waypoints)}/{len(waypoints)} 个航点", output)
        self.assertIn(f"最终目标误差 {error:.3f} m", output)
        self.assertIn("碰撞检测结果（降落前）未检测到碰撞", output)
        self.assert_flight_cleanup(client)

    def test_goal_in_start_cell_is_kept_as_exact_world_point(self):
        grid_map = build_demo_map().inflate()
        self.assertEqual(demo.plan_waypoints(grid_map, (10.1, 0.1), DEMO_GOAL), (DEMO_GOAL,))

    def test_disconnected_map_stops_before_mission_and_lands(self):
        grid_map = build_demo_map()
        grid_map.mark_rectangle(5, 5.5, -10, 10)
        client, _ = make_client()
        with patch.object(demo, "build_demo_map", return_value=grid_map):
            status, output = self.run_demo(client)

        self.assertEqual(status, 1)
        self.assertIn("无可行路径", output)
        client.simGetImages.assert_not_called()
        client.moveByVelocityBodyFrameAsync.assert_not_called()
        self.assert_flight_cleanup(client)

    def test_occupied_waypoint_is_rejected_before_mission(self):
        client, _ = make_client()
        with patch.object(demo, "grid_path_to_waypoints", return_value=(
            (0.25, -0.25), (4.25, 0.25), (10.25, 0.25),
        )):
            status, output = self.run_demo(client)

        self.assertEqual(status, 1)
        self.assertIn("规划航点位于占用网格", output)
        client.simGetImages.assert_not_called()
        self.assert_flight_cleanup(client)

    def test_invalid_start_aborts_and_still_cleans_up(self):
        client, _ = make_client(start=(math.nan, 0.0))
        status, output = self.run_demo(client)
        self.assertEqual(status, 1)
        self.assertIn("无人机位姿包含无效数值", output)
        self.assertIn("最终目标误差未知", output)
        client.simGetImages.assert_not_called()
        self.assert_flight_cleanup(client)

    def test_camera_failure_aborts_and_still_cleans_up(self):
        client, _ = make_client()
        client.simGetImages.side_effect = RuntimeError("test camera failure")
        status, output = self.run_demo(client)
        self.assertEqual(status, 1)
        self.assertIn("test camera failure", output)
        self.assertIn("任务未完成", output)
        self.assert_flight_cleanup(client)

    def test_blocked_depth_invokes_active_scan_with_existing_limit(self):
        client, _ = make_client()
        client.simGetImages.return_value = [
            SimpleNamespace(height=10, width=3, image_data_float=[4.0] * 30)
        ]
        status, output = self.run_demo(client)
        self.assertEqual(status, 1)
        self.assertIn("开始主动扫描", output)
        self.assertIn("扫描失败，终止任务", output)
        turns = [command.args for command in client.moveByVelocityBodyFrameAsync.call_args_list]
        scan_turns = [args for args in turns if not args[-1].is_rate]
        self.assertEqual(len(scan_turns), config.MAX_SCAN_STEPS)
        self.assertTrue(all(args[:4] == (0, 0, 0, config.SCAN_TURN_SECONDS) for args in scan_turns))
        self.assert_flight_cleanup(client)

    def test_landing_and_release_are_attempted_if_cleanup_hover_fails(self):
        client, _ = make_client()
        client.simGetImages.side_effect = RuntimeError("test camera failure")
        client.hoverAsync.side_effect = RuntimeError("test hover failure")
        status, output = self.run_demo(client)
        self.assertEqual(status, 1)
        self.assertIn("飞行清理异常，test hover failure", output)
        client.landAsync.assert_called_once_with()
        client.armDisarm.assert_called_with(False)
        client.enableApiControl.assert_called_with(False)

    def test_collision_seen_mid_mission_remains_in_final_report(self):
        client, _ = make_client()
        client.simGetCollisionInfo.side_effect = [
            SimpleNamespace(has_collided=value) for value in (False, False, True, False)
        ]
        status, output = self.run_demo(client)
        self.assertEqual(status, 1)
        self.assertIn("碰撞检测结果（降落前）检测到碰撞", output)
        self.assert_flight_cleanup(client)

    def test_missing_wide_wall_prevents_takeoff(self):
        client, _ = make_client()
        client.simListSceneObjects.return_value = []
        status, output = self.run_demo(client)
        self.assertEqual(status, 1)
        self.assertIn("测试障碍物不存在", output)
        client.takeoffAsync.assert_not_called()
        client.enableApiControl.assert_not_called()
