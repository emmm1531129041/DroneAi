"""Fly a static A* route around the known wide wall in Cosys-AirSim."""

import math
from functools import partial

import cosysairsim as airsim

from drone_ai import config
from drone_ai.astar import astar
from drone_ai.flight_control import FlightController
from drone_ai.grid_map_demo import DEMO_GOAL, build_demo_map
from drone_ai.mission import run_mission
from drone_ai.monitor import close_monitor, show_monitor
from drone_ai.perception import perceive
from drone_ai.waypoint import grid_path_to_waypoints, path_length, simplify_path


class AStarFlightController(FlightController):
    def read_pose(self):
        pose = super().read_pose()
        if not all(math.isfinite(value) for value in (pose.x, pose.y, *pose.orientation)):
            raise ValueError("无人机位姿包含无效数值")
        return pose


def plan_waypoints(grid_map, start, goal):
    """Keep the exact world endpoints and use cell centers along the A* route."""
    start_cell = grid_map.world_to_grid(*start)
    goal_cell = grid_map.world_to_grid(*goal)
    result = astar(grid_map, start_cell, goal_cell)
    if not result.path:
        raise ValueError("膨胀地图上无可行路径，起点或终点可能已被占用")

    centers = grid_path_to_waypoints(grid_map, simplify_path(result.path))
    cells = tuple(grid_map.world_to_grid(*point) for point in centers)
    if not cells or cells[0] != start_cell or cells[-1] != goal_cell:
        raise ValueError("规划航点与起点或终点不符")
    if any(grid_map.grid[cell] for cell in cells):
        raise ValueError("规划航点位于占用网格")

    if start_cell == goal_cell:
        return (goal,)

    # The endpoint connectors each stay inside a single free cell.
    waypoints = centers[1:] if centers[0] == start else centers
    if waypoints[-1] != goal:
        waypoints += (goal,)
    return waypoints


def cleanup_flight(flight, takeoff_attempted):
    if not flight.control_requested:
        return

    try:
        try:
            if takeoff_attempted:
                flight.hover()
        finally:
            if takeoff_attempted:
                flight.client.landAsync().join()
            flight.client.armDisarm(False)
    finally:
        flight.client.enableApiControl(False)


def main():
    client = airsim.MultirotorClient()
    flight = AStarFlightController(client)
    grid_map = build_demo_map().inflate()
    takeoff_attempted = False
    mission = None
    waypoints = ()
    final_error = None
    collision_read = False
    failed = False

    try:
        flight.prepare()
        takeoff_attempted = True
        flight.takeoff()
        if flight.has_collided():
            raise RuntimeError("起飞阶段检测到碰撞")

        pose = flight.read_pose()
        start = (pose.x, pose.y)
        waypoints = plan_waypoints(grid_map, start, DEMO_GOAL)
        print(f"规划起点 {start}，目标 {DEMO_GOAL}")
        print(f"规划路径长度 {path_length((start, *waypoints)):.3f} m")
        print(f"航点数量 {len(waypoints)}")
        for i, (x, y) in enumerate(waypoints, 1):
            print(f"航点 {i} ({x:.3f}, {y:.3f})")

        mission = run_mission(flight, partial(perceive, client), show_monitor, waypoints)
    except Exception as error:
        failed = True
        print(f"任务中止，{error}")
    finally:
        if takeoff_attempted:
            try:
                pose = flight.read_pose()
                final_error = math.dist((pose.x, pose.y), DEMO_GOAL)
            except Exception as error:
                print(f"无法读取任务结束位姿，{error}")

            try:
                flight.has_collided()
                collision_read = True
            except Exception as error:
                print(f"无法读取最终碰撞状态，{error}")

        try:
            cleanup_flight(flight, takeoff_attempted)
        except Exception as error:
            failed = True
            print(f"飞行清理异常，{error}")

        if flight.collision_detected:
            collision_status = "检测到碰撞"
        else:
            collision_status = "未检测到碰撞" if collision_read else "未知"
        completed = (
            not failed and mission is not None and mission.completed
            and final_error is not None and final_error <= config.ARRIVAL_DISTANCE
            and collision_read and not flight.collision_detected
        )
        reached = mission.waypoint_index if mission is not None else 0
        print(f"任务{'完成' if completed else '未完成'}，到达 {reached}/{len(waypoints)} 个航点")
        print("最终目标误差未知" if final_error is None else f"最终目标误差 {final_error:.3f} m")
        print(f"碰撞检测结果（降落前）{collision_status}")
        close_monitor()

    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
