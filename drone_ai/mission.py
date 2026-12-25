"""Coordinate the NAVIGATE, BYPASS, and SCAN states."""

from dataclasses import dataclass

import numpy as np

from . import config
from .navigation import bypass_waypoint, decide, get_heading, normalize_angle, plan_bypass


@dataclass
class MissionState:
    mode: str = "NAVIGATE"
    active_target: tuple[float, float] = config.TARGET
    bypass_count: int = 0
    scan_count: int = 0
    scan_start_yaw: float = 0.0
    scan_target_yaw: float = 0.0

    def start_scan(self, yaw):
        self.mode = "SCAN"
        self.scan_count = 0
        self.scan_start_yaw = yaw

    def next_scan_yaw(self):
        self.scan_count += 1
        self.scan_target_yaw = float(
            normalize_angle(self.scan_start_yaw - self.scan_count * config.SCAN_STEP_DEG)
        )
        return self.scan_target_yaw

    def start_bypass(self, waypoint):
        self.active_target = waypoint
        self.bypass_count += 1
        self.mode = "BYPASS"

    def resume_navigation(self):
        self.mode = "NAVIGATE"
        self.active_target = config.TARGET


def run_mission(flight, perceive, show_monitor):
    mission = MissionState()

    for step in range(config.MAX_MISSION_STEPS):
        if flight.has_collided():
            print("检测到碰撞，终止任务")
            break

        distances, depth = perceive()
        print(
            f"左: {distances[0]:.2f}m | "
            f"前: {distances[1]:.2f}m | "
            f"右: {distances[2]:.2f}m"
        )
        pose = flight.read_pose()

        if mission.mode == "SCAN":
            yaw = float(np.degrees(get_heading(pose)))

            if not np.all(np.isfinite(distances)) or not np.isfinite(yaw):
                print("扫描数据异常，终止任务")
                break

            if show_monitor(depth, distances, "SCAN"):
                break

            if mission.scan_count > 0:
                error = normalize_angle(mission.scan_target_yaw - yaw)
                print(
                    f"SCAN {mission.scan_count} | "
                    f"朝向: {yaw:.1f}° | "
                    f"前方: {distances[1]:.2f}m"
                )

                if abs(error) > config.SCAN_TOLERANCE_DEG:
                    print("未达到预定扫描角度，终止任务")
                    break

                if distances[1] > config.SAFE_DISTANCE:
                    mission.start_bypass(bypass_waypoint(pose, get_heading(pose)))
                    print(f"扫描成功，生成绕行点: {mission.active_target}")
                    continue

            if mission.scan_count >= config.MAX_SCAN_STEPS:
                print("扫描失败，终止任务")
                break

            flight.turn_for_scan(mission.next_scan_yaw())
            continue

        action, yaw_rate, remaining = decide(distances, pose, mission.active_target)
        print(
            f"第 {step + 1} 次 | "
            f"状态: {mission.mode} | "
            f"距离: {remaining:.2f}m | "
            f"动作: {action}"
        )

        if show_monitor(depth, distances, action):
            break

        if action == "BLOCKED":
            flight.hover()

            if mission.bypass_count >= config.MAX_BYPASSES:
                print("达到绕行次数限制，终止任务")
                break

            waypoint = plan_bypass(distances, pose)
            if waypoint is None:
                pose = flight.read_pose()
                mission.start_scan(float(np.degrees(get_heading(pose))))
                print("未找到绕行点，开始主动扫描")
                continue

            mission.start_bypass(waypoint)
            print(f"生成临时绕行点: {waypoint}")
            continue

        if action == "ARRIVED":
            if mission.mode == "BYPASS":
                mission.resume_navigation()
                print("到达绕行点，恢复目标导航")
                continue

            print("成功到达最终目标")
            break

        if action == "HOVER":
            break

        flight.execute(action, yaw_rate, remaining)

        if flight.has_collided():
            print("检测到碰撞，终止任务")
            break
