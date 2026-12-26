"""Plan movements using distances and plain pose data."""

from dataclasses import dataclass

import numpy as np

from . import config


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    orientation: tuple[float, float, float, float]  # Quaternion in x, y, z, w order.


def normalize_angle(degrees):
    return (degrees + 180) % 360 - 180


def target_distance(dx, dy):
    return float(np.hypot(dx, dy))


def get_heading(pose):
    x, y, z, w = pose.orientation
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y ** 2 + z ** 2))


def decide(distances, pose, target, *, arrival_distance=None):
    dx = target[0] - pose.x
    dy = target[1] - pose.y
    remaining = target_distance(dx, dy)

    if arrival_distance is None:
        arrival_distance = config.ARRIVAL_DISTANCE
    if remaining <= arrival_distance:
        return "ARRIVED", 0, remaining

    if not np.all(np.isfinite(distances)):
        return "HOVER", 0, remaining

    current_heading = np.degrees(get_heading(pose))
    target_heading = np.degrees(np.arctan2(dy, dx))
    error = normalize_angle(target_heading - current_heading)

    if abs(error) > config.HEADING_TOLERANCE_DEG:
        limit = config.MAX_YAW_RATE
        yaw_rate = float(np.clip(error / config.MOVE_SECONDS, -limit, limit))
        action = "LEFT" if error < 0 else "RIGHT"
        return action, yaw_rate, remaining

    if distances[1] <= config.SAFE_DISTANCE:
        return "BLOCKED", 0, remaining

    return "FORWARD", 0, remaining


def bypass_waypoint(pose, angle):
    return (
        float(pose.x + config.BYPASS_DISTANCE * np.cos(angle)),
        float(pose.y + config.BYPASS_DISTANCE * np.sin(angle)),
    )


def plan_bypass(distances, pose):
    left, _, right = distances
    if max(left, right) <= config.SAFE_DISTANCE:
        return None

    heading = get_heading(pose)
    offset = -config.BYPASS_OFFSET_DEG if left >= right else config.BYPASS_OFFSET_DEG
    return bypass_waypoint(pose, heading + np.radians(offset))
