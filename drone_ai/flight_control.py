"""Translate mission commands and simulator state through the AirSim API."""

import cosysairsim as airsim

from . import config
from .navigation import Pose


class FlightController:
    def __init__(self, client):
        self.client = client
        self.control_requested = False
        self.collision_detected = False

    def prepare(self, *, require_test_obstacle=True):
        self.client.confirmConnection()
        self.client.reset()
        if require_test_obstacle:
            if config.TEST_OBSTACLE not in self.client.simListSceneObjects():
                raise RuntimeError("测试障碍物不存在")
            print("已确认测试障碍物存在")

        self.control_requested = True
        self.client.enableApiControl(True)
        self.client.armDisarm(True)

    def takeoff(self):
        self.client.takeoffAsync().join()

    def has_collided(self):
        collided = self.client.simGetCollisionInfo().has_collided
        self.collision_detected = self.collision_detected or collided
        return collided

    def read_pose(self):
        state = self.client.getMultirotorState().kinematics_estimated
        position = state.position
        q = state.orientation
        return Pose(position.x_val, position.y_val, (q.x_val, q.y_val, q.z_val, q.w_val))

    def hover(self):
        self.client.hoverAsync().join()

    def execute(self, action, yaw_rate, remaining):
        speed = min(config.SPEED, remaining / config.MOVE_SECONDS) if action == "FORWARD" else 0
        self.client.moveByVelocityBodyFrameAsync(
            speed, 0, 0, config.MOVE_SECONDS,
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            airsim.YawMode(True, yaw_rate),
        ).join()

    def turn_for_scan(self, target_yaw):
        self.client.moveByVelocityBodyFrameAsync(
            0, 0, 0, config.SCAN_TURN_SECONDS,
            airsim.DrivetrainType.MaxDegreeOfFreedom,
            airsim.YawMode(False, target_yaw),
        ).join()

    def land_and_release(self):
        self.hover()
        self.client.landAsync().join()
        self.client.armDisarm(False)
        self.client.enableApiControl(False)
