
import cosysairsim as airsim
import numpy as np

client = airsim.MultirotorClient()
client.confirmConnection()

SAFE_DISTANCE = 80.0
SPEED = 1.0


# 环境感知
def perceive():
    response = client.simGetImages([
        airsim.ImageRequest(
            "front_center",
            airsim.ImageType.DepthPerspective,
            True,
            False
        )
    ])[0]

    depth = np.array(
        response.image_data_float,
        dtype=np.float32
    ).reshape(response.height, response.width)

    h, w = depth.shape
    region = depth[int(h * 0.35):int(h * 0.55), :]

    areas = np.array_split(region, 3, axis=1)

    distances = []

    for area in areas:
        valid = area[np.isfinite(area) & (area > 0)]
        distances.append(
            np.percentile(valid, 10)
            if valid.size else float("nan")
        )

    return distances


# 自主决策
def decide(left, center, right):
    if not np.all(np.isfinite([left, center, right])):
        return "HOVER"

    if center > SAFE_DISTANCE:
        return "FORWARD"

    if left > SAFE_DISTANCE and left >= right:
        return "LEFT"

    if right > SAFE_DISTANCE:
        return "RIGHT"

    return "HOVER"


# 执行飞行动作
def execute(action):
    speed = SPEED if action == "FORWARD" else 0

    yaw_rate = {
        "LEFT": -30,
        "RIGHT": 30
    }.get(action, 0)

    client.moveByVelocityBodyFrameAsync(
        speed, 0, 0, 0.7,
        airsim.DrivetrainType.MaxDegreeOfFreedom,
        airsim.YawMode(True, yaw_rate)
    ).join()

# 重置仿真环境
client.reset()

# 启动自主飞行
client.enableApiControl(True)
client.armDisarm(True)

try:
    print("自主飞行任务开始")
    client.takeoffAsync().join()

    for step in range(15):
        if client.simGetCollisionInfo().has_collided:
            print("检测到碰撞，终止任务")
            break

        left, center, right = perceive()
        action = decide(left, center, right)

        print(
            f"第 {step + 1} 次决策 | "
            f"左: {left:.2f}m | "
            f"前: {center:.2f}m | "
            f"右: {right:.2f}m | "
            f"动作: {action}"
        )

        if action == "HOVER":
            break

        execute(action)
        # 新增：执行动作后检查碰撞
        if client.simGetCollisionInfo().has_collided:
            print("执行动作后检测到碰撞")
            break

finally:
    client.hoverAsync().join()
    client.landAsync().join()

    client.armDisarm(False)
    client.enableApiControl(False)

    print("自主飞行任务结束")
