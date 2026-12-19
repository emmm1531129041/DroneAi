
import cosysairsim as airsim
import numpy as np
import cv2

client = airsim.MultirotorClient()
client.confirmConnection()

SAFE_DISTANCE = 18.0
SPEED = 1.0

TARGET_X = 10.0
TARGET_Y = 0.0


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

    return distances, depth

#监控函数
def show_monitor(depth, distances, action):
    depth = np.nan_to_num(
        depth, nan=50, posinf=50, neginf=50
    )

    normalized = (
        255 * (1 - np.clip(depth, 0, 50) / 50)
    ).astype(np.uint8)

    frame = cv2.applyColorMap(
        normalized, cv2.COLORMAP_TURBO
    )

    frame = cv2.resize(frame, (960, 540))

    for i, name in enumerate(["LEFT", "CENTER", "RIGHT"]):
        x = i * 320

        cv2.rectangle(
            frame, (x, 189), (x + 319, 297),
            (255, 255, 255), 2
        )

        cv2.putText(
            frame,
            f"{name}: {distances[i]:.2f}m",
            (x + 10, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

    cv2.putText(
        frame, f"Action: {action}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (255, 255, 255), 2
    )

    cv2.imshow("DroneAI Monitor", frame)

    return cv2.waitKey(1) & 0xFF == ord("q")


# 目标导航决策
def decide(distances, state):
    pos = state.position

    dx = TARGET_X - pos.x_val
    dy = TARGET_Y - pos.y_val

    remaining = float(np.hypot(dx, dy))

    if remaining <= 0.6:
        return "ARRIVED", 0, remaining

    if not np.all(np.isfinite(distances)):
        return "HOVER", 0, remaining

    # 获取当前航向
    q = state.orientation

    yaw = np.arctan2(
        2 * (q.w_val * q.z_val + q.x_val * q.y_val),
        1 - 2 * (q.y_val ** 2 + q.z_val ** 2)
    )

    current_heading = np.degrees(yaw)

    # 计算目标航向
    target_heading = np.degrees(np.arctan2(dy, dx))

    error = (target_heading - current_heading + 180) % 360 - 180

    # 航向偏差过大，先进行转向
    if abs(error) > 10:
        yaw_rate = float(np.clip(error / 0.7, -30, 30))
        action = "LEFT" if error < 0 else "RIGHT"

        return action, yaw_rate, remaining

    # 前方受阻，停止导航
    if distances[1] <= SAFE_DISTANCE:
        return "HOVER", 0, remaining

    return "FORWARD", 0, remaining


# 执行飞行动作
def execute(action, yaw_rate, remaining):
    speed = min(SPEED, remaining / 0.7) if action == "FORWARD" else 0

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

#飞行循环
try:
    print("自主飞行任务开始")
    client.takeoffAsync().join()

    for step in range(30):
        if client.simGetCollisionInfo().has_collided:
            print("检测到碰撞，终止任务")
            break

        distances, depth = perceive()

        state = client.getMultirotorState().kinematics_estimated

        action, yaw_rate, remaining = decide(distances, state)

        print(
            f"第 {step + 1} 次决策 | "
            f"剩余距离: {remaining:.2f}m | "
            f"动作: {action}"
        )

        if show_monitor(depth, distances, action):
            break

        if action == "ARRIVED":
            print("成功到达目标")
            break

        if action == "HOVER":
            print("前方受阻或数据异常，停止导航")
            break

        execute(action, yaw_rate, remaining)

        if client.simGetCollisionInfo().has_collided:
            print("检测到碰撞，终止任务")
            break
    else:
        print("超过最大决策次数，任务结束")


finally:
    client.hoverAsync().join()
    client.landAsync().join()

    client.armDisarm(False)
    client.enableApiControl(False)

    print("自主飞行任务结束，按任意键关闭监控窗口")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
