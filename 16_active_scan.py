
import cosysairsim as airsim
import numpy as np
import cv2

client = airsim.MultirotorClient()
client.confirmConnection()

SAFE_DISTANCE = 5.0
SPEED = 1.0
SCAN_STEP_DEG = 30
MAX_SCAN_STEPS = 12
SCAN_TURN_SECONDS = 2.0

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
def get_heading(state):
    q = state.orientation
    return np.arctan2(
        2 * (q.w_val * q.z_val + q.x_val * q.y_val),
        1 - 2 * (q.y_val ** 2 + q.z_val ** 2)
    )

def decide(distances, state, target):
    pos = state.position

    dx = target[0] - pos.x_val
    dy = target[1] - pos.y_val

    remaining = float(np.hypot(dx, dy))

    if remaining <= 0.6:
        return "ARRIVED", 0, remaining

    if not np.all(np.isfinite(distances)):
        return "HOVER", 0, remaining

    current_heading = np.degrees(get_heading(state))
    target_heading = np.degrees(np.arctan2(dy, dx))

    error = (target_heading - current_heading + 180) % 360 - 180

    if abs(error) > 10:
        yaw_rate = float(np.clip(error / 0.7, -30, 30))
        action = "LEFT" if error < 0 else "RIGHT"
        return action, yaw_rate, remaining

    if distances[1] <= SAFE_DISTANCE:
        return "BLOCKED", 0, remaining

    return "FORWARD", 0, remaining

#绕行规划函数
def plan_bypass(distances, state):
    left, center, right = distances

    if max(left, right) <= SAFE_DISTANCE:
        return None

    heading = get_heading(state)

    offset = -45 if left >= right else 45
    angle = heading + np.radians(offset)

    pos = state.position

    return (
        float(pos.x_val + 5 * np.cos(angle)),
        float(pos.y_val + 5 * np.sin(angle))
    )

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
if "DroneAI_TestWall" not in client.simListSceneObjects():
    raise RuntimeError("测试障碍物不存在")

print("已确认测试障碍物存在")

# 启动自主飞行
client.enableApiControl(True)
client.armDisarm(True)

#飞行循环
try:
    print("自主飞行任务开始")
    client.takeoffAsync().join()


    mode = "NAVIGATE"
    active_target = (TARGET_X, TARGET_Y)
    bypass_count = 0

    for step in range(60):
        if client.simGetCollisionInfo().has_collided:
            print("检测到碰撞，终止任务")
            break

        distances, depth = perceive()
        print(
            f"左: {distances[0]:.2f}m | "
            f"前: {distances[1]:.2f}m | "
            f"右: {distances[2]:.2f}m"
        )
        state = client.getMultirotorState().kinematics_estimated

        if mode == "SCAN":
            yaw = float(np.degrees(get_heading(state)))

            if not np.all(np.isfinite(distances)) or not np.isfinite(yaw):
                print("扫描数据异常，终止任务")
                break

            if show_monitor(depth, distances, "SCAN"):
                break

            if scan_count > 0:
                error = (scan_target_yaw - yaw + 180) % 360 - 180

                print(
                    f"SCAN {scan_count} | "
                    f"朝向: {yaw:.1f}° | "
                    f"前方: {distances[1]:.2f}m"
                )

                if abs(error) > 5:
                    print("未达到预定扫描角度，终止任务")
                    break

                if distances[1] > SAFE_DISTANCE:
                    angle = get_heading(state)
                    pos = state.position

                    active_target = (
                        float(pos.x_val + 5 * np.cos(angle)),
                        float(pos.y_val + 5 * np.sin(angle))
                    )

                    bypass_count += 1
                    mode = "BYPASS"
                    print(f"扫描成功，生成绕行点: {active_target}")
                    continue

            if scan_count >= MAX_SCAN_STEPS:
                print("扫描失败，终止任务")
                break

            scan_count += 1

            scan_target_yaw = float(
                (scan_start_yaw - scan_count * SCAN_STEP_DEG + 180)
                % 360 - 180
            )

            client.moveByVelocityBodyFrameAsync(
                0, 0, 0, SCAN_TURN_SECONDS,
                airsim.DrivetrainType.MaxDegreeOfFreedom,
                airsim.YawMode(False, scan_target_yaw)
            ).join()

            continue

        action, yaw_rate, remaining = decide(
            distances, state, active_target
        )

        print(
            f"第 {step + 1} 次 | "
            f"状态: {mode} | "
            f"距离: {remaining:.2f}m | "
            f"动作: {action}"
        )

        if show_monitor(depth, distances, action):
            break

        if action == "BLOCKED":
            client.hoverAsync().join()

            if bypass_count >= 3:
                print("达到绕行次数限制，终止任务")
                break

            waypoint = plan_bypass(distances, state)

            if waypoint is None:
                mode = "SCAN"
                scan_count = 0
                state = client.getMultirotorState().kinematics_estimated
                scan_start_yaw = float(np.degrees(get_heading(state)))
                print("未找到绕行点，开始主动扫描")
                continue

            active_target = waypoint
            bypass_count += 1
            mode = "BYPASS"

            print(f"生成临时绕行点: {waypoint}")
            continue

        if action == "ARRIVED":
            if mode == "BYPASS":
                mode = "NAVIGATE"
                active_target = (TARGET_X, TARGET_Y)
                print("到达绕行点，恢复目标导航")
                continue

            print("成功到达最终目标")
            break

        if action == "HOVER":
            break

        execute(action, yaw_rate, remaining)

        if client.simGetCollisionInfo().has_collided:
            print("检测到碰撞，终止任务")
            break

finally:
    client.hoverAsync().join()
    client.landAsync().join()

    client.armDisarm(False)
    client.enableApiControl(False)

    print("自主飞行任务结束，按任意键关闭监控窗口")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
