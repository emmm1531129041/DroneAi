
import time
import cosysairsim as airsim

# 1. 创建客户端
client = airsim.MultirotorClient()
client.confirmConnection()

# 2. 获取控制权
client.enableApiControl(True)
client.armDisarm(True)

try:
    # 3. 自动起飞
    print("无人机正在起飞...")
    client.takeoffAsync().join()

    print("起飞成功！")

    # 4. 悬停
    client.hoverAsync().join()
    print("无人机正在悬停...")

    # 悬停 3 秒
    time.sleep(3)

    # 5. 自动降落
    print("开始降落...")
    client.landAsync().join()

    print("降落完成！")

finally:
    # 6. 释放控制权
    client.armDisarm(False)
    client.enableApiControl(False)

    print("飞行任务结束。")
