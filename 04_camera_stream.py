import cv2
import numpy as np
import cosysairsim as airsim

# 1. 连接仿真器
client = airsim.MultirotorClient()
client.confirmConnection()

print("实时摄像头已启动，按 Q 退出")

try:
    while True:
        # 2. 获取摄像头图像
        image = client.simGetImage(
            "front_center",
            airsim.ImageType.Scene
        )

        if not image:
            continue

        # 3. 将字节数据转换为 NumPy 数组
        data = np.frombuffer(image, dtype=np.uint8)

        # 4. 解码图像
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if frame is None:
            continue

        # 5. 显示实时画面
        cv2.imshow("Drone FPV Camera", frame)

        # 6. 按 Q 退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cv2.destroyAllWindows()
    print("摄像头已关闭")
