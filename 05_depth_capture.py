
import cv2
import numpy as np
import cosysairsim as airsim

client = airsim.MultirotorClient()
client.confirmConnection()

# 1. 获取浮点型深度图
response = client.simGetImages([
    airsim.ImageRequest(
        "front_center",
        airsim.ImageType.DepthPerspective,
        True,
        False
    )
])[0]

# 2. 转换成二维距离矩阵
depth = np.array(
    response.image_data_float,
    dtype=np.float32
).reshape(response.height, response.width)

height, width = depth.shape

# 3. 获取画面中心点的距离
center_distance = depth[height // 2, width // 2]

print(f"深度图分辨率：{width} × {height}")
print(f"画面中心距离：{center_distance:.2f} 米")

# 4. 转换为便于观察的彩色深度图
safe_depth = np.nan_to_num(
    depth, nan=50, posinf=50, neginf=50
)

normalized = 255 * (1 - np.clip(safe_depth, 0, 50) / 50)

depth_color = cv2.applyColorMap(
    normalized.astype(np.uint8),
    cv2.COLORMAP_TURBO
)

# 5. 显示深度图
cv2.namedWindow("Drone Depth Camera", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Drone Depth Camera", 960, 540)
cv2.imshow("Drone Depth Camera", depth_color)

cv2.waitKey(0)
cv2.destroyAllWindows()
