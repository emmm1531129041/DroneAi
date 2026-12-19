import numpy as np
import cosysairsim as airsim

client = airsim.MultirotorClient()
client.confirmConnection()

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

# 提取画面中间区域
region = depth[int(h * 0.35):int(h * 0.55), :]

# 划分左、中、右三个区域
left, center, right = np.array_split(region, 3, axis=1)

def get_distance(area):
    valid = area[np.isfinite(area) & (area > 0)]

    if valid.size == 0:
        return float("nan")

    return np.percentile(valid, 10)

print(f"左侧距离：{get_distance(left):.2f} 米")
print(f"中间距离：{get_distance(center):.2f} 米")
print(f"右侧距离：{get_distance(right):.2f} 米")

def decide_action(left, center, right):
    safe_distance = 5.0

    if not np.all(np.isfinite([left, center, right])):
        return "HOVER"

    if center > safe_distance:
        return "FORWARD"

    if left > safe_distance and left >= right:
        return "LEFT"

    if right > safe_distance:
        return "RIGHT"

    return "HOVER"


action = decide_action(
    get_distance(left),
    get_distance(center),
    get_distance(right)
)

print(f"自主决策结果：{action}")