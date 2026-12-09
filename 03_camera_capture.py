
import struct
from pathlib import Path
import cosysairsim as airsim

# 1. 连接仿真器
client = airsim.MultirotorClient()
client.confirmConnection()

print("无人机摄像头连接成功！")

# 2. 获取摄像头图像
camera_name = "front_center"

image = client.simGetImage(
    camera_name,
    airsim.ImageType.Scene
)

# 3. 检查图像是否成功获取
if not image:
    raise RuntimeError("没有获取到摄像头图像")

# 4. 读取 PNG 文件头中的真实分辨率
width, height = struct.unpack(">II", image[16:24])

print(f"实际摄像头分辨率：{width} × {height}")

# 5. 保存图片
save_path = Path(__file__).resolve().parent / "front_camera.png"

airsim.write_file(str(save_path), image)

print("图像获取成功！")
print(f"图片大小：{len(image)} bytes")
print(f"保存位置：{save_path}")
