
import cosysairsim as airsim

# 1. 创建无人机客户端
client = airsim.MultirotorClient()

print("正在连接无人机仿真环境...")

# 2. 建立连接
client.confirmConnection()
print("当前配置：")
print(client.getSettingsString())
print("当前仿真载具：", client.listVehicles())

print("连接成功！")

# 3. 获取无人机状态
state = client.getMultirotorState()

# 4. 获取无人机当前位置
position = state.kinematics_estimated.position

print("\n========== 无人机状态 ==========")
print(f"X 坐标：{position.x_val:.2f}")
print(f"Y 坐标：{position.y_val:.2f}")
print(f"Z 坐标：{position.z_val:.2f}")

print("================================")
