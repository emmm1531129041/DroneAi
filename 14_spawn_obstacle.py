import cosysairsim as airsim

client = airsim.MultirotorClient()
client.confirmConnection()
client.reset()

NAME = "DroneAI_TestWall"
ASSET = "1M_Cube_Chamfer"

if NAME in client.simListSceneObjects():
    if not client.simDestroyObject(NAME):
        raise RuntimeError("旧障碍物删除失败")

pose = airsim.Pose(
    airsim.Vector3r(4, 0, -1),
    airsim.Quaternionr(0, 0, 0, 1)
)

scale = airsim.Vector3r(1, 3, 4)

name = client.simSpawnObject(
    NAME,
    ASSET,
    pose,
    scale,
    physics_enabled=False,
    is_blueprint=False
)

actual_pose = client.simGetObjectPose(name)

print("障碍物生成成功：", name)
print("实际位置：", actual_pose.position)