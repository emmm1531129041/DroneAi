import cosysairsim as airsim

client = airsim.MultirotorClient()
client.confirmConnection()

assets = client.simListAssets()

print(f"可用资源数量：{len(assets)}")

for asset in assets:
    print(asset)