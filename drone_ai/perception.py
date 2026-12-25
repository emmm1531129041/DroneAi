"""Read and summarize the front depth camera."""

import cosysairsim as airsim
import numpy as np

from . import config


def perceive(client):
    response = client.simGetImages([
        airsim.ImageRequest(
            config.CAMERA_NAME, airsim.ImageType.DepthPerspective, True, False
        )
    ])[0]
    depth = np.array(response.image_data_float, dtype=np.float32).reshape(
        response.height, response.width
    )

    height, _ = depth.shape
    region = depth[int(height * config.DEPTH_ROI_TOP):int(height * config.DEPTH_ROI_BOTTOM), :]
    areas = np.array_split(region, 3, axis=1)

    distances = []
    for area in areas:
        valid = area[np.isfinite(area) & (area > 0)]
        distances.append(
            np.percentile(valid, config.DEPTH_PERCENTILE)
            if valid.size else float("nan")
        )
    return distances, depth
