"""Compare an offline A* grid path with its simplified world waypoints."""

import cv2
import numpy as np

from drone_ai.astar import astar
from drone_ai.grid_map_demo import DEMO_GOAL, DEMO_START, build_demo_map, render_map
from drone_ai.waypoint import grid_path_to_waypoints, path_length, simplify_path


def main():
    grid_map = build_demo_map()
    inflated_map = grid_map.inflate()
    start = inflated_map.world_to_grid(*DEMO_START)
    goal = inflated_map.world_to_grid(*DEMO_GOAL)
    original = astar(inflated_map, start, goal).path
    simplified = simplify_path(original)
    original_points = grid_path_to_waypoints(inflated_map, original)
    waypoints = grid_path_to_waypoints(inflated_map, simplified)

    if original is None:
        print("无可行路径")
    else:
        print(f"简化前 {len(original_points)} 个节点，路径长度 {path_length(original_points):.3f} m")
        print(f"简化后 {len(waypoints)} 个航点，路径长度 {path_length(waypoints):.3f} m")

    before = render_map(
        grid_map, original, inflated_map=inflated_map,
        title="A* grid path", markers=original_points, marker_label="Nodes",
    )
    after = render_map(
        grid_map, simplified, inflated_map=inflated_map,
        title="Simplified path", markers=waypoints,
    )
    cv2.imshow("DroneAI Waypoints", np.hstack((before, after)))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
