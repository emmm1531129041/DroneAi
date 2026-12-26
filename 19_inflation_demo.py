"""Compare offline A* paths before and after obstacle inflation."""

import cv2
import numpy as np

from drone_ai.astar import astar
from drone_ai.grid_map import DEFAULT_DRONE_RADIUS, DEFAULT_SAFETY_MARGIN, RESOLUTION
from drone_ai.grid_map_demo import DEMO_GOAL, DEMO_START, build_demo_map, render_map


def main():
    grid_map = build_demo_map()
    inflated_map = grid_map.inflate()
    start = grid_map.world_to_grid(*DEMO_START)
    goal = grid_map.world_to_grid(*DEMO_GOAL)
    original = astar(grid_map, start, goal)
    inflated = astar(inflated_map, start, goal)

    print(f"无人机半径 {DEFAULT_DRONE_RADIUS:g} m，安全余量 {DEFAULT_SAFETY_MARGIN:g} m")
    for label, result in [("膨胀前", original), ("膨胀后", inflated)]:
        if result.path is None:
            print(f"{label}无可行路径")
        else:
            print(f"{label}路径长度 {result.cost * RESOLUTION:.3f} m")

    before_title = "Before inflation" if original.path else "Before inflation (no path)"
    after_title = "After inflation" if inflated.path else "After inflation (no path)"
    before = render_map(grid_map, original.path, title=before_title)
    after = render_map(grid_map, inflated.path, inflated_map=inflated_map, title=after_title)
    comparison = np.hstack((before, after))

    cv2.imshow("DroneAI Obstacle Inflation", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
