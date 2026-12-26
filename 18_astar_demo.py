"""Plan and display an offline A* path on the known occupancy map."""

from time import perf_counter

import cv2

from drone_ai.astar import astar
from drone_ai.grid_map import RESOLUTION
from drone_ai.grid_map_demo import DEMO_GOAL, DEMO_START, build_demo_map, render_map


def main():
    grid_map = build_demo_map()
    start = grid_map.world_to_grid(*DEMO_START)
    goal = grid_map.world_to_grid(*DEMO_GOAL)

    started_at = perf_counter()
    result = astar(grid_map, start, goal)
    elapsed_ms = (perf_counter() - started_at) * 1000

    if result.path is None:
        print("无可行路径")
    else:
        print(f"路径长度: {result.cost * RESOLUTION:.3f} m（代价 {result.cost:.3f} 栅格单位）")
    print(f"搜索节点数量: {result.expanded_nodes}")
    print(f"规划耗时: {elapsed_ms:.3f} ms")

    cv2.imshow("DroneAI A* Path", render_map(grid_map, result.path))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
