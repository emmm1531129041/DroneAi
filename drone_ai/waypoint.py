"""Compress straight runs in a grid path and convert them to world waypoints."""

import math
from collections.abc import Sequence
from itertools import pairwise

from .astar import Cell
from .grid_map import GridMap

Waypoint = tuple[float, float]


def simplify_path(path: Sequence[Cell] | None) -> tuple[Cell, ...]:
    """Keep endpoints and direction changes along the original polyline."""
    if path is None:
        return ()
    if len(path) < 3:
        return tuple(path)

    simplified = [path[0]]
    for i in range(1, len(path) - 1):
        previous, current, following = path[i - 1], path[i], path[i + 1]
        incoming_x = current[0] - previous[0]
        incoming_y = current[1] - previous[1]
        outgoing_x = following[0] - current[0]
        outgoing_y = following[1] - current[1]

        collinear = incoming_x * outgoing_y == incoming_y * outgoing_x
        same_direction = incoming_x * outgoing_x + incoming_y * outgoing_y > 0
        if not (collinear and same_direction):
            simplified.append(current)

    simplified.append(path[-1])
    return tuple(simplified)


def grid_path_to_waypoints(
    grid_map: GridMap, path: Sequence[Cell] | None
) -> tuple[Waypoint, ...]:
    """Convert grid nodes to their cell centers using the map's bounds checks."""
    if path is None:
        return ()
    return tuple(grid_map.grid_to_world(*cell) for cell in path)


def path_length(waypoints: Sequence[Waypoint]) -> float:
    """Return the polyline length in meters, including zero for 0 or 1 points."""
    return math.fsum(math.dist(start, end) for start, end in pairwise(waypoints))
