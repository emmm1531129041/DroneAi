"""Offline A* search over the occupancy grid."""

import heapq
import math
from dataclasses import dataclass
from operator import index

from .grid_map import GridMap

Cell = tuple[int, int]
_DIAGONAL_COST = math.sqrt(2)
_MOVES = (
    (-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
    (-1, -1, _DIAGONAL_COST), (-1, 1, _DIAGONAL_COST),
    (1, -1, _DIAGONAL_COST), (1, 1, _DIAGONAL_COST),
)


@dataclass(frozen=True)
class SearchResult:
    """Path including both endpoints, cost in grid units, and valid pops.

    An unavailable path has path=None and cost=inf. The node count includes
    the start and, if reached, the goal. Stale queue entries are excluded.
    """

    path: tuple[Cell, ...] | None
    cost: float
    expanded_nodes: int


def octile_distance(start: Cell, goal: Cell) -> float:
    dr = abs(start[0] - goal[0])
    dc = abs(start[1] - goal[1])
    diagonal = min(dr, dc)
    return max(dr, dc) - diagonal + diagonal * _DIAGONAL_COST


def astar(grid_map: GridMap, start: Cell, goal: Cell) -> SearchResult:
    """Find a shortest legal path between two (X row, Y column) indices."""
    start = index(start[0]), index(start[1])
    goal = index(goal[0]), index(goal[1])
    grid = grid_map.grid
    rows, cols = grid.shape

    def is_free(row, col):
        return 0 <= row < rows and 0 <= col < cols and not grid[row, col]

    if not is_free(*start) or not is_free(*goal):
        return SearchResult(None, math.inf, 0)

    start_h = octile_distance(start, goal)
    # Prioritize f = g + h, breaking ties with the lower remaining estimate.
    queue = [(start_h, start_h, 0.0, start)]
    g_score = {start: 0.0}
    came_from: dict[Cell, Cell] = {}
    expanded_nodes = 0

    while queue:
        _, _, current_g, current = heapq.heappop(queue)
        if current_g != g_score[current]:
            continue

        expanded_nodes += 1
        if current == goal:
            path = [current]
            while current != start:
                current = came_from[current]
                path.append(current)
            return SearchResult(tuple(reversed(path)), current_g, expanded_nodes)

        row, col = current
        for dr, dc, move_cost in _MOVES:
            neighbor = row + dr, col + dc
            if not is_free(*neighbor):
                continue
            # Both side cells are in bounds because the diagonal neighbor is in bounds.
            if dr and dc and (grid[row + dr, col] or grid[row, col + dc]):
                continue

            next_g = current_g + move_cost
            if next_g >= g_score.get(neighbor, math.inf):
                continue

            came_from[neighbor] = current
            g_score[neighbor] = next_g
            h = octile_distance(neighbor, goal)
            heapq.heappush(queue, (next_g + h, h, next_g, neighbor))

    return SearchResult(None, math.inf, expanded_nodes)
