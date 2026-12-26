import heapq
import math
import unittest

import numpy as np

from drone_ai.astar import SearchResult, astar, octile_distance
from drone_ai.grid_map import GridMap


def dijkstra_cost(occupied, start, goal):
    """Reference shortest-path cost without the A* heuristic or search helpers."""
    rows, cols = occupied.shape
    pending = [(0.0, start)]
    settled = set()

    while pending:
        cost, cell = heapq.heappop(pending)
        if cell in settled:
            continue
        if cell == goal:
            return cost
        settled.add(cell)

        row, col = cell
        for next_row in range(max(0, row - 1), min(rows, row + 2)):
            for next_col in range(max(0, col - 1), min(cols, col + 2)):
                neighbor = next_row, next_col
                if neighbor in settled or occupied[neighbor]:
                    continue
                if occupied[row, next_col] or occupied[next_row, col]:
                    continue
                step_cost = math.hypot(next_row - row, next_col - col)
                heapq.heappush(pending, (cost + step_cost, neighbor))

    return math.inf


class AStarTests(unittest.TestCase):
    def setUp(self):
        self.grid_map = GridMap()

    def assert_legal_path(self, result, start, goal):
        self.assertIsNotNone(result.path)
        self.assertEqual(result.path[0], start)
        self.assertEqual(result.path[-1], goal)

        grid = self.grid_map.grid
        for row, col in result.path:
            self.assertTrue(0 <= row < grid.shape[0] and 0 <= col < grid.shape[1])
            self.assertFalse(grid[row, col])

        cost = 0.0
        for (row, col), (next_row, next_col) in zip(result.path, result.path[1:]):
            dr, dc = next_row - row, next_col - col
            self.assertEqual(max(abs(dr), abs(dc)), 1)
            if dr and dc:
                self.assertFalse(grid[row, next_col])
                self.assertFalse(grid[next_row, col])
            cost += math.hypot(dr, dc)
        self.assertAlmostEqual(cost, result.cost)

    def test_octile_distance_and_shortest_path_on_empty_grid(self):
        start, goal = (3, 4), (8, 7)
        expected = 2 + 3 * math.sqrt(2)
        self.assertAlmostEqual(octile_distance(start, goal), expected)
        result = astar(self.grid_map, start, goal)
        self.assert_legal_path(result, start, goal)
        self.assertAlmostEqual(result.cost, expected)

    def test_demo_wall_requires_an_optimal_detour(self):
        self.grid_map.mark_rectangle(3.5, 4.5, -1.5, 1.5)
        start = self.grid_map.world_to_grid(0, 0)
        goal = self.grid_map.world_to_grid(10, 0)
        result = astar(self.grid_map, start, goal)
        self.assert_legal_path(result, start, goal)
        self.assertGreater(result.cost, octile_distance(start, goal))
        self.assertAlmostEqual(result.cost, dijkstra_cost(self.grid_map.grid, start, goal))

    def test_either_blocked_side_prevents_a_direct_diagonal(self):
        start, goal = (0, 0), (1, 1)
        for obstacle in [(0, 1), (1, 0)]:
            with self.subTest(obstacle=obstacle):
                self.grid_map.grid.fill(False)
                self.grid_map.grid[obstacle] = True
                result = astar(self.grid_map, start, goal)
                self.assert_legal_path(result, start, goal)
                self.assertEqual(result.cost, 2.0)

    def test_touching_obstacles_block_the_only_exit(self):
        self.grid_map.grid[0, 1] = self.grid_map.grid[1, 0] = True
        result = astar(self.grid_map, (0, 0), (1, 1))
        self.assertEqual(result, SearchResult(None, math.inf, 1))

    def test_no_path_when_a_wall_divides_the_map(self):
        self.grid_map.grid[20, :] = True
        start, goal = (2, 3), (38, 36)
        result = astar(self.grid_map, start, goal)
        self.assertIsNone(result.path)
        self.assertGreater(result.expanded_nodes, 1)
        self.assertEqual(result.cost, dijkstra_cost(self.grid_map.grid, start, goal))
        self.assertEqual(result.cost, math.inf)

    def test_stale_queue_entries_do_not_count_as_expansions(self):
        grid = self.grid_map.grid
        grid.fill(True)
        grid[:3, :3] = False
        goal = (4, 1)
        grid[goal] = False

        # The heuristic leads to improved scores for already queued cells.
        # All nine reachable cells should still be expanded exactly once.
        self.assertEqual(astar(self.grid_map, (0, 0), goal), SearchResult(None, math.inf, 9))

    def test_out_of_bounds_and_occupied_endpoints(self):
        valid = (0, 0)
        self.grid_map.grid[2, 2] = True
        for invalid in [(-1, 0), (0, -1), (40, 0), (0, 40), (2, 2)]:
            with self.subTest(invalid=invalid):
                expected = SearchResult(None, math.inf, 0)
                self.assertEqual(astar(self.grid_map, invalid, valid), expected)
                self.assertEqual(astar(self.grid_map, valid, invalid), expected)
                self.assertEqual(astar(self.grid_map, invalid, invalid), expected)

    def test_identical_free_endpoints(self):
        cell = (4, 8)
        self.assertEqual(astar(self.grid_map, cell, cell), SearchResult((cell,), 0.0, 1))

    def test_matches_dijkstra_on_seeded_obstacle_maps(self):
        rng = np.random.default_rng(18)
        start, goal = (2, 3), (35, 32)
        for density in [0.10, 0.18, 0.25, 0.33]:
            with self.subTest(density=density):
                grid = self.grid_map.grid
                grid[:] = rng.random(grid.shape) < density
                grid[start] = grid[goal] = False
                expected = dijkstra_cost(grid, start, goal)
                result = astar(self.grid_map, start, goal)
                if math.isinf(expected):
                    self.assertIsNone(result.path)
                else:
                    self.assert_legal_path(result, start, goal)
                self.assertAlmostEqual(result.cost, expected)
