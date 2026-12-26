import math
import unittest
from itertools import pairwise

from drone_ai.astar import astar
from drone_ai.grid_map import RESOLUTION, GridMap
from drone_ai.waypoint import grid_path_to_waypoints, path_length, simplify_path


class WaypointTests(unittest.TestCase):
    def setUp(self):
        self.grid_map = GridMap()

    def test_keeps_turns_between_axial_and_diagonal_runs(self):
        original = ((2, 2), (3, 2), (4, 2), (5, 3), (6, 4), (6, 5), (6, 6))
        simplified = simplify_path(original)
        self.assertEqual(simplified, ((2, 2), (4, 2), (6, 4), (6, 6)))

        before = grid_path_to_waypoints(self.grid_map, original)
        after = grid_path_to_waypoints(self.grid_map, simplified)
        self.assertAlmostEqual(path_length(before), (4 + 2 * math.sqrt(2)) * RESOLUTION)
        self.assertAlmostEqual(path_length(after), path_length(before))

    def test_retains_reversal_on_the_same_line(self):
        original = ((3, 5), (4, 5), (5, 5), (4, 5), (3, 5))
        self.assertEqual(simplify_path(original), ((3, 5), (5, 5), (3, 5)))

    def test_straight_paths_reduce_to_endpoints(self):
        paths = [
            [(3, 3), (3, 4), (3, 5)],
            [(3, 3), (4, 3), (5, 3)],
            [(3, 3), (2, 4), (1, 5), (0, 6)],
        ]
        for original in paths:
            with self.subTest(original=original):
                snapshot = original.copy()
                self.assertEqual(simplify_path(original), (original[0], original[-1]))
                self.assertEqual(original, snapshot)

    def test_unavailable_empty_and_single_point_paths(self):
        for original in [None, (), []]:
            with self.subTest(original=original):
                self.assertEqual(simplify_path(original), ())
                self.assertEqual(grid_path_to_waypoints(self.grid_map, original), ())
        self.assertEqual(path_length(()), 0.0)

        original = ((0, 39),)
        self.assertEqual(simplify_path(original), original)
        waypoints = grid_path_to_waypoints(self.grid_map, original)
        self.assertEqual(waypoints, ((-4.75, 9.75),))
        self.assertEqual(path_length(waypoints), 0.0)

    def test_two_adjacent_points_are_preserved(self):
        original = ((39, 38), (39, 39))
        self.assertEqual(simplify_path(original), original)

    def test_waypoints_use_grid_cell_centers_and_bounds(self):
        nodes = ((0, 0), (10, 20), (39, 39))
        self.assertEqual(
            grid_path_to_waypoints(self.grid_map, nodes),
            ((-4.75, -9.75), (0.25, 0.25), (14.75, 9.75)),
        )
        for cell in [(-1, 0), (0, 40)]:
            with self.subTest(cell=cell), self.assertRaises(ValueError):
                grid_path_to_waypoints(self.grid_map, (cell,))

    def test_simplification_preserves_every_cell_of_an_astar_detour(self):
        self.grid_map.mark_rectangle(3.5, 4.5, -1.5, 1.5)
        inflated = self.grid_map.inflate()
        start = inflated.world_to_grid(0, 0)
        goal = inflated.world_to_grid(10, 0)
        result = astar(inflated, start, goal)
        self.assertIsNotNone(result.path)
        simplified = simplify_path(result.path)
        self.assertLess(len(simplified), len(result.path))

        restored = [simplified[0]]
        for (row, col), (end_row, end_col) in pairwise(simplified):
            dr, dc = end_row - row, end_col - col
            steps = max(abs(dr), abs(dc))
            step_row, step_col = dr // steps, dc // steps
            for i in range(1, steps + 1):
                restored.append((row + i * step_row, col + i * step_col))
        self.assertEqual(tuple(restored), result.path)
        waypoints = grid_path_to_waypoints(inflated, simplified)
        self.assertAlmostEqual(path_length(waypoints), result.cost * RESOLUTION)
