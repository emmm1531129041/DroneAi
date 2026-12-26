import math
import unittest

import numpy as np

from drone_ai.astar import astar
from drone_ai.grid_map import GridMap


class InflationTests(unittest.TestCase):
    def setUp(self):
        self.grid_map = GridMap()

    def test_defaults_add_one_cell_in_all_directions(self):
        self.grid_map.grid[10, 20] = True
        inflated = self.grid_map.inflate()
        expected = np.zeros((40, 40), dtype=bool)
        expected[0, :] = expected[-1, :] = True
        expected[:, 0] = expected[:, -1] = True
        expected[9:12, 19:22] = True
        np.testing.assert_array_equal(inflated.grid, expected)

    def test_rounds_up_fractional_cells_and_blocks_a_matching_edge_band(self):
        self.grid_map.grid[10, 20] = True
        inflated = self.grid_map.inflate(drone_radius=0.5, safety_margin=0.01)
        expected = np.ones((40, 40), dtype=bool)
        expected[2:-2, 2:-2] = False
        expected[8:13, 18:23] = True
        np.testing.assert_array_equal(inflated.grid, expected)

    def test_boundary_obstacle_does_not_wrap_to_opposite_edge(self):
        self.grid_map.grid[0, 20] = True
        inflated = self.grid_map.inflate()
        self.assertTrue(inflated.grid[1, 19:22].all())
        self.assertFalse(inflated.grid[-2, 19:22].any())
        self.assertIsNone(astar(inflated, (0, 10), (10, 10)).path)

    def test_zero_radius_copies_the_map_without_adding_a_boundary_band(self):
        self.grid_map.grid[0, 20] = self.grid_map.grid[10, 20] = True
        inflated = self.grid_map.inflate(drone_radius=0, safety_margin=0)
        np.testing.assert_array_equal(inflated.grid, self.grid_map.grid)
        self.assertFalse(np.shares_memory(inflated.grid, self.grid_map.grid))

    def test_inflation_closes_a_two_cell_opening_with_free_endpoints(self):
        self.grid_map.grid[20, :] = True
        self.grid_map.grid[20, 19:21] = False
        start, goal = (10, 20), (30, 20)
        self.assertIsNotNone(astar(self.grid_map, start, goal).path)

        inflated = self.grid_map.inflate()
        self.assertTrue(inflated.grid[20, :].all())
        self.assertFalse(inflated.grid[start])
        self.assertFalse(inflated.grid[goal])
        self.assertIsNone(astar(inflated, start, goal).path)

    def test_inflation_preserves_source_and_allocates_independent_storage(self):
        self.grid_map.mark_rectangle(3.5, 4.5, -1.5, 1.5)
        original = self.grid_map.grid.copy()
        inflated = self.grid_map.inflate()
        np.testing.assert_array_equal(self.grid_map.grid, original)
        self.assertFalse(np.shares_memory(inflated.grid, self.grid_map.grid))

        inflated.grid.fill(False)
        np.testing.assert_array_equal(self.grid_map.grid, original)

    def test_exterior_can_cover_the_entire_map(self):
        inflated = self.grid_map.inflate(drone_radius=1e300, safety_margin=0)
        self.assertTrue(inflated.grid.all())

    def test_invalid_radius_or_margin_is_rejected(self):
        for radius, margin in [(-0.1, 0.2), (0.3, -0.1), (math.inf, 0), (0, math.nan)]:
            with self.subTest(radius=radius, margin=margin), self.assertRaises(ValueError):
                self.grid_map.inflate(drone_radius=radius, safety_margin=margin)
