import math
import unittest

import numpy as np

from drone_ai.grid_map import GridMap


class GridMapTests(unittest.TestCase):
    def setUp(self):
        self.map = GridMap()

    def test_map_starts_free_with_forty_cells_per_axis(self):
        self.assertEqual(self.map.grid.shape, (40, 40))
        self.assertEqual(self.map.grid.dtype, np.dtype(bool))
        self.assertFalse(self.map.grid.any())

    def test_world_coordinates_use_x_as_row_and_y_as_column(self):
        self.assertEqual(self.map.world_to_grid(-5, -10), (0, 0))
        self.assertEqual(self.map.world_to_grid(0, 0), (10, 20))
        self.assertEqual(self.map.world_to_grid(10, 0), (30, 20))
        self.assertEqual(self.map.world_to_grid(-4.5, -9.5), (1, 1))
        self.assertEqual(self.map.world_to_grid(math.nextafter(0, -1), 0), (9, 20))
        self.assertEqual(
            self.map.world_to_grid(math.nextafter(15, -math.inf), math.nextafter(10, -math.inf)),
            (39, 39),
        )

    def test_grid_coordinates_return_centers(self):
        self.assertEqual(self.map.grid_to_world(0, 0), (-4.75, -9.75))
        self.assertEqual(self.map.grid_to_world(39, 39), (14.75, 9.75))
        self.assertEqual(self.map.grid_to_world(10, 20), (0.25, 0.25))
        for row in range(40):
            for col in range(40):
                self.assertEqual(self.map.world_to_grid(*self.map.grid_to_world(row, col)), (row, col))

    def test_world_coordinates_reject_out_of_bounds_and_nonfinite_values(self):
        for point in [(-5.01, 0), (15, 0), (0, -10.01), (0, 10), (math.nan, 0), (0, math.inf)]:
            with self.subTest(point=point), self.assertRaises(ValueError):
                self.map.world_to_grid(*point)

    def test_grid_indices_reject_negative_and_upper_bounds(self):
        for index in [(-1, 0), (0, -1), (40, 0), (0, 40)]:
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.map.grid_to_world(*index)
        with self.assertRaises(TypeError):
            self.map.grid_to_world(1.5, 0)

    def test_demo_rectangle_marks_exactly_twelve_cells(self):
        self.map.mark_rectangle(3.5, 4.5, -1.5, 1.5)
        expected = np.zeros((40, 40), dtype=bool)
        expected[17:19, 17:23] = True
        np.testing.assert_array_equal(self.map.grid, expected)

    def test_partial_cell_overlap_is_marked_even_without_cell_centers(self):
        self.map.mark_rectangle(0.49, 0.51, -0.01, 0.01)
        expected = np.zeros((40, 40), dtype=bool)
        expected[10:12, 19:21] = True
        np.testing.assert_array_equal(self.map.grid, expected)

    def test_rectangles_clip_to_map_and_accumulate(self):
        self.map.mark_rectangle(-6, -4.9, -11, -9.9)
        self.map.mark_rectangle(14.9, 16, 9.9, 11)
        expected = np.zeros((40, 40), dtype=bool)
        expected[0, 0] = expected[39, 39] = True
        np.testing.assert_array_equal(self.map.grid, expected)

    def test_edge_contact_and_zero_area_do_not_mark_cells(self):
        self.map.mark_rectangle(15, 16, -1, 1)
        self.map.mark_rectangle(-6, -5, -1, 1)
        self.map.mark_rectangle(0.25, 0.25, -1, 1)
        self.map.mark_rectangle(-1, 1, 0.25, 0.25)
        self.assertFalse(self.map.grid.any())

    def test_invalid_rectangle_bounds_are_rejected(self):
        for bounds in [(1, 0, 0, 1), (0, 1, 1, 0), (0, math.inf, 0, 1)]:
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                self.map.mark_rectangle(*bounds)
