"""A fixed-size occupancy grid indexed by X row and Y column."""

import math
import operator

import numpy as np

X_MIN, X_MAX = -5.0, 15.0
Y_MIN, Y_MAX = -10.0, 10.0
RESOLUTION = 0.5
DEFAULT_DRONE_RADIUS = 0.3
DEFAULT_SAFETY_MARGIN = 0.2

_X_EDGES = np.arange(X_MIN, X_MAX + RESOLUTION, RESOLUTION)
_Y_EDGES = np.arange(Y_MIN, Y_MAX + RESOLUTION, RESOLUTION)


class GridMap:
    """Store known free cells as False and occupied cells as True."""

    def __init__(self):
        self.grid = np.zeros((_X_EDGES.size - 1, _Y_EDGES.size - 1), dtype=bool)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Map a point to (row, column), raising ValueError outside the map."""
        if not (X_MIN <= x < X_MAX and Y_MIN <= y < Y_MAX):
            raise ValueError(f"World point outside the map: ({x}, {y})")

        row = int(np.searchsorted(_X_EDGES, x, side="right")) - 1
        col = int(np.searchsorted(_Y_EDGES, y, side="right")) - 1
        return row, col

    def grid_to_world(self, row: int, col: int) -> tuple[float, float]:
        """Return the center (x, y) of a cell, raising ValueError out of bounds."""
        row, col = operator.index(row), operator.index(col)
        if not (0 <= row < self.grid.shape[0] and 0 <= col < self.grid.shape[1]):
            raise ValueError(f"Grid index outside the map: ({row}, {col})")

        return X_MIN + (row + 0.5) * RESOLUTION, Y_MIN + (col + 0.5) * RESOLUTION

    def mark_rectangle(
        self, x_min: float, x_max: float, y_min: float, y_max: float
    ) -> None:
        """Mark cells with positive-area overlap with a world-space rectangle."""
        if not np.all(np.isfinite((x_min, x_max, y_min, y_max))):
            raise ValueError("Rectangle bounds must be finite")
        if x_min > x_max or y_min > y_max:
            raise ValueError("Rectangle bounds must be in increasing order")
        if x_min == x_max or y_min == y_max:
            return

        rows = (_X_EDGES[:-1] < x_max) & (_X_EDGES[1:] > x_min)
        cols = (_Y_EDGES[:-1] < y_max) & (_Y_EDGES[1:] > y_min)
        self.grid[np.ix_(rows, cols)] = True

    def inflate(
        self,
        drone_radius: float = DEFAULT_DRONE_RADIUS,
        safety_margin: float = DEFAULT_SAFETY_MARGIN,
    ) -> "GridMap":
        """Return a new map with square inflation and an occupied exterior.

        Both distances are in meters. The radius in cells is the ceiling of
        their sum divided by the resolution. The same radius blocks a band
        along each map edge. A zero radius returns an independent copy.
        """
        if not all(math.isfinite(value) and value >= 0 for value in (drone_radius, safety_margin)):
            raise ValueError("Drone radius and safety margin must be finite and nonnegative")

        distance = drone_radius + safety_margin
        # Once the edge bands meet, a larger kernel cannot affect any cells.
        cells = math.ceil(min(distance / RESOLUTION, min(self.grid.shape) / 2))
        padded = np.pad(self.grid, cells, constant_values=True)
        width = 2 * cells + 1
        neighborhoods = np.lib.stride_tricks.sliding_window_view(padded, (width, width))

        inflated = GridMap()
        inflated.grid[:] = neighborhoods.any(axis=(-2, -1))
        return inflated
