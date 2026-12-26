"""Shared scene and OpenCV rendering for the offline grid demos."""

import cv2
import numpy as np

from .grid_map import GridMap, RESOLUTION, X_MAX, X_MIN, Y_MAX, Y_MIN


DEMO_START = (0, 0)
DEMO_GOAL = (10, 0)


def build_demo_map():
    grid_map = GridMap()
    grid_map.mark_rectangle(3.5, 4.5, -1.5, 1.5)
    return grid_map


def render_map(
    grid_map,
    path=None,
    *,
    inflated_map=None,
    title="Known occupancy map",
    markers=(),
    marker_label="Waypoints",
):
    """Draw the demo map with an optional grid path and world-space markers."""
    cell_pixels = 14
    pixels_per_meter = cell_pixels / RESOLUTION
    width = grid_map.grid.shape[0] * cell_pixels
    height = grid_map.grid.shape[1] * cell_pixels
    left, top = 56, 48
    text_color = (36, 47, 58)
    occupied_color = (76, 95, 200)
    inflated_color = (159, 205, 245)
    start_color = (83, 134, 26)
    goal_color = (166, 90, 0)

    def pixel(x, y):
        return left + round((x - X_MIN) * pixels_per_meter), top + round((Y_MAX - y) * pixels_per_meter)

    def label(text, position, color=text_color, size=0.48):
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    image = np.full((top + height + 70, left + width + 34, 3), 249, dtype=np.uint8)
    # Display X horizontally and larger Y values higher on the screen.
    cells = np.full((*grid_map.grid.T.shape, 3), 255, dtype=np.uint8)
    if inflated_map is not None:
        added_cells = inflated_map.grid & ~grid_map.grid
        cells[np.flipud(added_cells.T)] = inflated_color
    cells[np.flipud(grid_map.grid.T)] = occupied_color
    image[top:top + height, left:left + width] = cv2.resize(
        cells, (width, height), interpolation=cv2.INTER_NEAREST
    )

    for x in range(left, left + width + 1, cell_pixels):
        cv2.line(image, (x, top), (x, top + height), (223, 227, 230), 1)
    for y in range(top, top + height + 1, cell_pixels):
        cv2.line(image, (left, y), (left + width, y), (223, 227, 230), 1)
    cv2.rectangle(image, (left, top), (left + width, top + height), text_color, 1)

    for x in range(int(X_MIN), int(X_MAX) + 1, 5):
        sx, sy = pixel(x, Y_MIN)
        label(str(x), (sx - 8, sy + 20))
    for y in range(int(Y_MIN), int(Y_MAX) + 1, 5):
        sx, sy = pixel(X_MIN, y)
        label(str(y), (sx - 38, sy + 5))

    label(title, (left, 30), size=0.65)
    label("Y (m)", (10, top - 13))
    label("X (m)", (left + width // 2 - 17, top + height + 44))
    cv2.rectangle(image, (left + width - 113, 15), (left + width - 99, 29), occupied_color, -1)
    label("Occupied", (left + width - 91, 28))

    legend_x = left + width - 208
    if inflated_map is not None:
        cv2.rectangle(image, (legend_x, 15), (legend_x + 14, 29), inflated_color, -1)
        label("Inflated", (legend_x + 22, 28))
        legend_x -= 75

    if path:
        path_color = (171, 80, 123)
        points = np.array([pixel(*grid_map.grid_to_world(*cell)) for cell in path], dtype=np.int32)
        cv2.polylines(image, [points], False, path_color, 2, cv2.LINE_AA)
        for point in (points[0], points[-1]):
            cv2.circle(image, tuple(point), 3, path_color, -1, cv2.LINE_AA)
        cv2.line(image, (legend_x, 23), (legend_x + 15, 23), path_color, 2, cv2.LINE_AA)
        label("Path", (legend_x + 22, 28))

    if markers:
        marker_color = (33, 145, 224)
        for point in markers:
            center = pixel(*point)
            cv2.circle(image, center, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(image, center, 3, marker_color, -1, cv2.LINE_AA)
        marker_x = legend_x - 107
        cv2.circle(image, (marker_x + 7, 23), 4, marker_color, -1, cv2.LINE_AA)
        label(marker_label, (marker_x + 22, 28))

    for point, name, color in [(DEMO_START, "Start", start_color),
                               (DEMO_GOAL, "Goal", goal_color)]:
        sx, sy = pixel(*point)
        cv2.circle(image, (sx, sy), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, (sx, sy), 5, color, -1, cv2.LINE_AA)
        label(f"{name} {point}", (sx - 34, sy - 13), color)

    return image
