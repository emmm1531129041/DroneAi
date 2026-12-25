"""Display a known occupancy map using OpenCV."""

import cv2
import numpy as np

from drone_ai.grid_map import GridMap, RESOLUTION, X_MAX, X_MIN, Y_MAX, Y_MIN


def render_map(grid_map):
    cell_pixels = 14
    pixels_per_meter = cell_pixels / RESOLUTION
    width = grid_map.grid.shape[0] * cell_pixels
    height = grid_map.grid.shape[1] * cell_pixels
    left, top = 56, 48
    text_color = (36, 47, 58)
    occupied_color = (76, 95, 200)
    start_color = (83, 134, 26)
    goal_color = (166, 90, 0)

    def pixel(x, y):
        return left + round((x - X_MIN) * pixels_per_meter), top + round((Y_MAX - y) * pixels_per_meter)

    def label(text, position, color=text_color, size=0.48):
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    image = np.full((top + height + 70, left + width + 34, 3), 249, dtype=np.uint8)
    # Display X horizontally and larger Y values higher on the screen.
    cells = np.full((*grid_map.grid.T.shape, 3), 255, dtype=np.uint8)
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

    label("Known occupancy map", (left, 30), size=0.65)
    label("Y (m)", (10, top - 13))
    label("X (m)", (left + width // 2 - 17, top + height + 44))
    cv2.rectangle(image, (left + width - 113, 15), (left + width - 99, 29), occupied_color, -1)
    label("Occupied", (left + width - 91, 28))

    for point, name, color in [((0, 0), "Start (0, 0)", start_color),
                               ((10, 0), "Goal (10, 0)", goal_color)]:
        sx, sy = pixel(*point)
        cv2.circle(image, (sx, sy), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, (sx, sy), 5, color, -1, cv2.LINE_AA)
        label(name, (sx - 34, sy - 13), color)

    return image


def main():
    grid_map = GridMap()
    grid_map.mark_rectangle(3.5, 4.5, -1.5, 1.5)
    cv2.imshow("DroneAI Grid Map", render_map(grid_map))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
