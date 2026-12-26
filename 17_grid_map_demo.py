"""Display a known occupancy map using OpenCV."""

import cv2

from drone_ai.grid_map_demo import build_demo_map, render_map


def main():
    cv2.imshow("DroneAI Grid Map", render_map(build_demo_map()))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
