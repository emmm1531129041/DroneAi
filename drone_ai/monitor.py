"""Render the depth view and handle monitor keyboard input."""

import cv2
import numpy as np


def show_monitor(depth, distances, action):
    depth = np.nan_to_num(depth, nan=50, posinf=50, neginf=50)
    normalized = (255 * (1 - np.clip(depth, 0, 50) / 50)).astype(np.uint8)
    frame = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    frame = cv2.resize(frame, (960, 540))

    for i, name in enumerate(["LEFT", "CENTER", "RIGHT"]):
        x = i * 320
        cv2.rectangle(frame, (x, 189), (x + 319, 297), (255, 255, 255), 2)
        cv2.putText(
            frame,
            f"{name}: {distances[i]:.2f}m",
            (x + 10, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2,
        )

    cv2.putText(
        frame, f"Action: {action}",
        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2,
    )
    cv2.imshow("DroneAI Monitor", frame)
    return cv2.waitKey(1) & 0xFF == ord("q")


def close_monitor():
    cv2.waitKey(0)
    cv2.destroyAllWindows()
