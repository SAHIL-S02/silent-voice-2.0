import argparse

import cv2
import numpy as np


CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]


def draw_hand(frame, features, center_x, center_y):

    points_3d = features.reshape(21, 3)

    # Check if this hand is missing
    if np.allclose(points_3d, 0):
        return

    points = []

    scale = 300

    for x, y, z in points_3d:

        px = int(center_x + x * scale)
        py = int(center_y + y * scale)

        points.append((px, py))

        cv2.circle(
            frame,
            (px, py),
            6,
            (0, 255, 0),
            -1
        )

    for a, b in CONNECTIONS:

        cv2.line(
            frame,
            points[a],
            points[b],
            (255, 255, 255),
            2
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("file")

    args = parser.parse_args()

    sequence = np.load(args.file)

    print("Sequence shape:", sequence.shape)
    print("Min:", sequence.min())
    print("Max:", sequence.max())

    frame_index = 0

    while True:

        frame = np.zeros(
            (720, 1280, 3),
            dtype=np.uint8
        )

        data = sequence[frame_index]

        left = data[:63]
        right = data[63:]

        draw_hand(
            frame,
            left,
            350,
            360
        )

        draw_hand(
            frame,
            right,
            900,
            360
        )

        cv2.putText(
            frame,
            f"Frame {frame_index + 1}/30",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Silent Voice 2.0 - Replay",
            frame
        )

        key = cv2.waitKey(100) & 0xFF

        if key == ord("q"):
            break

        if key == ord(" "):
            frame_index += 1

            if frame_index >= 30:
                frame_index = 0

        elif key == ord("r"):
            frame_index = 0

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()