import cv2

from src.camera.camera import Camera
from src.vision.hand_tracker import HandTracker


def main():

    camera = Camera()
    tracker = HandTracker()

    print("Silent Voice 2.0 - Hand Tracker")
    print("Press Q to exit")

    while True:

        frame = camera.read()

        result = tracker.process(frame)

        # Draw detected hands
        if result.hand_landmarks:

            for hand_landmarks in result.hand_landmarks:

                h, w, _ = frame.shape

                points = []

                for landmark in hand_landmarks:

                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    points.append((x, y))

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                # Draw simple connections
                connections = [
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    (0, 9), (9, 10), (10, 11), (11, 12),
                    (0, 13), (13, 14), (14, 15), (15, 16),
                    (0, 17), (17, 18), (18, 19), (19, 20),
                    (5, 9), (9, 13), (13, 17)
                ]

                for a, b in connections:

                    cv2.line(
                        frame,
                        points[a],
                        points[b],
                        (0, 255, 0),
                        2
                    )

        cv2.imshow(
            "Silent Voice 2.0 - Hand Tracker",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()