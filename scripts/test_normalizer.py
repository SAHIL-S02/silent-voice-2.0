import cv2
import numpy as np

from src.camera.camera import Camera
from src.vision.hand_tracker import HandTracker
from src.features.normalizer import LandmarkNormalizer


def main():

    camera = Camera()
    tracker = HandTracker()
    normalizer = LandmarkNormalizer()

    print("Silent Voice 2.0 - Normalization Test")
    print("Press Q to exit")

    while True:

        frame = camera.read()

        result = tracker.process(frame)

        if result.hand_landmarks:

            for hand_index, landmarks in enumerate(
                result.hand_landmarks
            ):

                features = normalizer.flatten(
                    landmarks
                )

                print(
                    f"Hand {hand_index}: "
                    f"shape={features.shape} "
                    f"min={features.min():.3f} "
                    f"max={features.max():.3f}"
                )

                # Only print the first detected hand
                break

        cv2.imshow(
            "Silent Voice 2.0",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()