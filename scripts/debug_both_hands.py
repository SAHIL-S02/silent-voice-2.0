import cv2
import numpy as np

from src.camera.camera import Camera
from src.vision.hand_tracker import HandTracker
from src.features.normalizer import LandmarkNormalizer


def main():

    camera = Camera()
    tracker = HandTracker()
    normalizer = LandmarkNormalizer()

    print("Show one or both hands.")
    print("Press Q to quit.")

    while True:

        frame = camera.read()

        result = tracker.process(frame)

        features = normalizer.extract_both_hands(
            result
        )

        left = features[:63]
        right = features[63:]

        print(
            f"Hands={len(result.hand_landmarks):1d} | "
            f"Left nonzero={np.count_nonzero(left):2d} | "
            f"Right nonzero={np.count_nonzero(right):2d} | "
            f"Total={np.count_nonzero(features):3d}"
        )

        cv2.imshow(
            "Feature Debug",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()