import cv2
import numpy as np

from src.camera.camera import Camera
from src.vision.hand_tracker import HandTracker
from src.features.normalizer import LandmarkNormalizer


def main():

    camera = Camera()
    tracker = HandTracker()
    normalizer = LandmarkNormalizer()

    print("Show your hand.")
    print("Press Q to quit.")

    while True:

        frame = camera.read()

        result = tracker.process(frame)

        if result.hand_landmarks:

            print("\n--- Detection ---")

            for i, (landmarks, handedness) in enumerate(
                zip(
                    result.hand_landmarks,
                    result.handedness
                )
            ):

                print(
                    "Hand:",
                    handedness[0].category_name
                )

                print(
                    "Raw wrist:",
                    landmarks[0].x,
                    landmarks[0].y,
                    landmarks[0].z
                )

                print(
                    "Raw landmark 8:",
                    landmarks[8].x,
                    landmarks[8].y,
                    landmarks[8].z
                )

                features = normalizer.flatten(
                    landmarks
                )

                print(
                    "Normalized shape:",
                    features.shape
                )

                print(
                    "Normalized first 9:",
                    features[:9]
                )

                print(
                    "Non-zero:",
                    np.count_nonzero(features)
                )

        cv2.imshow(
            "Debug Features",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    