import cv2

from src.camera.camera import Camera
from src.vision.hand_tracker import HandTracker
from src.features.normalizer import LandmarkNormalizer


def main():

    camera = Camera()
    tracker = HandTracker()
    normalizer = LandmarkNormalizer()

    print("Silent Voice 2.0 - Feature Extraction")
    print("Press Q to exit")

    while True:

        frame = camera.read()

        result = tracker.process(frame)

        features = normalizer.extract_both_hands(result)

        detected = len(result.hand_landmarks)

        print(
            f"Hands: {detected} | "
            f"Features: {features.shape}"
        )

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