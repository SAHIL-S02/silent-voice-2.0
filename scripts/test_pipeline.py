import cv2

from src.camera.camera import Camera
from src.vision.hand_tracker import HandTracker
from src.features.normalizer import LandmarkNormalizer
from src.data.gesture_sequence import GestureSequence


def main():

    camera = Camera()
    tracker = HandTracker()
    normalizer = LandmarkNormalizer()

    sequence = GestureSequence(
        sequence_length=30,
        feature_size=126
    )

    print("Silent Voice 2.0 - Core Pipeline")
    print("Press Q to exit")

    while True:

        frame = camera.read()

        result = tracker.process(frame)

        features = normalizer.extract_both_hands(
            result
        )

        sequence.add(features)

        status = (
            "READY"
            if sequence.ready()
            else f"{len(sequence)}/30"
        )

        cv2.putText(
            frame,
            f"Sequence: {status}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Silent Voice 2.0",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if sequence.ready():

        data = sequence.get()

        print()
        print("Sequence created!")
        print("Shape:", data.shape)
        print("Expected: (30, 126)")

    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()