import cv2

from src.camera.camera import Camera
from src.vision.hand_tracker import HandTracker


def main():

    camera = Camera()
    tracker = HandTracker()

    print("Show your hand to the camera.")
    print("Press Q to quit.")

    while True:

        frame = camera.read()

        result = tracker.process(frame)

        if result.hand_landmarks:

            print("\nHands detected:", len(result.hand_landmarks))

            for i, handedness in enumerate(result.handedness):

                print(
                    f"Hand {i}:",
                    handedness
                )

        cv2.imshow(
            "Hand Debug",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
    