import cv2

from src.camera.camera import Camera


def main():
    camera = Camera()

    print("Camera started.")
    print("Press Q to exit.")

    while True:
        frame = camera.read()

        cv2.imshow("Silent Voice 2.0 - Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()