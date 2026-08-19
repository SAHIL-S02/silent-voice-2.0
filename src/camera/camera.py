import cv2


class Camera:
    def __init__(self, camera_id=0, width=1280, height=720):
        self.camera_id = camera_id

        self.cap = cv2.VideoCapture(camera_id)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera")

    def read(self):
        success, frame = self.cap.read()

        if not success:
            raise RuntimeError("Could not read frame")

        return frame

    def release(self):
        self.cap.release()