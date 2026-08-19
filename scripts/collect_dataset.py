import time

import cv2
import numpy as np

from src.camera.camera import Camera
from src.vision.hand_tracker import HandTracker
from src.features.normalizer import LandmarkNormalizer
from src.data.gesture_sequence import GestureSequence
from src.data.dataset_collector import DatasetCollector


LABELS = {
    ord("h"): "hello",
    ord("y"): "yes",
    ord("n"): "no",
    ord("t"): "thank_you",
}

SEQUENCE_LENGTH = 30
FEATURE_SIZE = 126
TARGET_FPS = 30

COUNTDOWN_SECONDS = 3


def draw_text(frame, text, position=(20, 40), scale=1.0):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )


def main():

    camera = Camera()
    tracker = HandTracker()
    normalizer = LandmarkNormalizer()

    collector = DatasetCollector()

    state = "IDLE"

    current_label = None
    sequence = None

    countdown_start = None
    recording_start = None

    next_sample_time = None

    print()
    print("========================================")
    print(" Silent Voice 2.0 Dataset Collector")
    print("========================================")
    print()
    print("H = Hello")
    print("Y = Yes")
    print("N = No")
    print("T = Thank You")
    print("Q = Quit")
    print()

    while True:

        frame = camera.read()

        result = tracker.process(frame)

        hand_detected = (
            len(result.hand_landmarks) > 0
        )

        # ==================================================
        # IDLE
        # ==================================================

        if state == "IDLE":

            draw_text(
                frame,
                "Ready - H/Y/N/T",
                (20, 40)
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key in LABELS:

                current_label = LABELS[key]

                print(
                    f"\nSelected: {current_label}"
                )

                state = "WAITING"

        # ==================================================
        # WAITING FOR HAND
        # ==================================================

        elif state == "WAITING":

            draw_text(
                frame,
                f"{current_label}: Show hand",
                (20, 40)
            )

            if hand_detected:

                countdown_start = time.perf_counter()

                state = "COUNTDOWN"

        # ==================================================
        # COUNTDOWN
        # ==================================================

        elif state == "COUNTDOWN":

            elapsed = (
                time.perf_counter()
                - countdown_start
            )

            remaining = (
                COUNTDOWN_SECONDS
                - int(elapsed)
            )

            draw_text(
                frame,
                f"{current_label}: {remaining}",
                (20, 50),
                1.5
            )

            if elapsed >= COUNTDOWN_SECONDS:

                sequence = GestureSequence(
                    sequence_length=SEQUENCE_LENGTH,
                    feature_size=FEATURE_SIZE
                )

                recording_start = (
                    time.perf_counter()
                )

                next_sample_time = (
                    recording_start
                )

                state = "RECORDING"

                print(
                    f"Recording {current_label}..."
                )

        # ==================================================
        # RECORDING
        # ==================================================

        elif state == "RECORDING":

            now = time.perf_counter()

            frame_interval = 1.0 / TARGET_FPS

            if now >= next_sample_time:

                features = (
                    normalizer
                    .extract_both_hands(result)
                )

                sequence.add(features)

                next_sample_time += frame_interval

            progress = len(sequence)

            draw_text(
                frame,
                f"Recording: "
                f"{current_label} "
                f"{progress}/{SEQUENCE_LENGTH}",
                (20, 40)
            )

            if not hand_detected:

                draw_text(
                    frame,
                    "WARNING: HAND LOST",
                    (20, 80),
                    0.8
                )

            if sequence.ready():

                state = "VALIDATING"

        # ==================================================
        # VALIDATING
        # ==================================================

        elif state == "VALIDATING":

            data = sequence.get()

            valid = True

            # Basic shape check
            if data.shape != (
                SEQUENCE_LENGTH,
                FEATURE_SIZE
            ):
                valid = False

            # Check for NaN / infinity
            if not np.isfinite(data).all():
                valid = False

            # Make sure something was detected
            if np.count_nonzero(data) == 0:
                valid = False

            if valid:

                path = collector.save(
                    current_label,
                    data
                )

                print(
                    f"Saved: {path}"
                )

            else:

                print(
                    f"Rejected sequence: "
                    f"{current_label}"
                )

            current_label = None
            sequence = None

            state = "IDLE"

        # ==================================================
        # DISPLAY
        # ==================================================

        cv2.imshow(
            "Silent Voice 2.0 - Dataset Collector",
            frame
        )

        # Handle Q globally
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    tracker.close()
    camera.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()