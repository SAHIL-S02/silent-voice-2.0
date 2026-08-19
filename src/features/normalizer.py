import numpy as np


class LandmarkNormalizer:

    def normalize_hand(self, landmarks):
        """
        Normalize 21 MediaPipe hand landmarks.

        Returns:
            (21, 3)
        """

        points = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks],
            dtype=np.float32
        )

        # Wrist becomes origin
        points = points - points[0]

        # Scale normalization
        distances = np.linalg.norm(points, axis=1)
        scale = np.max(distances)

        if scale > 1e-6:
            points = points / scale

        return points

    def flatten(self, landmarks):
        """
        Convert 21x3 landmarks to 63 features.
        """

        return self.normalize_hand(
            landmarks
        ).flatten()

    def extract_both_hands(self, result):
        """
        Fixed representation:

        Left hand  -> 63
        Right hand -> 63

        Missing hand -> zeros

        Returns:
            (126,)
        """

        left = np.zeros(
            63,
            dtype=np.float32
        )

        right = np.zeros(
            63,
            dtype=np.float32
        )

        if not result.hand_landmarks:
            return np.concatenate(
                [left, right]
            )

        for landmarks, handedness_list in zip(
            result.hand_landmarks,
            result.handedness
        ):

            features = self.flatten(
                landmarks
            )

            handedness = (
                handedness_list[0]
                .category_name
                .lower()
            )

            if handedness == "left":

                left = features

            elif handedness == "right":

                right = features

        return np.concatenate(
            [left, right]
        )