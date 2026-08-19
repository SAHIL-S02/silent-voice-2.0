from collections import deque
import numpy as np


class SequenceBuffer:

    def __init__(self, sequence_length=30, feature_size=63):
        self.sequence_length = sequence_length
        self.feature_size = feature_size

        self.buffer = deque(
            maxlen=sequence_length
        )

    def add(self, features):
        """
        Add one frame of features.

        features:
            shape = (63,)
        """

        features = np.asarray(
            features,
            dtype=np.float32
        )

        if features.shape != (self.feature_size,):
            raise ValueError(
                f"Expected shape "
                f"({self.feature_size},), "
                f"got {features.shape}"
            )

        self.buffer.append(features)

    def is_ready(self):
        """
        Returns True when the sequence
        contains enough frames.
        """

        return len(self.buffer) == self.sequence_length

    def get_sequence(self):
        """
        Returns:

            shape = (sequence_length, feature_size)
        """

        if not self.is_ready():
            return None

        return np.stack(self.buffer)

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)