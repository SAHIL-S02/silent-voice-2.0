import numpy as np

from src.data.sequence_buffer import SequenceBuffer


class GestureSequence:

    def __init__(
        self,
        sequence_length=30,
        feature_size=126
    ):
        self.buffer = SequenceBuffer(
            sequence_length=sequence_length,
            feature_size=feature_size
        )

    def add(self, features):
        self.buffer.add(features)

    def ready(self):
        return self.buffer.is_ready()

    def get(self):
        return self.buffer.get_sequence()

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)