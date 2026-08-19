import numpy as np

from src.data.sequence_buffer import SequenceBuffer


def main():

    buffer = SequenceBuffer(
        sequence_length=30,
        feature_size=63
    )

    for i in range(35):

        features = np.full(
            63,
            i,
            dtype=np.float32
        )

        buffer.add(features)

        print(
            f"Frame {i + 1:02d} | "
            f"Buffer: {len(buffer):02d} | "
            f"Ready: {buffer.is_ready()}"
        )

    sequence = buffer.get_sequence()

    print()
    print("Sequence shape:", sequence.shape)
    print("First frame value:", sequence[0][0])
    print("Last frame value:", sequence[-1][0])


if __name__ == "__main__":
    main()