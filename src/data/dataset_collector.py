from pathlib import Path
import csv
import numpy as np


class DatasetCollector:

    def __init__(
        self,
        dataset_dir="data/datasets",
        metadata_file="data/metadata.csv",
        sequence_length=30,
        feature_size=126
    ):
        self.dataset_dir = Path(dataset_dir)
        self.metadata_file = Path(metadata_file)

        self.sequence_length = sequence_length
        self.feature_size = feature_size

        self.dataset_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.metadata_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not self.metadata_file.exists():

            with open(
                self.metadata_file,
                "w",
                newline="",
                encoding="utf-8"
            ) as f:

                writer = csv.writer(f)

                writer.writerow([
                    "sequence_id",
                    "label",
                    "file",
                    "frames",
                    "features"
                ])

    def _next_id(self):

        existing_ids = []

        with open(
            self.metadata_file,
            "r",
            newline="",
            encoding="utf-8"
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:

                existing_ids.append(
                    int(row["sequence_id"])
                )

        if not existing_ids:
            return 0

        return max(existing_ids) + 1

    def save(self, label, sequence):

        sequence = np.asarray(
            sequence,
            dtype=np.float32
        )

        expected_shape = (
            self.sequence_length,
            self.feature_size
        )

        if sequence.shape != expected_shape:

            raise ValueError(
                f"Expected {expected_shape}, "
                f"got {sequence.shape}"
            )

        sequence_id = self._next_id()

        label_dir = (
            self.dataset_dir / label
        )

        label_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = (
            f"sequence_{sequence_id:05d}.npy"
        )

        path = label_dir / filename

        np.save(
            path,
            sequence
        )

        with open(
            self.metadata_file,
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                sequence_id,
                label,
                str(path),
                self.sequence_length,
                self.feature_size
            ])

        return path