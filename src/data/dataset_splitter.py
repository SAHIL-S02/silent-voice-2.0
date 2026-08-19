from pathlib import Path
import json

import numpy as np
from sklearn.model_selection import train_test_split


class DatasetSplitter:

    def __init__(
        self,
        dataset_dir="data/datasets",
        output_dir="data/splits",
        seed=42
    ):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.seed = seed

    def collect_files(self):

        files = []
        labels = []

        if not self.dataset_dir.exists():
            raise ValueError(
                f"Dataset directory does not exist: "
                f"{self.dataset_dir}"
            )

        for label_dir in sorted(
            self.dataset_dir.iterdir()
        ):

            if not label_dir.is_dir():
                continue

            for file in sorted(
                label_dir.glob("*.npy")
            ):

                try:

                    data = np.load(
                        file,
                        mmap_mode="r"
                    )

                    if data.shape != (30, 126):
                        continue

                except Exception:
                    continue

                files.append(str(file))
                labels.append(label_dir.name)

        return files, labels

    def split(
        self,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15
    ):

        if not np.isclose(
            train_ratio + val_ratio + test_ratio,
            1.0
        ):
            raise ValueError(
                "Split ratios must sum to 1"
            )

        files, labels = self.collect_files()

        if not files:
            raise ValueError(
                "No valid sequences found."
            )

        # --------------------------------------------------
        # Check class sizes
        # --------------------------------------------------

        class_counts = {}

        for label in labels:
            class_counts[label] = (
                class_counts.get(label, 0) + 1
            )

        min_count = min(
            class_counts.values()
        )

        # --------------------------------------------------
        # Small dataset
        #
        # Not enough samples for proper
        # train/validation/test stratification.
        # --------------------------------------------------

        if min_count < 7:

            print(
                "\nWARNING:"
            )

            print(
                "Dataset is too small for a "
                "proper stratified 70/15/15 split."
            )

            print(
                "Creating a training-only split."
            )

            train_files = files

            splits = {
                "train": train_files,
                "validation": [],
                "test": []
            }

        else:

            # --------------------------------------------------
            # Train vs temporary
            # --------------------------------------------------

            train_files, temp_files, train_labels, temp_labels = (
                train_test_split(
                    files,
                    labels,
                    test_size=(1 - train_ratio),
                    random_state=self.seed,
                    stratify=labels
                )
            )

            # --------------------------------------------------
            # Validation vs test
            # --------------------------------------------------

            relative_test_ratio = (
                test_ratio /
                (val_ratio + test_ratio)
            )

            val_files, test_files, _, _ = (
                train_test_split(
                    temp_files,
                    temp_labels,
                    test_size=relative_test_ratio,
                    random_state=self.seed,
                    stratify=temp_labels
                )
            )

            splits = {
                "train": train_files,
                "validation": val_files,
                "test": test_files
            }

        # --------------------------------------------------
        # Save
        # --------------------------------------------------

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_file = (
            self.output_dir / "splits.json"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                splits,
                f,
                indent=4
            )

        return splits