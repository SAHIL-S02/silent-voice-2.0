from pathlib import Path

import numpy as np


DATASET_DIR = Path("data/datasets")


def main():

    if not DATASET_DIR.exists():
        print("Dataset directory does not exist.")
        return

    total = 0

    print()
    print("======================================")
    print(" Silent Voice 2.0 Dataset Validation")
    print("======================================")
    print()

    for label_dir in sorted(DATASET_DIR.iterdir()):

        if not label_dir.is_dir():
            continue

        files = sorted(
            label_dir.glob("*.npy")
        )

        valid = 0
        invalid = 0

        for file in files:

            try:
                data = np.load(file)

                if data.shape != (30, 126):
                    print(
                        f"[INVALID SHAPE] {file} "
                        f"{data.shape}"
                    )
                    invalid += 1
                    continue

                if data.dtype != np.float32:
                    print(
                        f"[INVALID DTYPE] {file} "
                        f"{data.dtype}"
                    )
                    invalid += 1
                    continue

                if not np.isfinite(data).all():
                    print(
                        f"[INVALID VALUES] {file}"
                    )
                    invalid += 1
                    continue

                valid += 1

            except Exception as e:

                print(
                    f"[ERROR] {file}: {e}"
                )

                invalid += 1

        total += valid

        print(
            f"{label_dir.name:12s} "
            f"valid={valid:3d} "
            f"invalid={invalid:3d}"
        )

    print()
    print("--------------------------------------")
    print(f"Total valid sequences: {total}")
    print("--------------------------------------")


if __name__ == "__main__":
    main()