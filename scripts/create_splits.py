from collections import Counter

from src.data.dataset_splitter import DatasetSplitter


def print_distribution(name, files):

    labels = [
        file.split("\\")[-2]
        for file in files
    ]

    counts = Counter(labels)

    print()
    print(name)

    for label, count in sorted(
        counts.items()
    ):

        print(
            f"  {label:12s}: {count}"
        )

    print(
        f"  Total       : {len(files)}"
    )


def main():

    splitter = DatasetSplitter()

    splits = splitter.split()

    print()
    print("======================================")
    print(" Silent Voice 2.0 Dataset Split")
    print("======================================")

    print_distribution(
        "TRAIN",
        splits["train"]
    )

    print_distribution(
        "VALIDATION",
        splits["validation"]
    )

    print_distribution(
        "TEST",
        splits["test"]
    )

    print()
    print(
        "Saved: data/splits/splits.json"
    )


if __name__ == "__main__":
    main()