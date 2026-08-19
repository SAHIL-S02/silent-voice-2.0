from torch.utils.data import DataLoader

from src.data.gesture_dataset import GestureDataset


def main():

    dataset = GestureDataset(
        split="train"
    )

    print("Dataset size:", len(dataset))

    print(
        "Labels:",
        dataset.label_to_index
    )

    if len(dataset) == 0:
        print("Dataset is empty.")
        return

    x, y = dataset[0]

    print(
        "Single sample:",
        x.shape,
        y.item()
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True
    )

    batch_x, batch_y = next(
        iter(loader)
    )

    print(
        "Batch X:",
        batch_x.shape
    )

    print(
        "Batch Y:",
        batch_y.shape
    )


if __name__ == "__main__":
    main()