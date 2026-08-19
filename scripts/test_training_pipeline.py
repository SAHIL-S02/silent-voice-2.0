import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_classifier import LSTMClassifier


def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # Synthetic dataset
    X = torch.randn(
        32,
        30,
        126,
        dtype=torch.float32
    )

    y = torch.randint(
        0,
        4,
        (32,),
        dtype=torch.long
    )

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True
    )

    model = LSTMClassifier(
        input_size=126,
        hidden_size=128,
        num_layers=2,
        num_classes=4,
        dropout=0.3
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3
    )

    model.train()

    for batch_x, batch_y in loader:

        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        logits = model(batch_x)

        loss = criterion(
            logits,
            batch_y
        )

        loss.backward()

        optimizer.step()

        print(
            "Input :", batch_x.shape
        )

        print(
            "Output:",
            logits.shape
        )

        print(
            "Loss  :",
            loss.item()
        )

        break

    print()
    print("Training pipeline: OK")


if __name__ == "__main__":
    main()