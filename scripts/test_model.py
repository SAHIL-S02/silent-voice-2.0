import torch

from src.models.lstm_classifier import LSTMClassifier


def main():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = LSTMClassifier(
        input_size=126,
        hidden_size=128,
        num_layers=2,
        num_classes=4
    ).to(device)

    x = torch.randn(
        4,
        30,
        126,
        device=device
    )

    output = model(x)

    print("Device:", device)
    print("Input:", x.shape)
    print("Output:", output.shape)
    print("GPU:", torch.cuda.get_device_name(0)
          if torch.cuda.is_available()
          else "CPU")


if __name__ == "__main__":
    main()