import torch


def accuracy(logits, targets):
    """
    Calculate classification accuracy.
    """

    predictions = torch.argmax(
        logits,
        dim=1
    )

    correct = (
        predictions == targets
    ).sum().item()

    total = targets.size(0)

    return correct / total