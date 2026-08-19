from pathlib import Path

import torch


def save_checkpoint(
    model,
    optimizer,
    epoch,
    val_loss,
    val_accuracy,
    path="models/best_model.pt"
):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict":
                model.state_dict(),
            "optimizer_state_dict":
                optimizer.state_dict(),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        },
        path
    )

    print(
        f"Checkpoint saved: {path}"
    )