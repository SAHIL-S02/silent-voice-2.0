import torch
from torch.utils.data import DataLoader

from src.data.gesture_dataset import GestureDataset
from src.data.gesture_vocabulary import GestureVocabulary

from src.models.lstm_classifier import LSTMClassifier

from src.training.trainer import Trainer
from src.training.checkpoint import save_checkpoint


def main():

    # ==========================================
    # Configuration
    # ==========================================

    BATCH_SIZE = 16
    EPOCHS = 50
    LEARNING_RATE = 1e-3

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device
    )

    # ==========================================
    # Vocabulary
    # ==========================================

    vocabulary = GestureVocabulary()

    print(
        "Classes:",
        vocabulary.name_to_id
    )

    # ==========================================
    # Dataset
    # ==========================================

    train_dataset = GestureDataset(
        split="train",
        vocabulary=vocabulary
    )

    val_dataset = GestureDataset(
        split="validation",
        vocabulary=vocabulary
    )

    if len(train_dataset) == 0:

        raise RuntimeError(
            "Training dataset is empty."
        )

    if len(val_dataset) == 0:

        raise RuntimeError(
            "Validation dataset is empty. "
            "Collect more data before training."
        )

    # ==========================================
    # DataLoader
    # ==========================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # ==========================================
    # Model
    # ==========================================

    model = LSTMClassifier(
        input_size=126,
        hidden_size=128,
        num_layers=2,
        num_classes=vocabulary.num_classes,
        dropout=0.3
    ).to(device)

    # ==========================================
    # Trainer
    # ==========================================

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=LEARNING_RATE
    )

    best_val_accuracy = 0.0

    # ==========================================
    # Training
    # ==========================================

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_accuracy = (
            trainer.train_epoch()
        )

        val_loss, val_accuracy = (
            trainer.validate()
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            save_checkpoint(
                model,
                trainer.optimizer,
                epoch,
                val_loss,
                val_accuracy
            )

    print()
    print(
        "Best validation accuracy:",
        best_val_accuracy
    )


if __name__ == "__main__":
    main()