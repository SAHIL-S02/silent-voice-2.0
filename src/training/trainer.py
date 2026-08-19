import torch

from src.training.metrics import accuracy


class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device,
        learning_rate=1e-3
    ):

        self.model = model

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = device

        self.criterion = (
            torch.nn.CrossEntropyLoss()
        )

        self.optimizer = (
            torch.optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=1e-4
            )
        )

    def train_epoch(self):

        self.model.train()

        total_loss = 0.0
        total_accuracy = 0.0
        batches = 0

        for x, y in self.train_loader:

            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()

            logits = self.model(x)

            loss = self.criterion(
                logits,
                y
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0
            )

            self.optimizer.step()

            total_loss += loss.item()

            total_accuracy += accuracy(
                logits,
                y
            )

            batches += 1

        return (
            total_loss / batches,
            total_accuracy / batches
        )

    @torch.no_grad()
    def validate(self):

        self.model.eval()

        total_loss = 0.0
        total_accuracy = 0.0
        batches = 0

        for x, y in self.val_loader:

            x = x.to(self.device)
            y = y.to(self.device)

            logits = self.model(x)

            loss = self.criterion(
                logits,
                y
            )

            total_loss += loss.item()

            total_accuracy += accuracy(
                logits,
                y
            )

            batches += 1

        return (
            total_loss / batches,
            total_accuracy / batches
        )