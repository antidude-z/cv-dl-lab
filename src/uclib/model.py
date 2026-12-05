import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torch import nn, optim
from torch._tensor import Tensor
from torchinfo import ModelStatistics, summary
from tqdm import tqdm

from .data import UCDataLoader
from .logbook import UCLogBook


class UCModel:
    def __init__(self, model: nn.Module, criterion: nn.Module, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler) -> None:
        self.model: nn.Module = model
        self.criterion: nn.Module = criterion
        self.optimizer: optim.Optimizer = optimizer
        self.scheduler: optim.lr_scheduler.LRScheduler = scheduler

        self.logbook: UCLogBook = UCLogBook(self.model)

    def __process_epoch(self, loader: UCDataLoader, eval: bool = False) -> tuple[float, float, Tensor, Tensor]:
        self.model.train(not eval)

        n: int = loader.n
        device: torch.device = loader.dataset.device

        loss_sum: Tensor = torch.zeros(1, dtype=torch.float32, device=device)
        predictions: Tensor = torch.zeros(n, dtype=torch.uint8, device=device)
        targets: Tensor = torch.zeros(n, dtype=torch.uint8, device=device)

        with torch.set_grad_enabled(not eval):
            offset: int = 0
            for images, labels, size in loader:
                if not eval:
                    self.optimizer.zero_grad(set_to_none=True)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                if not eval:
                    loss.backward()
                    self.optimizer.step()

                loss_sum += loss.detach() * size

                predictions[offset:offset + size] = outputs.argmax(dim=1)
                targets[offset:offset + size] = labels

                offset += size

        correct: Tensor = (predictions == targets).sum().float() / n

        return (
            (loss_sum / n).item(),
            correct.item(),
            predictions,
            targets
        )

    def summary(self, input_size: list[int]) -> ModelStatistics:
        return summary(self.model, input_size)

    def train(self, num_epochs: int, train_loader: UCDataLoader, val_loader: UCDataLoader) -> None:
        self.logbook.start()

        best_val_loss: float = float("inf")
        best_val_acc: float = float("-inf")

        best_val_preds: Tensor = torch.empty(0)
        best_val_targets: Tensor = torch.empty(0)

        global_metrics = {metric: [] for metric in ['train_loss', 'train_acc', 'val_loss', 'val_acc']}

        for epoch in tqdm(range(num_epochs), desc="Training", unit="epoch", total=num_epochs):
            train_loss, train_acc, _, _ = self.__process_epoch(train_loader)
            val_loss, val_acc, val_preds , val_targets = self.__process_epoch(val_loader, eval=True)

            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            elif isinstance(self.scheduler, optim.lr_scheduler.CosineAnnealingLR):
                self.scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss

                self.logbook.save_checkpoint('best_loss')

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_preds = val_preds
                best_val_targets = val_targets

                self.logbook.save_checkpoint('best_acc')

            self.logbook.save_metrics(
                metrics={
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                },
                epoch=epoch
            )

            global_metrics['train_loss'].append(train_loss)
            global_metrics['train_acc'].append(train_acc)
            global_metrics['val_loss'].append(val_loss)
            global_metrics['val_acc'].append(val_acc)

        fig, ax = plt.subplots(figsize=(8, 8))
        ConfusionMatrixDisplay.from_predictions(
            best_val_targets.numpy(force=True),
            best_val_preds.numpy(force=True),
            cmap="Blues",
            display_labels=train_loader.dataset.classes,
            ax=ax
        )
        self.logbook.save_plot(fig, "best_val_acc_confusion_matrix")

        epochs = range(num_epochs)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(epochs, global_metrics['train_loss'], label='Train Loss')
        axes[0].plot(epochs, global_metrics['val_loss'], label='Validation Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        axes[1].plot(epochs, global_metrics['train_acc'], label='Train Accuracy')
        axes[1].plot(epochs, global_metrics['val_acc'], label='Validation Accuracy')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()

        self.logbook.save_plot(fig, "loss_acc_graphs")
        self.logbook.stop()

    def evaluate(self, eval_loader: UCDataLoader) -> None:
        self.logbook.start('evaluate', continue_previous=True)

        test_loss, test_acc, preds, targets = self.__process_epoch(eval_loader, eval=True)

        self.logbook.save_metrics(metrics={"test_loss": test_loss, "test_acc": test_acc}, epoch=1)

        fig, ax = plt.subplots(figsize=(8, 8))
        ConfusionMatrixDisplay.from_predictions(
            targets.numpy(force=True),
            preds.numpy(force=True),
            cmap="Blues",
            display_labels=eval_loader.dataset.classes,
            ax=ax
        )

        self.logbook.save_plot(fig, "eval_confusion_matrix")
        self.logbook.stop()
