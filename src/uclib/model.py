import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torch import nn, optim
from torch._tensor import Tensor
from torchinfo import ModelStatistics, summary
from tqdm import tqdm

from .data import UCDataLoader
from .logbook import UCLogBook


class UCModel:
    def __init__(self, model: nn.Module, criterion: nn.Module, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler | None, experiment_name: str) -> None:
        self.model: nn.Module = model
        self.criterion: nn.Module = criterion
        self.optimizer: optim.Optimizer = optimizer
        self.scheduler: optim.lr_scheduler.LRScheduler | None = scheduler
        self.logbook: UCLogBook = UCLogBook(self.model, experiment_name)

    def __process_epoch(self, loader: UCDataLoader, eval: bool = False) -> tuple[float, float, Tensor, Tensor]:
        self.model.train(not eval)

        n: int = loader.n
        device: torch.device = loader.device

        loss_sum: Tensor = torch.zeros(1, dtype=torch.float32, device=device)
        predictions: Tensor = torch.zeros(n, dtype=torch.uint8, device=device)
        targets: Tensor = torch.zeros(n, dtype=torch.uint8, device=device)

        with torch.set_grad_enabled(not eval):
            offset: int = 0
            for batch in loader:
                size: int = batch.size

                if not eval:
                    self.optimizer.zero_grad(set_to_none=True)

                outputs = self.model(batch.images)
                loss = self.criterion(outputs, batch.labels)

                if not eval:
                    loss.backward()
                    self.optimizer.step()

                loss_sum += loss.detach() * size

                predictions[offset:offset + size] = outputs.argmax(dim=1)
                targets[offset:offset + size] = batch.labels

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

    def train(self, num_epochs: int, train_loader: UCDataLoader, val_loader: UCDataLoader, class_names: np.ndarray) -> None:
        self.logbook.start()

        best_val_loss: float = float("inf")
        best_val_acc: float = float("-inf")

        best_val_preds: Tensor = torch.empty(0)
        best_val_targets: Tensor = torch.empty(0)

        global_metrics: np.ndarray = np.zeros((num_epochs, 2, 2))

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

            global_metrics[epoch] = np.array([[train_loss, train_acc], [val_loss, val_acc]])

        fig, ax = plt.subplots(figsize=(8, 8))
        ConfusionMatrixDisplay.from_predictions(
            best_val_targets.numpy(force=True),
            best_val_preds.numpy(force=True),
            cmap="Blues",
            display_labels=class_names,
            ax=ax
        )
        self.logbook.save_plot(fig, "best_val_acc_confusion_matrix")

        epochs = range(num_epochs)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for i, name in enumerate(['loss', 'accuracy']):
            cap: str = name.capitalize()
            axes[i].plot(epochs, global_metrics[:, 0, i], label=f'Train {cap}')
            axes[i].plot(epochs, global_metrics[:, 1, i], label=f'Validation {cap}')
            axes[i].set_title(f'Training and Validation {cap}')
            axes[i].set_xlabel('Epoch')
            axes[i].set_ylabel(cap)
            axes[i].legend()
            axes[i].grid(True)

        plt.tight_layout()

        self.logbook.save_plot(fig, "loss_acc_graphs")
        self.logbook.stop()

        self.model.load_state_dict(torch.load("best_acc.pth"))

    def predict(self, test_loader: UCDataLoader) -> Tensor:
        preds: Tensor = torch.zeros(test_loader.n, dtype=torch.uint8)

        self.model.eval()
        with torch.no_grad():
            offset: int = 0
            for batch in test_loader:
                preds[offset:offset + batch.size] = self.model(batch.images).argmax(dim=1)
                offset += batch.size

        return preds
