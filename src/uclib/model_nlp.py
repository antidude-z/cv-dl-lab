from collections.abc import Sized
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torch import nn, optim
from torch._tensor import Tensor
from torch.utils.data import DataLoader
from torchinfo import ModelStatistics, summary
from tqdm import tqdm

from uclib import UCLogBook


class UCModelNLP:
    def __init__(self, model: nn.Module, criterion: nn.Module, optimizer: optim.Optimizer, scheduler: optim.lr_scheduler.LRScheduler | None, device: torch.device, experiment_name: str) -> None:
        self.model: nn.Module = model
        self.criterion: nn.Module = criterion
        self.optimizer: optim.Optimizer = optimizer
        self.scheduler: optim.lr_scheduler.LRScheduler | None = scheduler
        self.logbook: UCLogBook = UCLogBook(self.model, experiment_name)
        self.device: torch.device = device

    def __process_epoch(self, loader: DataLoader, eval: bool = False) -> tuple[float, float, Tensor, Tensor]:
        self.model.train(not eval)

        n: int = len(cast(Sized, loader.dataset))

        loss_sum: Tensor = torch.zeros(1, dtype=torch.float32, device=self.device)
        predictions: Tensor = torch.zeros(n, dtype=torch.uint8, device=self.device)
        targets: Tensor = torch.zeros(n, dtype=torch.uint8, device=self.device)

        with torch.set_grad_enabled(not eval):
            offset: int = 0
            for x, y in loader:
                y = y.squeeze(-1)
                size: int = len(y)

                if not eval:
                    self.optimizer.zero_grad(set_to_none=True)

                outputs = self.model(x)
                loss = self.criterion(outputs, y)

                if not eval:
                    loss.backward()
                    self.optimizer.step()

                loss_sum += loss.detach() * size

                predictions[offset:offset + size] = outputs.argmax(dim=1)
                targets[offset:offset + size] = y

                offset += size

        correct: Tensor = (predictions == targets).sum().float() / offset

        return (
            (loss_sum / offset).item(),
            correct.item(),
            predictions,
            targets
        )

    def __make_confusion_matrix(self, name: str, targets: Tensor, preds: Tensor, class_names: np.ndarray):
        fig, ax = plt.subplots(figsize=(8, 8))
        ConfusionMatrixDisplay.from_predictions(
            y_true=targets.numpy(force=True),
            y_pred=preds.numpy(force=True),
            cmap="Blues",
            display_labels=class_names,
            ax=ax
        )
        self.logbook.save_plot(figure=fig, name=f"{name}_confusion_matrix")

    def __macro_f1_score(self, preds: Tensor, targets: Tensor) -> float:
        num_classes: int = len(targets.unique())
        preds_oh: Tensor = nn.functional.one_hot(preds.view(-1).long(), num_classes).float()
        targets_oh: Tensor = nn.functional.one_hot(targets.view(-1).long(), num_classes).float()

        tp: Tensor = (preds_oh * targets_oh).sum(dim=0)
        fp: Tensor = (preds_oh * (1 - targets_oh)).sum(dim=0)
        fn: Tensor = ((1 - preds_oh) * targets_oh).sum(dim=0)

        return ((2 * tp) / (2 * tp + fp + fn)).mean().float().item()

    def summary(self) -> ModelStatistics:
        return summary(self.model)

    def train(self, num_epochs: int, train_loader: DataLoader, val_loader: DataLoader, class_names: np.ndarray) -> None:
        self.logbook.start()

        best_val_loss: float = float("inf")
        best_val_acc: float = float("-inf")
        best_val_f1: float = float("-inf")

        best_val_preds: Tensor = torch.empty(0)
        best_val_targets: Tensor = torch.empty(0)

        global_metrics: np.ndarray = np.zeros((num_epochs, 2, 3))

        for epoch in tqdm(range(num_epochs), desc="Training", unit="epoch", total=num_epochs):
            train_loss, train_acc, train_preds, train_targets = self.__process_epoch(train_loader)
            val_loss, val_acc, val_preds , val_targets = self.__process_epoch(val_loader, eval=True)

            train_f1 = self.__macro_f1_score(train_preds, train_targets)
            val_f1 = self.__macro_f1_score(val_preds, val_targets)

            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            elif isinstance(self.scheduler, optim.lr_scheduler.CosineAnnealingLR):
                self.scheduler.step()

            best_val_loss = min(best_val_loss, val_loss)
            best_val_acc = max(best_val_acc, val_acc)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_preds = val_preds
                best_val_targets = val_targets

                self.logbook.save_checkpoint('best')

            self.logbook.save_metrics(
                metrics={
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "train_f1": train_f1,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                    "best_val_loss": best_val_loss,
                    "best_val_acc": best_val_acc,
                    "best_val_f1": best_val_f1,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                },
                epoch=epoch
            )

            global_metrics[epoch] = np.array([[train_loss, train_acc, train_f1], [val_loss, val_acc, val_f1]])

        self.__make_confusion_matrix("best_val_f1", best_val_targets, best_val_preds, class_names)

        epochs = range(num_epochs)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        for i, name in enumerate(['loss', 'accuracy', 'f1']):
            cap: str = name.capitalize()
            ax = axes[i // 2][i % 2]

            ax.plot(epochs, global_metrics[:, 0, i], label=f'Train {cap}')
            ax.plot(epochs, global_metrics[:, 1, i], label=f'Validation {cap}')
            ax.set_title(f'Training and Validation {cap}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(cap)
            ax.legend()
            ax.grid(True)

        plt.tight_layout()

        self.logbook.save_plot(figure=fig, name="training_graphs")
        self.logbook.stop(checkpoint="best")

    def predict(self, test_loader: DataLoader, class_names: np.ndarray) -> None:
        self.logbook.start(suffix='test', continue_previous=True)

        test_loss, test_acc, test_preds , test_targets = self.__process_epoch(test_loader, eval=True)

        self.__make_confusion_matrix("test", test_targets, test_preds, class_names)
        self.logbook.save_metrics(
            metrics={
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_f1": self.__macro_f1_score(test_preds, test_targets)
            },
            epoch=1
        )
        self.logbook.stop()
