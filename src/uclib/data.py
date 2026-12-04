from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch._tensor import Tensor
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor


class UCTestImageDataset:
    def __init__(self, img_dir: Path | str) -> None:
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.filenames: list[str] = []

        image_data: list[Tensor] = []  # Stored in CPU
        for filename in Path(img_dir).iterdir():
            image: Image.Image = Image.open(filename).convert("RGB")
            image_data.append(pil_to_tensor(image))
            self.filenames.append(filename.name)

        # Move image tensors to GPU
        self.images: Tensor = torch.stack(image_data).to(self.device) / 255.0

    def __len__(self) -> int:
        return self.images.numel()

class UCImageDataset:
    def __init__(self, img_dir: Path | str, csv_path: Path | str) -> None:
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.__data: pd.DataFrame = pd.read_csv(csv_path)

        self.classes: np.ndarray = self.__data["class"].unique()
        self.num_classes: int = len(self.classes)
        self.labels: np.ndarray = np.arange(self.num_classes)

        class_to_label: dict[str, int] = dict(zip(self.classes, self.labels))
        self.label_to_class: dict[int, str] = dict(enumerate(self.classes))

        label_data: list[int] = self.__data["class"].map(class_to_label)
        self.__label_data: Tensor = torch.tensor(label_data, device=self.device)

        image_data: list[Tensor] = []  # Stored in CPU
        for filename in self.__data["file_name"]:
            image: Image.Image = Image.open(Path(img_dir) / filename).convert("RGB")
            image_data.append(pil_to_tensor(image))

        # Move image tensors to GPU
        self.__image_data: Tensor = torch.stack(image_data).to(self.device) / 255.0

    def __len__(self) -> int:
        return self.__label_data.numel()

    def get_batch(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        return self.__image_data[indices], self.__label_data[indices]

    def train_test_split(self, test_size: float) -> tuple[Tensor, Tensor]:
        _train_idx, _test_idx = train_test_split(
            np.arange(len(self)), 
            test_size=test_size, 
            stratify=self.__label_data.numpy(force=True), 
            random_state=42
        )

        train_idx: Tensor = torch.tensor(_train_idx, device=self.device)
        test_idx: Tensor = torch.tensor(_test_idx, device=self.device)

        return train_idx, test_idx

    def calculate_normalization(self, train_idx: Tensor) -> tuple[Tensor, Tensor]:
        mean: Tensor = self.__image_data[train_idx].mean(dim=(0, 2, 3))
        std: Tensor = self.__image_data[train_idx].std(dim=(0, 2, 3))

        return mean, std

class UCDataLoader:
    def __init__(self, dataset: UCImageDataset, idx: Tensor, batch_size: int, transform: v2.Transform | None = None, permute: bool = False, drop_last: bool = True) -> None:
        self.dataset: UCImageDataset = dataset
        self.idx: Tensor = idx
        self.batch_size: int = batch_size
        self.transform: v2.Transform | None = transform
        self.permute: bool = permute
        self.drop_last: bool = drop_last

        self.n: int = self.idx.numel()

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor, int]]:
        if self.permute:
            perm: Tensor = torch.randperm(self.n, device=self.dataset.device)
            order: Tensor = self.idx[perm]
        else:
            order: Tensor = self.idx

        batches: tuple[Tensor, ...] = torch.split(order, self.batch_size)

        if self.drop_last and batches and batches[-1].numel() < self.batch_size:
            batches = batches[:-1]

        for batch_indices in batches:
            images, labels = self.dataset.get_batch(batch_indices)

            if self.transform is not None:
                images = self.transform(images)

            yield images, labels, labels.size(dim=0)

    def __len__(self) -> int:
        if self.drop_last:
            return self.n // self.batch_size

        return (self.n + self.batch_size - 1) // self.batch_size
