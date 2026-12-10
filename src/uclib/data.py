from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch._tensor import Tensor
from torchvision.transforms import v2
from torchvision.transforms.functional import pil_to_tensor

from .augment import Letterbox


class StorageType(Enum):
    DISK = 0
    RAM = 1
    GPU = 2

@dataclass
class Batch:
    size: int
    images: Tensor
    has_labels: bool = False
    labels: Tensor = field(default_factory=lambda: torch.empty(0))

    def __post_init__(self):
        if self.labels.numel() == 0:
            self.labels: Tensor = torch.zeros(self.size)

class UCDataset:
    def __init__(self, img_dir: Path | str, csv_path: Path | str | None = None, storage_type: StorageType = StorageType.DISK, letterbox: Letterbox | None = None) -> None:
        self.storage_type: StorageType = storage_type
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_device: torch.device = self.device if self.storage_type is StorageType.GPU else torch.device('cpu')
        self.letterbox: Letterbox | None = letterbox

        if csv_path is None:
            self.data: pd.DataFrame = pd.DataFrame(columns=['file_name'])
            
            for file in Path(img_dir).rglob('*'):
                if file.suffix in {'.jpg', '.jpeg', '.png'}:
                    self.data.loc[len(self)] = [str(file.absolute())]
        else:
            self.data: pd.DataFrame = pd.read_csv(csv_path).drop_duplicates('file_name')

        if self.storage_type is not StorageType.DISK:
            images: list[Tensor] = list(self.__gather_images())
            self.__images: Tensor = torch.stack(images).to(self.storage_device)

    def __len__(self) -> int:
        return self.data.shape[0]

    def __handle_idx(self, idx: Tensor | None) -> Tensor:
        if idx is None:
            return torch.arange(end=len(self), device=self.storage_device)

        return idx

    def __gather_images(self, idx: Tensor | None = None) -> Iterator[Tensor]:
        idx: Tensor = self.__handle_idx(idx)

        for file in self.data['file_name'].iloc[idx.numpy(force=True)]:
            image: Image.Image = Image.open(file).convert("RGB")
            image_tensor: Tensor = pil_to_tensor(image) / 255.0

            if self.letterbox is not None:
                image_tensor = self.letterbox(image_tensor)

            yield image_tensor

    def __getitem__(self, idx: Tensor | None = None) -> Batch:
        idx: Tensor = self.__handle_idx(idx)

        if self.storage_type is not StorageType.DISK:
            images: Tensor = self.__images[idx].to(self.device)
        else:
            images: Tensor = torch.stack(tensors=list(self.__gather_images(idx))).to(self.device)

        return Batch(size=images.size(dim=0), images=images)

    def calculate_normalization(self, idx: Tensor | None) -> tuple[Tensor, Tensor]:
        idx: Tensor = self.__handle_idx(idx)

        if self.storage_type is not StorageType.DISK:
            mean: Tensor = self.__images[idx].mean(dim=(0, 2, 3))
            std: Tensor = self.__images[idx].std(dim=(0, 2, 3))

            return mean, std

        channel_sum: Tensor = torch.zeros(3, device=self.storage_device)
        channel_sum_sq: Tensor = torch.zeros_like(channel_sum)
        pixel_count = 0

        for img in self.__gather_images(idx):
            channel_sum += img.sum(dim=(1, 2))
            channel_sum_sq += img.square().sum(dim=(1, 2))

            pixel_count += img.shape[1] * img.shape[2]

        mean: Tensor = channel_sum / pixel_count
        variance: Tensor = channel_sum_sq / pixel_count - mean.square()
        std: Tensor = variance.clamp(min=0).sqrt()

        return mean, std

class UCLabeledDataset(UCDataset):
    def __init__(self, img_dir: Path | str, csv_path: Path | str, storage_type: StorageType = StorageType.DISK, letterbox: Letterbox | None = None) -> None:
        super().__init__(img_dir, csv_path, storage_type, letterbox)

        self.classes: np.ndarray = self.data["class"].unique()
        self.num_classes: int = len(self.classes)
        self.labels: np.ndarray = np.arange(self.num_classes)

        self.class_to_label: dict[str, int] = dict(zip(self.classes, self.labels))
        self.label_to_class: dict[int, str] = dict(enumerate(self.classes))

        if 'labels' not in self.data.columns:
            self.data['labels'] = self.data["class"].map(self.class_to_label)
            
        # Labels must be stored either in GPU memory or RAM. DISK mode falls back to RAM.
        self.__label_data: Tensor = torch.tensor(self.data['labels'].to_numpy(), device=self.storage_device)

    def __getitem__(self, idx: Tensor | None = None) -> Batch:
        batch: Batch = super().__getitem__(idx)
        batch.has_labels = True

        if idx is None:
            batch.labels = self.__label_data.to(self.device)
        else:
            batch.labels = self.__label_data[idx].to(self.device)

        return batch

    def train_test_split(self, test_size: float) -> tuple[Tensor, Tensor]:
        _train_idx, _test_idx = train_test_split(
            np.arange(len(self)), 
            test_size=test_size, 
            stratify=self.data['labels'], 
            random_state=42
        )

        train_idx: Tensor = torch.tensor(_train_idx, device=self.storage_device)
        test_idx: Tensor = torch.tensor(_test_idx, device=self.storage_device)

        return train_idx, test_idx

class UCDataLoader:
    def __init__(self, dataset: UCDataset, batch_size: int, idx: Tensor | None = None, transform: v2.Transform | None = None, permute: bool = False, drop_last: bool = True) -> None:
        self.__dataset: UCDataset = dataset
        self.batch_size: int = batch_size
        self.transform: v2.Transform | None = transform
        self.permute: bool = permute
        self.drop_last: bool = drop_last
        self.device: torch.device = self.__dataset.device

        if idx is not None:
            self.idx: Tensor = idx
        else:
            self.idx: Tensor = torch.arange(end=len(self.__dataset), device=self.__dataset.storage_device)

        self.n: int = self.idx.numel()
        
    def __iter__(self) -> Iterator[Batch]:
        if self.permute:
            perm: Tensor = torch.randperm(self.n, device=self.__dataset.storage_device)
            order: Tensor = self.idx[perm]
        else:
            order: Tensor = self.idx

        batches: tuple[Tensor, ...] = torch.split(order, self.batch_size)

        if self.drop_last and batches and batches[-1].numel() < self.batch_size:
            batches = batches[:-1]

        for batch_indices in batches:
            batch: Batch = self.__dataset[batch_indices]

            if self.transform is not None:
                batch.images = self.transform(batch.images)

            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return self.n // self.batch_size

        return (self.n + self.batch_size - 1) // self.batch_size
