import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor


def _build_loader(dataset, batch_size, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


class _TensorBatchLoader:
    def __init__(self, images: torch.Tensor, labels: torch.Tensor, batch_size: int):
        self.images = images
        self.labels = labels
        self.batch_size = int(batch_size)
        self.dataset = TensorDataset(images, labels)

    def __len__(self):
        return math.ceil(self.images.shape[0] / self.batch_size)

    def __iter__(self):
        for start in range(0, self.images.shape[0], self.batch_size):
            end = start + self.batch_size
            yield self.images[start:end], self.labels[start:end]


def build_imagenetc_loader(
    data_dir,
    corruption,
    severity,
    batch_size,
    n_examples,
    num_workers=4,
):
    root = Path(data_dir) / "ImageNet-C" / corruption / str(severity)
    data_path = root / "data.pt"
    label_path = root / "label.pt"

    if data_path.is_file() and label_path.is_file():
        images = torch.load(data_path, map_location="cpu")[:n_examples]
        labels = torch.load(label_path, map_location="cpu")[:n_examples]
        return _TensorBatchLoader(images, labels, batch_size=batch_size)
    if root.is_dir():
        dataset = ImageFolder(root, transform=ToTensor())
        if n_examples < len(dataset):
            dataset = Subset(dataset, range(n_examples))
        return _build_loader(dataset, batch_size, num_workers)
    raise FileNotFoundError(
        f"ImageNet-C data not found at {root}. Expected data.pt/label.pt or class folders."
    )
