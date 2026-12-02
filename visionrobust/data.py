"""Dataset splitting and deterministic training views."""

import hashlib
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

from .corruptions import LEVELS, corrupt, image_rng

ARCHIVE_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
CIFAR10.url = ARCHIVE_URL


def dataset(root, train):
    return CIFAR10(root=str(Path(root)), train=train, download=True)


def training_indices(labels, validation_size, split_seed, train_limit=None):
    train, val = train_test_split(np.arange(len(labels)), test_size=validation_size,
                                  random_state=split_seed, stratify=labels)
    if train_limit is not None and train_limit < len(train):
        train = stratified_subset(train, labels, train_limit, split_seed + 1)
    return np.sort(train), np.sort(val)


def stratified_subset(indices, labels, size, seed):
    if size is None or size == len(indices):
        return np.sort(indices)
    selected, _ = train_test_split(indices, train_size=size, random_state=seed,
                                   stratify=np.asarray(labels)[indices])
    return np.sort(selected)


def index_digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


class TrainingView(Dataset):
    def __init__(self, images, labels, indices, seed, probability, max_severity):
        self.images = images
        self.labels = np.asarray(labels)
        self.indices = indices
        self.seed = seed
        self.probability = probability
        self.max_severity = max_severity
        self.epoch = 0

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        image = self.images[index]
        # Shared crop/flip draws are independent of targeted corruption draws.
        base_rng = image_rng(self.seed + 101 * self.epoch, int(index))
        row, col = base_rng.integers(0, 9, size=2)
        image = np.pad(image, ((4, 4), (4, 4), (0, 0)), mode="reflect")
        image = image[row:row + 32, col:col + 32]
        if base_rng.random() < 0.5:
            image = image[:, ::-1]
        aug_rng = image_rng(self.seed + 101 * self.epoch + 1_000_003, int(index))
        if self.probability and aug_rng.random() < self.probability:
            kind = aug_rng.choice(tuple(LEVELS))
            severity = int(aug_rng.integers(1, self.max_severity + 1))
            image = corrupt(image, kind, severity, aug_rng)
        return np.ascontiguousarray(image), int(self.labels[index])
