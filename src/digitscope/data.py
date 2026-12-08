"""Datasets, stratified splits, handwriting augmentations, and Outlier Exposure."""

from __future__ import annotations

import itertools
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets, transforms

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# 1-indexed EMNIST(split="letters") classes that look like digits 1 and 0: I=9, L=12, O=15
EXCLUDED_EMNIST_LETTER_IDS = {9, 12, 15}


def default_num_workers() -> int:
    """Return 0 on Windows (avoids subprocess spawn overhead) and 2 on Linux/Colab."""
    return 0 if os.name == "nt" else 2


def set_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class RandomStrokeMorphology:
    """Randomly thin (erode) or thicken (dilate) [1, 28, 28] strokes in [0, 1]."""

    def __init__(self, p: float = 0.45) -> None:
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return tensor
        x = tensor.unsqueeze(0)  # [1, 1, 28, 28]
        if random.random() < 0.5:
            # Dilate (thicker pen stroke)
            out = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        else:
            # Erode (thinner pen stroke)
            out = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
        # Blend partially so thinning never erases delicate strokes completely
        alpha = random.uniform(0.35, 0.85)
        return (alpha * out.squeeze(0) + (1.0 - alpha) * tensor).clamp(0.0, 1.0)


class RandomGaussianNoise:
    """Add subtle sensor/canvas noise in [0, 1] pixel space."""

    def __init__(self, p: float = 0.3, std: float = 0.04) -> None:
        self.p = p
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return tensor
        return (tensor + torch.randn_like(tensor) * self.std).clamp(0.0, 1.0)


def get_eval_transform() -> transforms.Compose:
    """Standard deterministic MNIST normalization transform."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])


def get_hardened_train_transform() -> transforms.Compose:
    """Handwriting domain-shift augmentations (tilt, shift, zoom, shear, stroke width, noise)."""
    return transforms.Compose([
        transforms.RandomAffine(
            degrees=28,
            translate=(0.12, 0.12),
            scale=(0.80, 1.20),
            shear=12,
            fill=0,
        ),
        transforms.ToTensor(),
        RandomStrokeMorphology(p=0.45),
        RandomGaussianNoise(p=0.30, std=0.04),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])


def stratified_split_indices(
    targets: torch.Tensor,
    val_total: int = 6_000,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Deterministic stratified train/val index split preserving exact class proportions."""
    num_classes = int(targets.max().item()) + 1
    total = len(targets)
    class_indices = [
        (targets == c).nonzero(as_tuple=True)[0]
        for c in range(num_classes)
    ]
    exact_val = [len(idx) * (val_total / total) for idx in class_indices]
    val_counts = [int(v) for v in exact_val]
    remainder = val_total - sum(val_counts)
    for c in sorted(
        range(num_classes),
        key=lambda c: exact_val[c] - val_counts[c],
        reverse=True,
    )[:remainder]:
        val_counts[c] += 1

    gen = torch.Generator().manual_seed(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for idx, n_val in zip(class_indices, val_counts):
        perm = idx[torch.randperm(len(idx), generator=gen)].tolist()
        val_indices.extend(perm[:n_val])
        train_indices.extend(perm[n_val:])
    return train_indices, val_indices


class ProceduralOutlierDataset(Dataset):
    """Generates non-digit doodles (smileys, crosses, boxes, grids, scribbles) on the fly."""

    def __init__(self, size: int = 12_000, seed: int = 42) -> None:
        self.size = size
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def _draw_line(self, img: np.ndarray, x0: float, y0: float, x1: float, y1: float, w: float = 1.2) -> None:
        steps = max(2, int(max(abs(x1 - x0), abs(y1 - y0)) * 2))
        xs = np.linspace(x0, x1, steps)
        ys = np.linspace(y0, y1, steps)
        yy, xx = np.ogrid[:28, :28]
        for x, y in zip(xs, ys):
            mask = (xx - x) ** 2 + (yy - y) ** 2 <= w * w
            img[mask] = np.maximum(img[mask], 0.95)

    def _draw_circle(
        self,
        img: np.ndarray,
        cx: float,
        cy: float,
        r: float,
        thickness: float = 1.1,
        filled: bool = False,
        arc_range: tuple[float, float] | None = None,
    ) -> None:
        yy, xx = np.mgrid[:28, :28]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        if filled:
            mask = dist <= r
        else:
            mask = np.abs(dist - r) <= thickness
        if arc_range is not None:
            angles = np.arctan2(yy - cy, xx - cx)
            lo, hi = arc_range
            mask = mask & (angles >= lo) & (angles <= hi)
        img[mask] = np.maximum(img[mask], 0.95)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + idx * 7919)
        img = np.zeros((28, 28), dtype=np.float32)
        kind = idx % 5

        if kind == 0:
            # Smiley face (classic OOD trap for digit CNNs)
            cx = float(rng.uniform(12.5, 15.5))
            cy = float(rng.uniform(12.5, 15.5))
            r = float(rng.uniform(8.0, 10.5))
            self._draw_circle(img, cx, cy, r, thickness=1.0)
            self._draw_circle(img, cx - r * 0.35, cy - r * 0.25, 1.3, filled=True)
            self._draw_circle(img, cx + r * 0.35, cy - r * 0.25, 1.3, filled=True)
            self._draw_circle(img, cx, cy + r * 0.05, r * 0.55, thickness=1.0, arc_range=(0.35, 2.75))
        elif kind == 1:
            # X / star / cross
            cx = float(rng.uniform(12.0, 16.0))
            cy = float(rng.uniform(12.0, 16.0))
            r = float(rng.uniform(6.0, 10.0))
            n_rays = int(rng.integers(2, 5))
            base_ang = float(rng.uniform(0, np.pi))
            for k in range(n_rays):
                ang = base_ang + k * (np.pi / n_rays)
                self._draw_line(
                    img,
                    cx - r * np.cos(ang),
                    cy - r * np.sin(ang),
                    cx + r * np.cos(ang),
                    cy + r * np.sin(ang),
                    w=1.1,
                )
        elif kind == 2:
            # Box / triangle / polygon
            x0, x1 = float(rng.uniform(4, 9)), float(rng.uniform(19, 24))
            y0, y1 = float(rng.uniform(4, 9)), float(rng.uniform(19, 24))
            self._draw_line(img, x0, y0, x1, y0)
            self._draw_line(img, x1, y0, x1, y1)
            self._draw_line(img, x1, y1, x0, y1)
            self._draw_line(img, x0, y1, x0, y0)
            if rng.random() < 0.5:
                self._draw_line(img, x0, y0, x1, y1)
        elif kind == 3:
            # Random multi-segment scribble
            pts = rng.uniform(4.0, 24.0, size=(int(rng.integers(4, 8)), 2))
            for p0, p1 in itertools.pairwise(pts):
                self._draw_line(img, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), w=1.0)
        else:
            # Grid / stripes / textured blobs
            step = int(rng.integers(5, 8))
            for pos in range(4, 25, step):
                self._draw_line(img, 4, pos, 24, pos, w=0.8)
                self._draw_line(img, pos, 4, pos, 24, w=0.8)

        img = np.clip(img + rng.normal(0.0, 0.03, size=img.shape).astype(np.float32), 0.0, 1.0)
        tensor = torch.from_numpy((img - MNIST_MEAN) / MNIST_STD).unsqueeze(0)
        return tensor, -1


class TransposeTensor:
    """Fix EMNIST's notorious transposed orientation so letters sit upright like MNIST."""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.transpose(-1, -2)


def get_outlier_dataset(
    data_dir: str | Path = "data",
    use_emnist: bool = True,
    procedural_size: int = 12_000,
    seed: int = 42,
) -> Dataset:
    """Build Outlier Exposure dataset: upright EMNIST letters (excl. I/L/O) + procedural doodles."""
    procedural = ProceduralOutlierDataset(size=procedural_size, seed=seed)
    if not use_emnist:
        return procedural

    emnist_transform = transforms.Compose([
        transforms.ToTensor(),
        TransposeTensor(),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15), fill=0),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    emnist = datasets.EMNIST(
        root=str(data_dir),
        split="letters",
        train=True,
        download=True,
        transform=emnist_transform,
    )
    keep_indices = [
        i
        for i, label in enumerate(emnist.targets.tolist())
        if label not in EXCLUDED_EMNIST_LETTER_IDS
    ]
    return ConcatDataset([Subset(emnist, keep_indices), procedural])


def get_mnist_loaders(
    data_dir: str | Path = "data",
    *,
    batch_size: int = 128,
    augment: bool = False,
    val_total: int = 6_000,
    seed: int = 42,
    num_workers: int | None = None,
) -> dict[str, DataLoader]:
    """Return stratified ``train`` (54k), ``val`` (6k), and ``test`` (10k) DataLoaders."""
    workers = default_num_workers() if num_workers is None else num_workers
    eval_tf = get_eval_transform()
    train_tf = get_hardened_train_transform() if augment else eval_tf

    # Two MNIST handles share the same underlying files so train gets augmentations
    # while validation stays strictly deterministic.
    train_full = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=train_tf)
    val_full = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=eval_tf)
    test_ds = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=eval_tf)

    train_idx, val_idx = stratified_split_indices(train_full.targets, val_total=val_total, seed=seed)
    train_sub = Subset(train_full, train_idx)
    val_sub = Subset(val_full, val_idx)

    pin = torch.cuda.is_available()
    gen = torch.Generator().manual_seed(seed)

    return {
        "train": DataLoader(
            train_sub,
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=pin,
            generator=gen,
        ),
        "val": DataLoader(
            val_sub,
            batch_size=256,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=256,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin,
        ),
    }
