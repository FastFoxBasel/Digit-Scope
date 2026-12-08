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

# 1-indexed EMNIST(split="letters") merges upper & lower case. Exclude classes whose
# handwritten upper/lowercase glyphs overlap visually with digits 0-9:
# B/b(2)~8/6, D(4)~0, G/g(7)~6/9, I/i(9)~1, J(10)~7/1, L/l(12)~1,
# O/o(15)~0, Q/q(17)~9, S/s(19)~5, T/t(20)~7, Z/z(26)~2/7.
# Retains 15 unmistakable letter classes: A, C, E, F, H, K, M, N, P, R, U, V, W, X, Y.
EXCLUDED_EMNIST_LETTER_IDS = {2, 4, 7, 9, 10, 12, 15, 17, 19, 20, 26}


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

    def __init__(self, p: float = 0.40) -> None:
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return tensor
        x = tensor.unsqueeze(0)  # [1, 1, 28, 28]
        if random.random() < 0.5:
            out = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        else:
            out = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
        alpha = random.uniform(0.35, 0.80)
        return (alpha * out.squeeze(0) + (1.0 - alpha) * tensor).clamp(0.0, 1.0)


class RandomGaussianNoise:
    """Add subtle sensor/canvas noise in [0, 1] pixel space."""

    def __init__(self, p: float = 0.25, std: float = 0.035) -> None:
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
    """Handwriting augmentations matched to MNIST-framed freehand inputs (keeps 20% clean)."""
    return transforms.Compose([
        transforms.RandomApply(
            [
                transforms.RandomAffine(
                    degrees=22,
                    translate=(0.08, 0.08),
                    scale=(0.85, 1.15),
                    shear=10,
                    fill=0,
                )
            ],
            p=0.80,
        ),
        transforms.ToTensor(),
        RandomStrokeMorphology(p=0.40),
        RandomGaussianNoise(p=0.25, std=0.035),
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
    """Generates anti-aliased non-digit doodles matching MNIST-framed brush strokes."""

    def __init__(self, size: int = 24_000, seed: int = 42) -> None:
        self.size = size
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def _draw_line(
        self, img: np.ndarray, x0: float, y0: float, x1: float, y1: float, w: float = 1.4
    ) -> None:
        steps = max(3, int(max(abs(x1 - x0), abs(y1 - y0)) * 2.5))
        xs = np.linspace(x0, x1, steps)
        ys = np.linspace(y0, y1, steps)
        yy, xx = np.mgrid[:28, :28]
        for x, y in zip(xs, ys):
            dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
            val = np.clip((w + 0.55 - dist) / 0.9, 0.0, 1.0)
            np.maximum(img, val, out=img)

    def _draw_circle(
        self,
        img: np.ndarray,
        cx: float,
        cy: float,
        r: float,
        thickness: float = 1.35,
        filled: bool = False,
        arc_range: tuple[float, float] | None = None,
    ) -> None:
        yy, xx = np.mgrid[:28, :28]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        if filled:
            val = np.clip((r + 0.5 - dist) / 0.85, 0.0, 1.0)
        else:
            val = np.clip((thickness + 0.45 - np.abs(dist - r)) / 0.85, 0.0, 1.0)
        if arc_range is not None:
            angles = np.arctan2(yy - cy, xx - cx)
            lo, hi = arc_range
            val = np.where((angles >= lo) & (angles <= hi), val, 0.0)
        np.maximum(img, val.astype(np.float32), out=img)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rng = np.random.default_rng(self.seed + idx * 7919)
        img = np.zeros((28, 28), dtype=np.float32)
        w = float(rng.uniform(1.05, 2.05))
        kind = idx % 8

        if kind == 0:
            # Smiley / sad / winking face
            cx, cy = float(rng.uniform(13.0, 15.0)), float(rng.uniform(13.0, 15.0))
            r = float(rng.uniform(8.2, 10.2))
            self._draw_circle(img, cx, cy, r, thickness=w * 0.8)
            self._draw_circle(img, cx - r * 0.35, cy - r * 0.25, 1.35, filled=True)
            self._draw_circle(img, cx + r * 0.35, cy - r * 0.25, 1.35, filled=True)
            arc = (0.3, 2.84) if rng.random() < 0.7 else (-2.84, -0.3)
            self._draw_circle(img, cx, cy + (1.0 if arc[0] > 0 else 3.2), r * 0.52, thickness=w * 0.75, arc_range=arc)
        elif kind == 1:
            # 5-point star / asterisk
            cx, cy = float(rng.uniform(13.0, 15.0)), float(rng.uniform(13.0, 15.0))
            r = float(rng.uniform(8.0, 10.2))
            rot = float(rng.uniform(0, 2 * np.pi))
            if rng.random() < 0.55:
                pts = [
                    (cx + r * np.cos(rot + k * 4 * np.pi / 5), cy + r * np.sin(rot + k * 4 * np.pi / 5))
                    for k in range(6)
                ]
                for p0, p1 in itertools.pairwise(pts):
                    self._draw_line(img, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), w * 0.85)
            else:
                for k in range(3):
                    a = rot + k * np.pi / 3
                    self._draw_line(img, cx - r * np.cos(a), cy - r * np.sin(a), cx + r * np.cos(a), cy + r * np.sin(a), w * 0.85)
        elif kind == 2:
            # Math symbols: +, x, =, #
            sub = int(rng.integers(0, 4))
            if sub == 0:
                self._draw_line(img, 14, 5, 14, 23, w)
                self._draw_line(img, 5, 14, 23, 14, w)
            elif sub == 1:
                self._draw_line(img, 5, 5, 23, 23, w)
                self._draw_line(img, 23, 5, 5, 23, w)
            elif sub == 2:
                self._draw_line(img, 5, 10, 23, 10, w)
                self._draw_line(img, 5, 18, 23, 18, w)
            else:
                for pos in (10, 18):
                    self._draw_line(img, 5, pos, 23, pos, w * 0.8)
                    self._draw_line(img, pos, 5, pos, 23, w * 0.8)
        elif kind == 3:
            # Polygon: triangle, square, house
            sub = int(rng.integers(0, 3))
            if sub == 0:
                pts = [(14, 4.5), (23, 22.5), (5, 22.5), (14, 4.5)]
            elif sub == 1:
                pts = [(5.5, 5.5), (22.5, 5.5), (22.5, 22.5), (5.5, 22.5), (5.5, 5.5)]
            else:
                pts = [(6, 23), (6, 12), (14, 4.5), (22, 12), (22, 23), (6, 23)]
                self._draw_line(img, 6, 12, 22, 12, w * 0.85)
            for p0, p1 in itertools.pairwise(pts):
                self._draw_line(img, p0[0], p0[1], p1[0], p1[1], w * 0.9)
        elif kind == 4:
            # Arrows & checkmarks
            if rng.random() < 0.65:
                self._draw_line(img, 5, 14, 23, 14, w)
                self._draw_line(img, 15, 7, 23, 14, w)
                self._draw_line(img, 15, 21, 23, 14, w)
            else:
                self._draw_line(img, 5, 15, 11, 22, w)
                self._draw_line(img, 11, 22, 23, 6, w)
        elif kind == 5:
            # Heart / diamond
            if rng.random() < 0.6:
                ts = np.linspace(0, 2 * np.pi, 48)
                xs = 14 + 0.55 * 16 * (np.sin(ts) ** 3)
                ys = 13.5 - 0.52 * (13 * np.cos(ts) - 5 * np.cos(2 * ts) - 2 * np.cos(3 * ts) - np.cos(4 * ts))
                for p0, p1 in itertools.pairwise(list(zip(xs, ys))):
                    self._draw_line(img, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), w * 0.8)
            else:
                pts = [(14, 4.5), (23, 14), (14, 23.5), (5, 14), (14, 4.5)]
                for p0, p1 in itertools.pairwise(pts):
                    self._draw_line(img, p0[0], p0[1], p1[0], p1[1], w * 0.9)
        elif kind == 6:
            # Spiral / wave / zigzag
            if rng.random() < 0.5:
                ts = np.linspace(0, 4.2 * np.pi, 44)
                rs = np.linspace(1.5, 10.2, 44)
                rot = float(rng.uniform(0, 6.28))
                xs = 14.0 + rs * np.cos(ts + rot)
                ys = 14.0 + rs * np.sin(ts + rot)
                for p0, p1 in itertools.pairwise(list(zip(xs, ys))):
                    self._draw_line(img, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), w * 0.78)
            else:
                pts = [(4 + k * 4, 7 if k % 2 == 0 else 21) for k in range(6)]
                for p0, p1 in itertools.pairwise(pts):
                    self._draw_line(img, p0[0], p0[1], p1[0], p1[1], w * 0.9)
        else:
            # Multi-segment random scribble
            pts = rng.uniform(4.5, 23.5, size=(int(rng.integers(5, 9)), 2))
            for p0, p1 in itertools.pairwise(pts):
                self._draw_line(img, float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), w * 0.85)

        img = np.clip(img + rng.normal(0.0, 0.025, size=img.shape).astype(np.float32), 0.0, 1.0)
        tensor = torch.from_numpy((img - MNIST_MEAN) / MNIST_STD).unsqueeze(0)
        return tensor, -1


class TransposeTensor:
    """Fix EMNIST's transposed orientation so letters sit upright like MNIST."""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.transpose(-1, -2)


def get_outlier_dataset(
    data_dir: str | Path = "data",
    use_emnist: bool = True,
    procedural_size: int = 36_000,
    seed: int = 42,
) -> Dataset:
    """Build balanced Outlier Exposure dataset (~50% upright EMNIST letters + ~50% doodles)."""
    procedural = ProceduralOutlierDataset(size=procedural_size, seed=seed)
    if not use_emnist:
        return procedural

    emnist_transform = transforms.Compose([
        transforms.ToTensor(),
        TransposeTensor(),
        transforms.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.86, 1.14), fill=0),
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
    # Subsample EMNIST to match procedural_size so every OOD batch is ~50% letters / ~50% doodles
    rng = random.Random(seed)
    if len(keep_indices) > procedural_size:
        keep_indices = rng.sample(keep_indices, procedural_size)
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
    """Return stratified ``train`` (54k), ``train_clean`` (54k), ``val`` (6k), and ``test`` (10k)."""
    workers = default_num_workers() if num_workers is None else num_workers
    eval_tf = get_eval_transform()
    train_tf = get_hardened_train_transform() if augment else eval_tf

    train_full = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=train_tf)
    clean_full = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=eval_tf)
    test_ds = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=eval_tf)

    train_idx, val_idx = stratified_split_indices(train_full.targets, val_total=val_total, seed=seed)
    train_sub = Subset(train_full, train_idx)
    train_clean_sub = Subset(clean_full, train_idx)
    val_sub = Subset(clean_full, val_idx)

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
        "train_clean": DataLoader(
            train_clean_sub,
            batch_size=256,
            shuffle=False,
            num_workers=workers,
            pin_memory=pin,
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
