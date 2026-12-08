"""PyTorch model definitions for DigitScope."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class BaselineCNN(nn.Module):
    """Fixed baseline CNN matching the architecture from 01_original_exploration.ipynb.

    Returns raw class logits of shape ``[B, 10]`` for normalized ``[B, 1, 28, 28]`` inputs.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.reshape(-1, 320)
        x = F.relu(self.fc(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return x


def load_baseline_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> BaselineCNN:
    """Load a saved BaselineCNN checkpoint into eval mode."""
    model = BaselineCNN().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model
