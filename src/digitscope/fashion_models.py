"""Fashion-MNIST PyTorch model definitions and multi-output GlassBox cascade wrapper."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from digitscope.models import (
    MahalanobisOOD,
    ParametricUMAPHead,
    TemperatureScaler,
)

FASHION_CLASSES: list[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

FASHION_SHORT_NAMES: list[str] = [
    "Tee",
    "Trs",
    "Pul",
    "Drs",
    "Cot",
    "Snd",
    "Shr",
    "Snk",
    "Bag",
    "Bot",
]

FOCUS_CLASS_IDS: tuple[int, int, int] = (0, 4, 6)

FASHION_GLASSBOX_OUTPUT_NAMES: list[str] = [
    "calibrated_probs",
    "ood_score",
    "umap_xy",
    "conv1_top8",
    "conv2_top8",
    "conv3_top8",
    "conv1_energy",
    "conv2_energy",
    "conv3_energy",
    "embedding",
    "conv1_maps",
    "conv2_maps",
    "conv3_maps",
    "fc1_spatial",
    "base_probs",
    "specialist_probs",
    "cascade_routed",
    "spec_conv1_energy",
    "spec_conv2_energy",
    "spec_conv3_energy",
    "spec_embedding",
]


class BaseLineFashionCNN(nn.Module):
    """TinyVGG-style FashionMNISTModelV2 matching ``artifacts/fashion_baseline.pth``.

    Expects raw ``[0.0, 1.0]`` float32 input ``[B, 1, 28, 28]`` (no mean/std normalization).
    """

    def __init__(
        self,
        input_shape: int = 1,
        hidden_units: int = 10,
        output_shape: int = 10,
    ) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_units * 7 * 7, output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        return self.classifier(x)


class FashionMNISTLargeCNN(nn.Module):
    """3-block VGG-style Fashion-MNIST CNN with BatchNorm and 256-dim embedding.

    Matches both ``base_model_state_dict`` (``num_classes=10``) and
    ``weighted_specialist_state_dict`` (``num_classes=3``) in
    ``artifacts/fashion_weighted_cascade.pth`` with ``strict=True``.

    Expects raw ``[0.0, 1.0]`` float32 input ``[B, 1, 28, 28]`` (no mean/std normalization).
    """

    EMBEDDING_DIM = 256

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            # Block 1 [0..7]: 1 -> 32 @ 28x28 -> pool 14x14
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.10),
            # Block 2 [8..15]: 32 -> 64 @ 14x14 -> pool 7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            # Block 3 [16..23]: 64 -> 128 @ 7x7 -> pool 3x3
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.20),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, self.EMBEDDING_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(0.40),
            nn.Linear(self.EMBEDDING_DIM, num_classes),
        )

    def forward_conv_taps(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``features`` and return ``(c1, c2, c3, pooled)``.

        - ``c1``: post ``features[0..2]`` (Conv1a+BN+ReLU), ``[B, 32, 28, 28]``
        - ``c2``: post ``features[8..13]`` (Conv2b+BN+ReLU), ``[B, 64, 14, 14]``
        - ``c3``: post ``features[16..21]`` (Conv3b+BN+ReLU), ``[B, 128, 7, 7]``
        - ``pooled``: post ``features[22..23]`` (MaxPool+Drop2d), ``[B, 128, 3, 3]``
        """
        f = self.features
        c1 = f[2](f[1](f[0](x)))
        b1 = f[7](f[6](f[5](f[4](f[3](c1)))))
        c2 = f[13](f[12](f[11](f[10](f[9](f[8](b1))))))
        b2 = f[15](f[14](c2))
        c3 = f[21](f[20](f[19](f[18](f[17](f[16](b2))))))
        pooled = f[23](f[22](c3))
        return c1, c2, c3, pooled

    def forward_all_layers(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logits, emb, c1, c2, c3, pooled)``."""
        c1, c2, c3, pooled = self.forward_conv_taps(x)
        flat = self.classifier[0](pooled)
        emb = self.classifier[2](self.classifier[1](flat))
        logits = self.classifier[4](self.classifier[3](emb))
        return logits, emb, c1, c2, c3, pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _, _, _, _ = self.forward_all_layers(x)
        return logits


class FashionGlassBoxWrapper(nn.Module):
    """Single-pass 21-output ONNX module bundling Base + Weighted Specialist Cascade + OOD + UMAP.

    Input: ``x [B, 1, 28, 28]`` in raw ``[0.0, 1.0]`` float32 (NO mean/std normalization).

    Outputs (21 named tensors):
     1. ``calibrated_probs``  ``[B, 10]``
     2. ``ood_score``         ``[B, 1]``
     3. ``umap_xy``           ``[B, 2]``
     4. ``conv1_top8``        ``[B, 8, 28, 28]``
     5. ``conv2_top8``        ``[B, 8, 14, 14]``
     6. ``conv3_top8``        ``[B, 8, 7, 7]``
     7. ``conv1_energy``      ``[B, 32]``
     8. ``conv2_energy``      ``[B, 64]``
     9. ``conv3_energy``      ``[B, 128]``
    10. ``embedding``         ``[B, 256]``
    11. ``conv1_maps``        ``[B, 32, 28, 28]``
    12. ``conv2_maps``        ``[B, 64, 14, 14]``
    13. ``conv3_maps``        ``[B, 128, 7, 7]``
    14. ``fc1_spatial``       ``[B, 256, 3, 3]``
    15. ``base_probs``        ``[B, 10]``
    16. ``specialist_probs``  ``[B, 3]``
    17. ``cascade_routed``    ``[B, 1]``
    18. ``spec_conv1_energy`` ``[B, 32]``
    19. ``spec_conv2_energy`` ``[B, 64]``
    20. ``spec_conv3_energy`` ``[B, 128]``
    21. ``spec_embedding``    ``[B, 256]``
    """

    def __init__(
        self,
        base_model: FashionMNISTLargeCNN,
        specialist_model: FashionMNISTLargeCNN,
        base_scaler: TemperatureScaler,
        spec_scaler: TemperatureScaler,
        ood_head: MahalanobisOOD,
        umap_head: ParametricUMAPHead,
        conv1_indices: list[int] | None = None,
        conv2_indices: list[int] | None = None,
        conv3_indices: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.specialist_model = specialist_model
        self.base_scaler = base_scaler
        self.spec_scaler = spec_scaler
        self.ood_head = ood_head
        self.umap_head = umap_head

        c1_idx = conv1_indices if conv1_indices is not None else list(range(8))
        c2_idx = conv2_indices if conv2_indices is not None else list(range(8))
        c3_idx = conv3_indices if conv3_indices is not None else list(range(8))
        self.register_buffer("conv1_indices", torch.tensor(c1_idx, dtype=torch.long))
        self.register_buffer("conv2_indices", torch.tensor(c2_idx, dtype=torch.long))
        self.register_buffer("conv3_indices", torch.tensor(c3_idx, dtype=torch.long))

        # Constant routing helpers for pure-arithmetic opset-17 cascade fusion
        focus_scatter = torch.zeros(3, 10, dtype=torch.float32)
        for slot, class_id in enumerate(FOCUS_CLASS_IDS):
            focus_scatter[slot, class_id] = 1.0
        self.register_buffer("focus_scatter_matrix", focus_scatter)

        non_focus_mask = torch.ones(1, 10, dtype=torch.float32)
        for class_id in FOCUS_CLASS_IDS:
            non_focus_mask[0, class_id] = 0.0
        self.register_buffer("non_focus_mask", non_focus_mask)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        bsz = x.size(0)

        # 1. Base model conv taps + exact spatial FC1 decomposition (single copy of fc1.weight)
        c1, c2, c3, pooled = self.base_model.forward_conv_taps(x)
        fc1 = self.base_model.classifier[1]
        fc2 = self.base_model.classifier[4]

        p_pos = pooled.reshape(bsz, 128, 9).permute(0, 2, 1).unsqueeze(2)  # [B, 9, 1, 128]
        w_pos = fc1.weight.reshape(256, 128, 9).permute(2, 1, 0).unsqueeze(0)  # [1, 9, 128, 256]
        fc1_spatial = (
            torch.matmul(p_pos, w_pos)
            .squeeze(2)
            .permute(0, 2, 1)
            .reshape(bsz, 256, 3, 3)
        )
        emb = F.relu(fc1_spatial.sum(dim=(2, 3)) + fc1.bias)  # [B, 256]
        base_logits = fc2(self.base_model.classifier[3](emb))  # [B, 10]

        # 2. Specialist model forward pass
        spec_logits, spec_emb, spec_c1, spec_c2, spec_c3, _ = (
            self.specialist_model.forward_all_layers(x)
        )

        # 3. Calibrated probabilities + mass-preserving gated cascade fusion (ONNX opset-17 safe)
        base_probs = F.softmax(self.base_scaler(base_logits), dim=1)
        specialist_probs = F.softmax(self.spec_scaler(spec_logits), dim=1)

        base_pred = base_probs.argmax(dim=1)
        routed_bool = (base_pred == 0) | (base_pred == 4) | (base_pred == 6)
        cascade_routed = routed_bool.float().unsqueeze(1)  # [B, 1]

        focus_mass = base_probs[:, 0:1] + base_probs[:, 4:5] + base_probs[:, 6:7]  # [B, 1]
        spec_scattered = torch.matmul(specialist_probs, self.focus_scatter_matrix) * focus_mass
        fused_probs = base_probs * self.non_focus_mask + spec_scattered
        calibrated_probs = cascade_routed * fused_probs + (1.0 - cascade_routed) * base_probs

        # 4. OOD + UMAP + GlassBox taps
        ood_score = self.ood_head(emb, calibrated_probs)
        umap_xy = self.umap_head(emb)

        conv1_top8 = torch.index_select(c1, dim=1, index=self.conv1_indices)
        conv2_top8 = torch.index_select(c2, dim=1, index=self.conv2_indices)
        conv3_top8 = torch.index_select(c3, dim=1, index=self.conv3_indices)

        conv1_energy = c1.mean(dim=(2, 3))
        conv2_energy = c2.mean(dim=(2, 3))
        conv3_energy = c3.mean(dim=(2, 3))

        spec_conv1_energy = spec_c1.mean(dim=(2, 3))
        spec_conv2_energy = spec_c2.mean(dim=(2, 3))
        spec_conv3_energy = spec_c3.mean(dim=(2, 3))

        return (
            calibrated_probs,
            ood_score,
            umap_xy,
            conv1_top8,
            conv2_top8,
            conv3_top8,
            conv1_energy,
            conv2_energy,
            conv3_energy,
            emb,
            c1,
            c2,
            c3,
            fc1_spatial,
            base_probs,
            specialist_probs,
            cascade_routed,
            spec_conv1_energy,
            spec_conv2_energy,
            spec_conv3_energy,
            spec_emb,
        )


def load_fashion_baseline(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> BaseLineFashionCNN:
    """Load ``artifacts/fashion_baseline.pth`` into eval mode (``strict=True``)."""
    model = BaseLineFashionCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def load_fashion_cascade(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[FashionMNISTLargeCNN, FashionMNISTLargeCNN, dict]:
    """Load base (10-class) and weighted specialist (3-class) models (``strict=True``)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    base_model = FashionMNISTLargeCNN(num_classes=10).to(device)
    spec_model = FashionMNISTLargeCNN(num_classes=3).to(device)
    base_model.load_state_dict(ckpt["base_model_state_dict"], strict=True)
    spec_model.load_state_dict(ckpt["weighted_specialist_state_dict"], strict=True)
    base_model.eval()
    spec_model.eval()
    return base_model, spec_model, ckpt
