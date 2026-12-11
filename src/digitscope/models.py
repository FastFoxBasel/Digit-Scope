"""PyTorch model definitions, calibration, Mahalanobis OOD, and GlassBox ONNX wrapper."""

from __future__ import annotations

import math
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


class HardenedCNN(nn.Module):
    """Resolution-preserving CNN with BatchNorm and 64-dim embedding for OOD & Glass-Box X-Ray.

    Architecture:
    - conv1: 1 -> 24 (3x3, pad=1) + BN + ReLU -> [B, 24, 28, 28] (crisp edge maps)
    - conv2: 24 -> 24 (3x3, pad=1) + BN + ReLU + MaxPool(2) -> [B, 24, 14, 14]
    - conv3: 24 -> 48 (3x3, pad=1) + BN + ReLU -> [B, 48, 14, 14] (crisp loop/corner maps)
    - MaxPool(2) -> [B, 48, 7, 7] -> Flatten -> Linear(2352, 64) + ReLU + Dropout(0.25)
    - Linear(64, 10) -> raw class logits
    """

    EMBEDDING_DIM = 64

    def __init__(self, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 24, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(24)

        self.conv2 = nn.Conv2d(24, 24, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(24)

        self.conv3 = nn.Conv2d(24, 48, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(48)

        self.fc1 = nn.Linear(48 * 7 * 7, self.EMBEDDING_DIM)
        self.drop = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(self.EMBEDDING_DIM, 10)

    def forward_all_layers(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logits, embedding, conv1_28x28, conv2_14x14, conv3_14x14)``."""
        c1 = F.relu(self.bn1(self.conv1(x)))                    # [B, 24, 28, 28]
        c2 = F.max_pool2d(F.relu(self.bn2(self.conv2(c1))), 2)  # [B, 24, 14, 14]
        c3 = F.relu(self.bn3(self.conv3(c2)))                   # [B, 48, 14, 14]
        pooled = F.max_pool2d(c3, 2)                            # [B, 48, 7, 7]
        flat = pooled.reshape(x.size(0), -1)
        emb = F.relu(self.fc1(flat))                            # [B, 64]
        logits = self.fc2(self.drop(emb))                       # [B, 10]
        return logits, emb, c1, c2, c3

    def forward_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(logits, embedding, conv1_map_28x28, conv3_map_14x14)``."""
        logits, emb, c1, _, c3 = self.forward_all_layers(x)
        return logits, emb, c1, c3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self.forward_features(x)
        return logits


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling scalar ``T > 0`` fitted on validation logits."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(
            torch.tensor(float(initial_temperature)).log()
        )

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(min=0.05, max=20.0)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
        """Fit temperature ``T >= 1.0`` via LBFGS minimizing negative log-likelihood."""
        logits = val_logits.detach().float()
        labels = val_labels.detach().long()
        nll = nn.CrossEntropyLoss()

        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.1, max_iter=50)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = nll(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        # Project onto T >= 1.0 (log_T >= 0.0) so calibration never sharpens OOD logits
        with torch.no_grad():
            self.log_temperature.clamp_(min=0.0, max=math.log(20.0))
        return float(self.temperature.item())


class MahalanobisOOD(nn.Module):
    """Class-conditional Mahalanobis distance in 64-dim embedding space (ONNX-friendly)."""

    def __init__(self, num_classes: int = 10, embedding_dim: int = 64) -> None:
        super().__init__()
        self.register_buffer("class_means", torch.zeros(num_classes, embedding_dim))
        self.register_buffer("precision", torch.eye(embedding_dim))
        self.register_buffer("maha_mean", torch.tensor(0.0))
        self.register_buffer("maha_std", torch.tensor(1.0))

    @torch.no_grad()
    def fit(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        shrinkage: float = 1e-2,
    ) -> None:
        """Estimate per-class means and shared regularized inverse covariance."""
        emb = embeddings.detach().float()
        y = labels.detach().long()
        num_classes, dim = self.class_means.shape

        means = torch.zeros_like(self.class_means)
        centered_parts = []
        for c in range(num_classes):
            mask = y == c
            if mask.any():
                mu = emb[mask].mean(dim=0)
                means[c] = mu
                centered_parts.append(emb[mask] - mu)

        centered = torch.cat(centered_parts, dim=0)
        cov = (centered.T @ centered) / max(1, centered.size(0) - 1)
        diag_scale = float(torch.trace(cov).item() / dim) if dim > 0 else 1.0
        reg_cov = (1.0 - shrinkage) * cov + shrinkage * max(diag_scale, 1e-4) * torch.eye(
            dim, device=cov.device, dtype=cov.dtype
        )
        precision = torch.linalg.pinv(reg_cov)

        self.class_means.copy_(means)
        self.precision.copy_(precision)

        dists = self.min_distance(emb)
        self.maha_mean.copy_(dists.mean())
        self.maha_std.copy_(dists.std().clamp(min=1e-4))

    def min_distance(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Minimum Mahalanobis distance ``min_c sqrt((e - mu_c)^T Sigma^-1 (e - mu_c))``."""
        diff = embeddings.unsqueeze(1) - self.class_means.unsqueeze(0)
        proj = torch.matmul(diff, self.precision)
        sq_dist = (proj * diff).sum(dim=-1).clamp(min=0.0)
        return torch.sqrt(sq_dist + 1e-8).min(dim=1).values

    def forward(self, embeddings: torch.Tensor, calibrated_probs: torch.Tensor) -> torch.Tensor:
        """Combined OOD score blending normalized softmax entropy & Mahalanobis distance."""
        entropy = -(calibrated_probs * torch.log(calibrated_probs.clamp(min=1e-7))).sum(dim=1)
        norm_entropy = entropy / math.log(10.0)
        maha = self.min_distance(embeddings)
        maha_z = ((maha - self.maha_mean) / self.maha_std).clamp(min=0.0)
        maha_prob = torch.sigmoid(0.65 * (maha_z - 2.0))
        return (0.5 * norm_entropy + 0.5 * maha_prob).unsqueeze(1)


class ParametricUMAPHead(nn.Module):
    """Tiny 2-layer MLP projecting 64-dim CNN embeddings into 2D UMAP coordinates (<0.1 ms)."""

    def __init__(self, embedding_dim: int = 64, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.net(embeddings)


class GlassBoxWrapper(nn.Module):
    """Single-pass multi-output ONNX module bundling HardenedCNN + Calibration + OOD + UMAP.

    Outputs (in one <3 ms browser pass):
    1. calibrated_probs: [B, 10]         (temperature-scaled softmax probabilities)
    2. ood_score:        [B, 1]          (blended entropy + Mahalanobis OOD score in [0, 1])
    3. umap_xy:          [B, 2]          (live 2D coordinates on the 10k MNIST cluster map)
    4. conv1_top8:       [B, 8, 28, 28]  (crisp edge/stroke feature maps)
    5. conv2_top8:       [B, 8, 14, 14]  (crisp pooled mid-level curve maps)
    6. conv3_top8:       [B, 8, 14, 14]  (crisp deeper loop/corner feature maps)
    7. conv1_energy:     [B, 24]         (mean spatial activation across all 24 conv1 channels)
    8. conv2_energy:     [B, 24]         (mean spatial activation across all 24 conv2 channels)
    9. conv3_energy:     [B, 48]         (mean spatial activation across all 48 conv3 channels)
    10. embedding:       [B, 64]         (fc1 64-dim latent representation)
    11. conv1_maps:      [B, 24, 28, 28] (all 24 live conv1 spatial maps for per-neuron inspection)
    12. conv2_maps:      [B, 24, 14, 14] (all 24 live conv2 spatial maps for per-neuron inspection)
    13. conv3_maps:      [B, 48, 14, 14] (all 48 live conv3 spatial maps for per-neuron inspection)
    14. fc1_spatial:     [B, 64, 7, 7]   (exact signed 7x7 spatial evidence feeding each fc1 neuron)
    """

    def __init__(
        self,
        backbone: HardenedCNN,
        scaler: TemperatureScaler,
        ood_head: MahalanobisOOD,
        umap_head: ParametricUMAPHead,
        conv1_indices: list[int] | None = None,
        conv2_indices: list[int] | None = None,
        conv3_indices: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.scaler = scaler
        self.ood_head = ood_head
        self.umap_head = umap_head

        c1_idx = conv1_indices if conv1_indices is not None else list(range(8))
        c2_idx = conv2_indices if conv2_indices is not None else list(range(8))
        c3_idx = conv3_indices if conv3_indices is not None else list(range(8))
        self.register_buffer("conv1_indices", torch.tensor(c1_idx, dtype=torch.long))
        self.register_buffer("conv2_indices", torch.tensor(c2_idx, dtype=torch.long))
        self.register_buffer("conv3_indices", torch.tensor(c3_idx, dtype=torch.long))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        # Compute conv stages + exact per-position FC1 evidence once (avoids duplicating fc1.weight in ONNX)
        b = self.backbone
        c1 = F.relu(b.bn1(b.conv1(x)))                    # [B, 24, 28, 28]
        c2 = F.max_pool2d(F.relu(b.bn2(b.conv2(c1))), 2)  # [B, 24, 14, 14]
        c3 = F.relu(b.bn3(b.conv3(c2)))                   # [B, 48, 14, 14]
        pooled = F.max_pool2d(c3, 2)                      # [B, 48, 7, 7]

        # Exact spatial decomposition of fc1(pooled.flatten(1)):
        # E[n, k, y, x] = sum_c W_fc1[k, c, y, x] * pooled[n, c, y, x]
        p_pos = pooled.reshape(x.size(0), 48, 49).permute(0, 2, 1).unsqueeze(2)  # [B, 49, 1, 48]
        w_pos = b.fc1.weight.reshape(b.EMBEDDING_DIM, 48, 49).permute(2, 1, 0).unsqueeze(0)  # [1, 49, 48, 64]
        fc1_spatial = (
            torch.matmul(p_pos, w_pos)
            .squeeze(2)
            .permute(0, 2, 1)
            .reshape(x.size(0), b.EMBEDDING_DIM, 7, 7)
        )
        emb = F.relu(fc1_spatial.sum(dim=(2, 3)) + b.fc1.bias)  # [B, 64]
        logits = b.fc2(b.drop(emb))                              # [B, 10]

        cal_logits = self.scaler(logits)
        calibrated_probs = F.softmax(cal_logits, dim=1)
        ood_score = self.ood_head(emb, calibrated_probs)
        umap_xy = self.umap_head(emb)
        conv1_top8 = torch.index_select(c1, dim=1, index=self.conv1_indices)
        conv2_top8 = torch.index_select(c2, dim=1, index=self.conv2_indices)
        conv3_top8 = torch.index_select(c3, dim=1, index=self.conv3_indices)
        conv1_energy = c1.mean(dim=(2, 3))
        conv2_energy = c2.mean(dim=(2, 3))
        conv3_energy = c3.mean(dim=(2, 3))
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
        )


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over ``n_bins`` confidence buckets."""
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels).float()
    bin_edges = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    ece = torch.tensor(0.0, device=probs.device)
    n = probs.size(0)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (
            (confidences > lo) & (confidences <= hi)
            if i > 0
            else (confidences >= lo) & (confidences <= hi)
        )
        count = in_bin.sum().item()
        if count > 0:
            ece += (count / n) * torch.abs(accuracies[in_bin].mean() - confidences[in_bin].mean())
    return float(ece.item())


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
