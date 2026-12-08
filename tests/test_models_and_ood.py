"""Unit tests for BaselineCNN, HardenedCNN, temperature calibration, and Mahalanobis OOD."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from digitscope.models import (
    BaselineCNN,
    HardenedCNN,
    MahalanobisOOD,
    TemperatureScaler,
    compute_ece,
)


def test_baseline_and_hardened_output_shapes_and_raw_logits() -> None:
    x = torch.randn(4, 1, 28, 28)

    base = BaselineCNN().eval()
    base_logits = base(x)
    assert base_logits.shape == (4, 10)
    # Raw logits should not be log-probabilities (log_softmax sums exp to 1 and values <= 0)
    assert not torch.allclose(base_logits.exp().sum(dim=1), torch.ones(4), atol=1e-3)

    hard = HardenedCNN().eval()
    logits, emb, c1, c3 = hard.forward_features(x)
    assert logits.shape == (4, 10)
    assert emb.shape == (4, 64)
    assert c1.shape == (4, 24, 28, 28)
    assert c3.shape == (4, 48, 14, 14)
    assert torch.allclose(hard(x), logits)


def test_temperature_scaling_reduces_nll_and_ece_on_overconfident_logits() -> None:
    torch.manual_seed(0)
    n = 400
    labels = torch.randint(0, 10, (n,))
    # Synthesize wildly overconfident logits (high temperature needed)
    logits = torch.randn(n, 10) * 1.5
    logits[torch.arange(n), labels] += 3.0
    overconfident = logits * 5.0

    before_nll = F.cross_entropy(overconfident, labels).item()
    before_ece = compute_ece(F.softmax(overconfident, dim=1), labels)

    scaler = TemperatureScaler()
    fitted_t = scaler.fit(overconfident, labels)
    scaled = scaler(overconfident)

    after_nll = F.cross_entropy(scaled, labels).item()
    after_ece = compute_ece(F.softmax(scaled, dim=1), labels)

    assert fitted_t > 1.5
    assert after_nll < before_nll
    assert after_ece < before_ece


def test_temperature_scaler_never_sharpens_below_one() -> None:
    """Clamping T >= 1.0 prevents TemperatureScaler from sharpening OOD non-digit logits."""
    torch.manual_seed(1)
    labels = torch.randint(0, 10, (200,))
    underconfident = torch.zeros(200, 10)
    underconfident[torch.arange(200), labels] = 0.6

    scaler = TemperatureScaler()
    fitted_t = scaler.fit(underconfident, labels)
    assert fitted_t >= 1.0


def test_mahalanobis_ood_ranks_far_outliers_higher_than_in_distribution() -> None:
    torch.manual_seed(42)
    dim = 64
    num_classes = 10
    per_class = 50

    centers = torch.randn(num_classes, dim) * 4.0
    emb_parts = []
    label_parts = []
    for c in range(num_classes):
        emb_parts.append(centers[c] + torch.randn(per_class, dim) * 0.4)
        label_parts.append(torch.full((per_class,), c, dtype=torch.long))

    train_emb = torch.cat(emb_parts, dim=0)
    train_labels = torch.cat(label_parts, dim=0)

    ood = MahalanobisOOD(num_classes=num_classes, embedding_dim=dim)
    ood.fit(train_emb, train_labels)

    in_dist = centers[0] + torch.randn(20, dim) * 0.4
    far_ood = torch.randn(20, dim) * 8.0 + 25.0

    in_probs = F.softmax(torch.tensor([[10.0] + [0.0] * 9]).repeat(20, 1), dim=1)
    ood_probs = torch.full((20, 10), 0.1)

    in_scores = ood(in_dist, in_probs).squeeze(1)
    ood_scores = ood(far_ood, ood_probs).squeeze(1)

    assert ood.min_distance(far_ood).mean() > ood.min_distance(in_dist).mean() * 3.0
    assert ood_scores.mean() > in_scores.mean() + 0.4
