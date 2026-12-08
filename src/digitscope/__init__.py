"""DigitScope: Browser-native CNN interpretability & domain-shift lab."""

from digitscope.models import (
    BaselineCNN,
    HardenedCNN,
    MahalanobisOOD,
    TemperatureScaler,
    compute_ece,
    load_baseline_model,
)

__all__ = [
    "BaselineCNN",
    "HardenedCNN",
    "MahalanobisOOD",
    "TemperatureScaler",
    "compute_ece",
    "load_baseline_model",
]
