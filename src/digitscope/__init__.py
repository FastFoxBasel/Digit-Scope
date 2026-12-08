"""DigitScope: Browser-native CNN interpretability & domain-shift lab."""

from digitscope.models import (
    BaselineCNN,
    GlassBoxWrapper,
    HardenedCNN,
    MahalanobisOOD,
    ParametricUMAPHead,
    TemperatureScaler,
    compute_ece,
    load_baseline_model,
)

__all__ = [
    "BaselineCNN",
    "GlassBoxWrapper",
    "HardenedCNN",
    "MahalanobisOOD",
    "ParametricUMAPHead",
    "TemperatureScaler",
    "compute_ece",
    "load_baseline_model",
]
