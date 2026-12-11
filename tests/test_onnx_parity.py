"""Verify numerical parity between PyTorch models and exported ONNX graphs."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from digitscope.export_onnx import (
    DEFAULT_CHECKPOINT_CANDIDATES,
    DEFAULT_GLASSBOX_ONNX_PATH,
    DEFAULT_ONNX_PATH,
    export_baseline_onnx,
    export_glassbox_onnx,
)
from digitscope.models import (
    BaselineCNN,
    GlassBoxWrapper,
    HardenedCNN,
    MahalanobisOOD,
    ParametricUMAPHead,
    TemperatureScaler,
    load_baseline_model,
)


def _find_checkpoint() -> Path | None:
    for candidate in DEFAULT_CHECKPOINT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _run_ort(onnx_path: Path, x_np: np.ndarray) -> list[np.ndarray]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: x_np})


@pytest.mark.parametrize("batch_size", [1, 16])
def test_baseline_onnx_parity(tmp_path: Path, batch_size: int) -> None:
    """Export BaselineCNN to ONNX and assert PyTorch == ONNX Runtime (atol=1e-5)."""
    torch.manual_seed(42)

    ckpt_path = _find_checkpoint()
    if ckpt_path is not None:
        model = load_baseline_model(ckpt_path, device="cpu")
    else:
        model = BaselineCNN().eval()

    onnx_path = export_baseline_onnx(model, output_path=tmp_path / "baseline.onnx")

    x = torch.randn(batch_size, 1, 28, 28, dtype=torch.float32)
    with torch.inference_mode():
        pt_logits_first = model(x).numpy()
        pt_logits_second = model(x).numpy()

    np.testing.assert_array_equal(pt_logits_first, pt_logits_second)

    (ort_logits,) = _run_ort(onnx_path, x.numpy())

    assert ort_logits.shape == (batch_size, 10)
    np.testing.assert_allclose(ort_logits, pt_logits_first, atol=1e-5, rtol=1e-5)


def test_exported_web_baseline_onnx_parity() -> None:
    """If web/models/baseline.onnx is already exported, verify it matches baseline.pt."""
    ckpt_path = _find_checkpoint()
    if ckpt_path is None or not DEFAULT_ONNX_PATH.exists():
        pytest.skip("Export web/models/baseline.onnx from baseline.pt first.")

    model = load_baseline_model(ckpt_path, device="cpu")

    torch.manual_seed(123)
    x = torch.randn(8, 1, 28, 28, dtype=torch.float32)
    with torch.inference_mode():
        pt_logits = model(x).numpy()

    (ort_logits,) = _run_ort(DEFAULT_ONNX_PATH, x.numpy())

    assert DEFAULT_ONNX_PATH.stat().st_size < 150 * 1024, "Expected baseline.onnx < 150 KB"
    np.testing.assert_allclose(ort_logits, pt_logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("batch_size", [1, 49])
def test_glassbox_multi_output_onnx_parity(tmp_path: Path, batch_size: int) -> None:
    """Verify all 10 outputs of GlassBoxWrapper match between PyTorch and ONNX Runtime."""
    torch.manual_seed(7)
    backbone = HardenedCNN().eval()
    scaler = TemperatureScaler(initial_temperature=1.35).eval()
    ood_head = MahalanobisOOD(num_classes=10, embedding_dim=HardenedCNN.EMBEDDING_DIM).eval()
    umap_head = ParametricUMAPHead(embedding_dim=HardenedCNN.EMBEDDING_DIM).eval()

    wrapper = GlassBoxWrapper(
        backbone=backbone,
        scaler=scaler,
        ood_head=ood_head,
        umap_head=umap_head,
        conv1_indices=[0, 3, 5, 7, 11, 14, 19, 23],
        conv2_indices=[1, 4, 8, 10, 13, 17, 20, 22],
        conv3_indices=[1, 6, 12, 18, 25, 31, 39, 47],
    ).eval()

    onnx_path = export_glassbox_onnx(wrapper, output_path=tmp_path / "hardened_glassbox.onnx")

    x = torch.randn(batch_size, 1, 28, 28, dtype=torch.float32)
    with torch.inference_mode():
        pt_outputs = [t.numpy() for t in wrapper(x)]

    ort_outputs = _run_ort(onnx_path, x.numpy())
    expected_shapes = [
        (batch_size, 10),
        (batch_size, 1),
        (batch_size, 2),
        (batch_size, 8, 28, 28),
        (batch_size, 8, 14, 14),
        (batch_size, 8, 14, 14),
        (batch_size, 24),
        (batch_size, 24),
        (batch_size, 48),
        (batch_size, 64),
        (batch_size, 24, 28, 28),
        (batch_size, 24, 14, 14),
        (batch_size, 48, 14, 14),
        (batch_size, 64, 7, 7),
    ]

    assert len(ort_outputs) == 14
    for pt_out, ort_out, shape in zip(pt_outputs, ort_outputs, expected_shapes):
        assert ort_out.shape == shape
        np.testing.assert_allclose(ort_out, pt_out, atol=1e-5, rtol=1e-5)

    # Verify fc1_spatial sums exactly to the pre-ReLU embedding
    fc1_bias = backbone.fc1.bias.detach().numpy()[None, :]
    reconstructed_emb = np.maximum(0.0, ort_outputs[13].sum(axis=(2, 3)) + fc1_bias)
    np.testing.assert_allclose(reconstructed_emb, ort_outputs[9], atol=1e-5, rtol=1e-5)


def test_exported_web_glassbox_onnx_parity() -> None:
    """If web/models/hardened_glassbox.onnx exists, verify all 14 named outputs work."""
    if not DEFAULT_GLASSBOX_ONNX_PATH.exists():
        pytest.skip("Export web/models/hardened_glassbox.onnx via calibrate_and_umap.py first.")

    session = ort.InferenceSession(str(DEFAULT_GLASSBOX_ONNX_PATH), providers=["CPUExecutionProvider"])
    output_names = [o.name for o in session.get_outputs()]
    assert output_names == [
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
    ]

    rng = np.random.default_rng(77)
    x_np = rng.standard_normal((3, 1, 28, 28)).astype(np.float32)
    ort_outputs = session.run(None, {session.get_inputs()[0].name: x_np})
    expected_shapes = [
        (3, 10),
        (3, 1),
        (3, 2),
        (3, 8, 28, 28),
        (3, 8, 14, 14),
        (3, 8, 14, 14),
        (3, 24),
        (3, 24),
        (3, 48),
        (3, 64),
        (3, 24, 28, 28),
        (3, 24, 14, 14),
        (3, 48, 14, 14),
        (3, 64, 7, 7),
    ]
    for ort_out, shape in zip(ort_outputs, expected_shapes):
        assert ort_out.shape == shape
