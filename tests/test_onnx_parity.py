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
    DEFAULT_ONNX_PATH,
    export_baseline_onnx,
)
from digitscope.models import BaselineCNN, load_baseline_model


def _find_checkpoint() -> Path | None:
    for candidate in DEFAULT_CHECKPOINT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def _run_ort(onnx_path: Path, x_np: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    (ort_logits,) = session.run(None, {input_name: x_np})
    return ort_logits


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

    # Random normalized-scale input batch
    x = torch.randn(batch_size, 1, 28, 28, dtype=torch.float32)
    with torch.inference_mode():
        pt_logits_first = model(x).numpy()
        pt_logits_second = model(x).numpy()

    # Catch forgotten .eval() (active Dropout would produce non-deterministic outputs)
    np.testing.assert_array_equal(pt_logits_first, pt_logits_second)

    ort_logits = _run_ort(onnx_path, x.numpy())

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

    ort_logits = _run_ort(DEFAULT_ONNX_PATH, x.numpy())

    assert DEFAULT_ONNX_PATH.stat().st_size < 150 * 1024, "Expected baseline.onnx < 150 KB"
    np.testing.assert_allclose(ort_logits, pt_logits, atol=1e-5, rtol=1e-5)
