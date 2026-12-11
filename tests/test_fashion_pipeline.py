"""Tests for Fashion-MNIST models, 21-output GlassBox ONNX parity, cascade routing, and atlases."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from digitscope.fashion_models import (
    FASHION_CLASSES,
    FASHION_GLASSBOX_OUTPUT_NAMES,
    FASHION_SHORT_NAMES,
    FOCUS_CLASS_IDS,
    BaseLineFashionCNN,
    FashionGlassBoxWrapper,
    FashionMNISTLargeCNN,
    load_fashion_baseline,
    load_fashion_cascade,
)
from digitscope.fashion_pipeline import (
    DEFAULT_BASELINE_CKPT,
    DEFAULT_CASCADE_CKPT,
    DEFAULT_FASHION_BASELINE_ONNX,
    DEFAULT_FASHION_GLASSBOX_ONNX,
    DEFAULT_FASHION_NEURON_ATLAS,
    DEFAULT_FASHION_NEURON_SPRITES,
    DEFAULT_FASHION_TEST_ATLAS,
    export_fashion_baseline_onnx,
    export_fashion_glassbox_onnx,
)
from digitscope.models import (
    MahalanobisOOD,
    ParametricUMAPHead,
    TemperatureScaler,
)


def _run_ort(onnx_path: Path, x_np: np.ndarray) -> list[np.ndarray]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: x_np})


@pytest.mark.parametrize("batch_size", [1, 16])
def test_fashion_baseline_onnx_parity(tmp_path: Path, batch_size: int) -> None:
    """Export BaseLineFashionCNN to ONNX and verify PyTorch == ONNX Runtime (atol=1e-5)."""
    torch.manual_seed(42)
    if DEFAULT_BASELINE_CKPT.exists():
        model = load_fashion_baseline(DEFAULT_BASELINE_CKPT, device="cpu")
    else:
        model = BaseLineFashionCNN().eval()

    onnx_path = export_fashion_baseline_onnx(model, output_path=tmp_path / "fashion_baseline.onnx")

    x = torch.rand(batch_size, 1, 28, 28, dtype=torch.float32)
    with torch.inference_mode():
        pt_logits = model(x).numpy()

    (ort_logits,) = _run_ort(onnx_path, x.numpy())
    assert ort_logits.shape == (batch_size, 10)
    np.testing.assert_allclose(ort_logits, pt_logits, atol=1e-5, rtol=1e-5)


def test_fashion_large_cnn_strict_load_and_taps() -> None:
    """Verify strict=True loading of both base (10-class) and specialist (3-class) models."""
    assert DEFAULT_CASCADE_CKPT.exists(), "artifacts/fashion_weighted_cascade.pth missing"
    base_model, spec_model, ckpt = load_fashion_cascade(DEFAULT_CASCADE_CKPT, device="cpu")
    assert tuple(ckpt["focus_class_ids"]) == FOCUS_CLASS_IDS

    torch.manual_seed(11)
    x = torch.rand(4, 1, 28, 28, dtype=torch.float32)
    with torch.inference_mode():
        logits_direct = base_model(x)
        logits_all, emb, c1, c2, c3, pooled = base_model.forward_all_layers(x)
        spec_logits = spec_model(x)

    torch.testing.assert_close(logits_all, logits_direct, atol=1e-6, rtol=1e-6)
    assert c1.shape == (4, 32, 28, 28)
    assert c2.shape == (4, 64, 14, 14)
    assert c3.shape == (4, 128, 7, 7)
    assert pooled.shape == (4, 128, 3, 3)
    assert emb.shape == (4, 256)
    assert spec_logits.shape == (4, 3)


@pytest.mark.parametrize("batch_size", [1, 49])
def test_fashion_glassbox_onnx_parity_and_fc1_spatial(tmp_path: Path, batch_size: int) -> None:
    """Verify all 21 outputs of FashionGlassBoxWrapper match between PyTorch and ORT (atol=1e-5)."""
    torch.manual_seed(7)
    if DEFAULT_CASCADE_CKPT.exists():
        base_model, spec_model, _ = load_fashion_cascade(DEFAULT_CASCADE_CKPT, device="cpu")
    else:
        base_model = FashionMNISTLargeCNN(num_classes=10).eval()
        spec_model = FashionMNISTLargeCNN(num_classes=3).eval()

    base_scaler = TemperatureScaler(initial_temperature=1.25).eval()
    spec_scaler = TemperatureScaler(initial_temperature=1.15).eval()
    ood_head = MahalanobisOOD(num_classes=10, embedding_dim=256).eval()
    umap_head = ParametricUMAPHead(embedding_dim=256).eval()

    wrapper = FashionGlassBoxWrapper(
        base_model=base_model,
        specialist_model=spec_model,
        base_scaler=base_scaler,
        spec_scaler=spec_scaler,
        ood_head=ood_head,
        umap_head=umap_head,
        conv1_indices=[0, 3, 7, 11, 15, 19, 24, 31],
        conv2_indices=[1, 6, 12, 20, 29, 40, 51, 63],
        conv3_indices=[2, 10, 25, 42, 67, 88, 105, 127],
    ).eval()

    onnx_path = export_fashion_glassbox_onnx(wrapper, output_path=tmp_path / "fashion_glassbox.onnx")

    x = torch.rand(batch_size, 1, 28, 28, dtype=torch.float32)
    with torch.inference_mode():
        pt_outputs = [t.numpy() for t in wrapper(x)]

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == FASHION_GLASSBOX_OUTPUT_NAMES
    ort_outputs = session.run(None, {session.get_inputs()[0].name: x.numpy()})

    expected_shapes = [
        (batch_size, 10),
        (batch_size, 1),
        (batch_size, 2),
        (batch_size, 8, 28, 28),
        (batch_size, 8, 14, 14),
        (batch_size, 8, 7, 7),
        (batch_size, 32),
        (batch_size, 64),
        (batch_size, 128),
        (batch_size, 256),
        (batch_size, 32, 28, 28),
        (batch_size, 64, 14, 14),
        (batch_size, 128, 7, 7),
        (batch_size, 256, 3, 3),
        (batch_size, 10),
        (batch_size, 3),
        (batch_size, 1),
        (batch_size, 32),
        (batch_size, 64),
        (batch_size, 128),
        (batch_size, 256),
    ]

    assert len(ort_outputs) == 21
    for name, pt_out, ort_out, shape in zip(
        FASHION_GLASSBOX_OUTPUT_NAMES, pt_outputs, ort_outputs, expected_shapes
    ):
        assert ort_out.shape == shape, f"{name}: expected {shape}, got {ort_out.shape}"
        np.testing.assert_allclose(ort_out, pt_out, atol=1e-5, rtol=1e-5, err_msg=f"Mismatch on {name}")

    # Verify fc1_spatial sums exactly to the pre-ReLU embedding
    fc1_bias = base_model.classifier[1].bias.detach().numpy()[None, :]
    reconstructed_emb = np.maximum(0.0, ort_outputs[13].sum(axis=(2, 3)) + fc1_bias)
    np.testing.assert_allclose(reconstructed_emb, ort_outputs[9], atol=1e-5, rtol=1e-5)

    # Verify probabilities sum to 1.0
    np.testing.assert_allclose(ort_outputs[0].sum(axis=1), np.ones(batch_size), atol=1e-5)
    np.testing.assert_allclose(ort_outputs[14].sum(axis=1), np.ones(batch_size), atol=1e-5)
    np.testing.assert_allclose(ort_outputs[15].sum(axis=1), np.ones(batch_size), atol=1e-5)


def test_cascade_routed_flag_and_mass_preserving_fusion(tmp_path: Path) -> None:
    """Verify cascade_routed=1 iff base_pred in {0, 4, 6} and fusion preserves probability mass."""
    torch.manual_seed(99)
    base_model = FashionMNISTLargeCNN(num_classes=10).eval()
    spec_model = FashionMNISTLargeCNN(num_classes=3).eval()

    # Force specialist to strongly prefer slot 0 (T-shirt/top)
    with torch.no_grad():
        spec_model.classifier[4].weight.zero_()
        spec_model.classifier[4].bias.copy_(torch.tensor([3.0, 0.0, -1.0]))

    wrapper = FashionGlassBoxWrapper(
        base_model=base_model,
        specialist_model=spec_model,
        base_scaler=TemperatureScaler(1.0).eval(),
        spec_scaler=TemperatureScaler(1.0).eval(),
        ood_head=MahalanobisOOD(10, 256).eval(),
        umap_head=ParametricUMAPHead(256).eval(),
    ).eval()

    x = torch.rand(1, 1, 28, 28, dtype=torch.float32)

    for target_cls in range(10):
        # Force base_model to predict target_cls cleanly
        with torch.no_grad():
            base_model.classifier[4].weight.zero_()
            bias = torch.full((10,), -2.0)
            bias[target_cls] = 4.0
            base_model.classifier[4].bias.copy_(bias)

        with torch.inference_mode():
            out = wrapper(x)
        cal_probs = out[0][0].numpy()
        base_probs = out[14][0].numpy()
        spec_probs = out[15][0].numpy()
        routed = float(out[16][0, 0].item())

        expected_routed = 1.0 if target_cls in FOCUS_CLASS_IDS else 0.0
        assert routed == expected_routed, f"class {target_cls}: expected routed={expected_routed}, got {routed}"
        np.testing.assert_allclose(cal_probs.sum(), 1.0, atol=1e-6)

        if target_cls in FOCUS_CLASS_IDS:
            focus_mass = base_probs[0] + base_probs[4] + base_probs[6]
            np.testing.assert_allclose(
                [cal_probs[0], cal_probs[4], cal_probs[6]],
                focus_mass * spec_probs,
                atol=1e-6,
            )
            for non_focus in (1, 2, 3, 5, 7, 8, 9):
                np.testing.assert_allclose(cal_probs[non_focus], base_probs[non_focus], atol=1e-6)
        else:
            np.testing.assert_allclose(cal_probs, base_probs, atol=1e-6)


def test_exported_web_fashion_onnx_artifacts() -> None:
    """Verify exported web/models/fashion_baseline.onnx and fashion_glassbox.onnx integrity."""
    assert DEFAULT_FASHION_BASELINE_ONNX.exists(), "web/models/fashion_baseline.onnx missing"
    assert DEFAULT_FASHION_GLASSBOX_ONNX.exists(), "web/models/fashion_glassbox.onnx missing"
    assert not Path(f"{DEFAULT_FASHION_BASELINE_ONNX}.data").exists(), "Unexpected external data sidecar"
    assert not Path(f"{DEFAULT_FASHION_GLASSBOX_ONNX}.data").exists(), "Unexpected external data sidecar"
    assert DEFAULT_FASHION_BASELINE_ONNX.stat().st_size < 100 * 1024

    # Baseline parity against checkpoint
    base_pt = load_fashion_baseline(DEFAULT_BASELINE_CKPT, device="cpu")
    torch.manual_seed(123)
    x = torch.rand(5, 1, 28, 28, dtype=torch.float32)
    with torch.inference_mode():
        pt_logits = base_pt(x).numpy()
    (ort_logits,) = _run_ort(DEFAULT_FASHION_BASELINE_ONNX, x.numpy())
    np.testing.assert_allclose(ort_logits, pt_logits, atol=1e-5, rtol=1e-5)

    # GlassBox 21-output contract
    session = ort.InferenceSession(str(DEFAULT_FASHION_GLASSBOX_ONNX), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == FASHION_GLASSBOX_OUTPUT_NAMES
    ort_out = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    assert len(ort_out) == 21
    assert ort_out[0].shape == (5, 10)
    assert ort_out[13].shape == (5, 256, 3, 3)
    assert ort_out[16].shape == (5, 1)
    assert set(np.unique(ort_out[16]).tolist()).issubset({0.0, 1.0})


def test_exported_web_fashion_test_atlas_integrity() -> None:
    """Verify web/models/fashion_test_atlas.json schema, metrics, uncapped mistake parity, and 30-item gallery."""
    assert DEFAULT_FASHION_TEST_ATLAS.exists(), "web/models/fashion_test_atlas.json missing"
    assert DEFAULT_FASHION_TEST_ATLAS.stat().st_size < 2.5 * 1024 * 1024, "Expected fashion_test_atlas.json < 2.5 MB"

    atlas = json.loads(DEFAULT_FASHION_TEST_ATLAS.read_text(encoding="utf-8"))
    assert atlas["count"] == 10_000
    assert atlas["class_names"] == FASHION_CLASSES
    assert atlas["short_names"] == FASHION_SHORT_NAMES
    assert atlas["focus_class_ids"] == list(FOCUS_CLASS_IDS)
    assert atlas["test_acc"] >= 92.8
    assert atlas["base_large_test_acc"] >= 92.0
    assert atlas["baseline"]["test_acc"] >= 84.0
    assert atlas["cascade_routed_count"] > 2_000

    for key in ("x", "y", "true", "pred", "conf", "ood"):
        assert len(atlas[key]) == 10_000

    cm = np.array(atlas["confusion_matrix"])
    base_cm = np.array(atlas["baseline"]["confusion_matrix"])
    assert cm.shape == (10, 10) and int(cm.sum()) == 10_000
    assert base_cm.shape == (10, 10) and int(base_cm.sum()) == 10_000

    # Uncapped mistake lists must match exact off-diagonal totals from both confusion matrices
    hard_mistakes = atlas["mistakes"]
    base_mistakes = atlas["baseline"]["mistakes"]
    assert len(hard_mistakes) == int(cm.sum() - np.trace(cm))
    assert len(base_mistakes) == int(base_cm.sum() - np.trace(base_cm))

    hard_pair_counts: dict[tuple[int, int], int] = {}
    base_pair_counts: dict[tuple[int, int], int] = {}
    png_map = atlas.get("mistake_pngs") or {}

    for m in hard_mistakes:
        pair = (int(m["true"]), int(m["pred"]))
        hard_pair_counts[pair] = hard_pair_counts.get(pair, 0) + 1
        b64 = m.get("png") or png_map.get(str(m["index"]))
        assert isinstance(b64, str) and len(b64) > 0, f"Missing PNG for cascade mistake #{m['index']}"

    for m in base_mistakes:
        pair = (int(m["true"]), int(m["pred"]))
        base_pair_counts[pair] = base_pair_counts.get(pair, 0) + 1
        b64 = m.get("png") or png_map.get(str(m["index"]))
        assert isinstance(b64, str) and len(b64) > 0, f"Missing PNG for baseline mistake #{m['index']}"

    for r in range(10):
        for c in range(10):
            if r != c:
                assert hard_pair_counts.get((r, c), 0) == int(cm[r, c]), f"Cascade cell ({r}, {c}) count mismatch"
                assert base_pair_counts.get((r, c), 0) == int(base_cm[r, c]), f"Baseline cell ({r}, {c}) count mismatch"

    # Spot-check decoding one mistake PNG as a 28x28 image
    sample_b64 = hard_mistakes[0].get("png") or png_map[str(hard_mistakes[0]["index"])]
    with Image.open(io.BytesIO(base64.b64decode(sample_b64))) as im:
        assert im.size == (28, 28)

    # Sample gallery: 30 items (3 per class 0..9), valid 28x28 grayscale PNGs
    gallery = atlas["sample_gallery"]
    assert len(gallery) == 30
    label_counts = [0] * 10
    for item in gallery:
        lbl = item["label"]
        assert 0 <= lbl < 10
        assert item["name"] == FASHION_CLASSES[lbl]
        assert isinstance(item["index"], int)
        raw_png = base64.b64decode(item["png"])
        with Image.open(io.BytesIO(raw_png)) as im:
            assert im.size == (28, 28)
        label_counts[lbl] += 1
    assert label_counts == [3] * 10


def test_exported_web_fashion_neuron_atlas_and_sprites_integrity() -> None:
    """Verify web/models/fashion_neuron_atlas.json and 112x13720 sprite sheet integrity."""
    assert DEFAULT_FASHION_NEURON_ATLAS.exists(), "web/models/fashion_neuron_atlas.json missing"
    assert DEFAULT_FASHION_NEURON_SPRITES.exists(), "web/models/fashion_neuron_sprites.png missing"

    atlas = json.loads(DEFAULT_FASHION_NEURON_ATLAS.read_text(encoding="utf-8"))
    assert atlas["sprite_cols"] == 4
    assert atlas["sprite_rows"] == 490
    assert atlas["tile_size"] == 28
    assert atlas["class_names"] == FASHION_CLASSES
    assert atlas["short_names"] == FASHION_SHORT_NAMES
    assert len(atlas["fc2_weights"]) == 10
    assert len(atlas["fc2_weights"][0]) == 256
    assert len(atlas["fc2_bias"]) == 10

    expected_counts = {"1": 32, "2": 64, "3": 128, "4": 256, "5": 10}
    total = 0
    for key, count in expected_counts.items():
        entries = atlas["layers"][key]
        assert len(entries) == count
        total += count
        for idx, entry in enumerate(entries):
            assert entry["idx"] == idx
            assert entry["is_combination"] is (key != "1")
            assert len(entry["class_profile"]) == 10
            if key == "1":
                assert len(entry["kernel"]) == 9
    assert total == 490

    with Image.open(DEFAULT_FASHION_NEURON_SPRITES) as img:
        assert img.size == (4 * 28, 490 * 28)
