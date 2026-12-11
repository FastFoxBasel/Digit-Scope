"""Tests for mechanistic neuron interpretability atlas generation and BN folding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from digitscope.models import HardenedCNN
from digitscope.neuron_atlas import (
    DEFAULT_NEURON_JSON,
    DEFAULT_NEURON_SPRITES,
    classify_conv1_kernel,
    describe_spatial_focus,
    fold_conv_bn,
)


def test_fold_conv_bn_matches_pytorch_conv_plus_bn() -> None:
    torch.manual_seed(0)
    model = HardenedCNN().eval()
    # Give BN non-trivial running stats and affine parameters
    with torch.no_grad():
        model.bn1.running_mean.uniform_(-0.5, 0.5)
        model.bn1.running_var.uniform_(0.2, 2.5)
        model.bn1.weight.uniform_(0.5, 1.5)
        model.bn1.bias.uniform_(-0.4, 0.4)

    w_eff, b_eff = fold_conv_bn(model.conv1, model.bn1)
    x = torch.randn(4, 1, 28, 28)

    expected = F.relu(model.bn1(model.conv1(x)))
    actual = F.relu(F.conv2d(x, w_eff, b_eff, padding=1))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_classify_conv1_kernel_distinguishes_geometry() -> None:
    vert_edge = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    title_v, _ = classify_conv1_kernel(vert_edge)
    assert "Left stroke boundary" in title_v

    horiz_edge = np.array([[-1.0, -1.0, -1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    title_h, _ = classify_conv1_kernel(horiz_edge)
    assert "Top stroke boundary" in title_h

    bright_fill = np.ones((3, 3))
    title_b, _ = classify_conv1_kernel(bright_fill)
    assert "Bright ink" in title_b

    dark_bg = -np.ones((3, 3))
    title_d, _ = classify_conv1_kernel(dark_bg)
    assert "Negative-space" in title_d


def test_describe_spatial_focus_identifies_corner_and_spread() -> None:
    m = np.zeros((7, 7), dtype=np.float32)
    m[0:2, 5:7] = 1.0
    focus = describe_spatial_focus(m)
    assert focus["label"] == "upper-right"

    uniform = np.ones((7, 7), dtype=np.float32)
    assert describe_spatial_focus(uniform)["label"] == "full-digit"


def test_exported_web_neuron_atlas_and_sprites_integrity() -> None:
    assert Path(DEFAULT_NEURON_JSON).exists(), "web/models/neuron_atlas.json missing"
    assert Path(DEFAULT_NEURON_SPRITES).exists(), "web/models/neuron_sprites.png missing"

    atlas = json.loads(Path(DEFAULT_NEURON_JSON).read_text(encoding="utf-8"))
    expected_counts = {"1": 24, "2": 24, "3": 48, "4": 64, "5": 10}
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

    assert total == 170
    assert len(atlas["fc2_weights"]) == 10
    assert len(atlas["fc2_weights"][0]) == 64

    with Image.open(DEFAULT_NEURON_SPRITES) as img:
        assert img.size == (4 * 28, 170 * 28)
