"""Tests for MNIST center-of-mass framing, x-overlap merging, and Python<->JS parity."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from digitscope.preprocess import (
    DigitBox,
    center_of_mass,
    merge_overlapping_x_boxes,
    segment_and_preprocess,
    to_grayscale_ink,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JS_PREPROCESS = REPO_ROOT / "web" / "preprocess.js"


def _make_two_stroke_five(h: int = 80, w: int = 80) -> np.ndarray:
    """Two vertically disconnected strokes forming a '5' (top bar + lower body)."""
    img = np.zeros((h, w), dtype=np.float32)
    # Disconnected top horizontal bar
    img[14:20, 26:56] = 1.0
    # Gap of 5 rows -> vertical stem + lower loop
    img[25:46, 26:32] = 1.0
    img[40:46, 26:54] = 1.0
    img[40:64, 48:54] = 1.0
    img[58:64, 24:54] = 1.0
    return img


def _make_two_stroke_seven(h: int = 80, w: int = 80) -> np.ndarray:
    """Two disconnected strokes forming a crossed '7'."""
    img = np.zeros((h, w), dtype=np.float32)
    # Main '7' stroke
    img[12:18, 22:58] = 1.0
    for i in range(44):
        x = round(54 - i * 0.55)
        img[18 + i, x - 2 : x + 3] = 1.0
    # Disconnected floating crossbar slightly offset to the left/right
    img[38:43, 20:32] = 1.0
    return img


def _make_multi_digit_2026(h: int = 64, w: int = 200) -> np.ndarray:
    """Four horizontally separated digit-like blocks representing '2026'."""
    img = np.zeros((h, w), dtype=np.float32)
    # Digit 0 at x=[12..34]
    img[16:48, 12:34] = 0.9
    # Digit 1 at x=[56..78] (two stacked strokes to test merging inside multi-digit)
    img[14:22, 56:78] = 1.0
    img[28:50, 58:76] = 1.0
    # Digit 2 at x=[104..128]
    img[16:48, 104:128] = 0.85
    # Digit 3 at x=[152..176]
    img[16:48, 152:176] = 0.95
    # Tiny 2-pixel noise speck that should be dropped
    img[5, 5:7] = 0.9
    return img


def test_two_stroke_five_merges_into_single_digit() -> None:
    img = _make_two_stroke_five()
    digits = segment_and_preprocess(img)
    assert len(digits) == 1
    assert digits[0].image_28x28.shape == (28, 28)
    assert digits[0].normalized_28x28.shape == (28, 28)


def test_two_stroke_seven_merges_into_single_digit() -> None:
    img = _make_two_stroke_seven()
    digits = segment_and_preprocess(img)
    assert len(digits) == 1


def test_multi_digit_splits_left_to_right_and_drops_specks() -> None:
    img = _make_multi_digit_2026()
    digits = segment_and_preprocess(img)
    assert len(digits) == 4
    xs = [d.box.x0 for d in digits]
    assert xs == sorted(xs)


def test_center_of_mass_invariant_on_off_center_digit() -> None:
    # Draw a small vertical bar pushed far into the top-left corner
    img = np.zeros((100, 100), dtype=np.float32)
    img[4:30, 5:14] = 1.0
    digits = segment_and_preprocess(img)
    assert len(digits) == 1
    cy, cx = center_of_mass(digits[0].image_28x28)
    assert abs(cy - 14.0) < 0.75
    assert abs(cx - 14.0) < 0.75


def test_auto_invert_dark_ink_on_light_paper() -> None:
    paper = np.ones((64, 64), dtype=np.float32) * 0.95
    paper[20:44, 24:36] = 0.05  # dark ink on bright paper
    ink = to_grayscale_ink(paper, auto_invert=True)
    assert ink[0, 0] < 0.1
    assert ink[30, 30] > 0.9


def test_merge_overlapping_x_boxes_threshold() -> None:
    # >40% overlap -> merged
    a = DigitBox(10, 10, 30, 20)
    b = DigitBox(20, 25, 40, 45)  # overlap=10, min_w=20 -> 50%
    merged = merge_overlapping_x_boxes([a, b], overlap_threshold=0.40)
    assert len(merged) == 1
    assert merged[0] == DigitBox(10, 10, 40, 45)

    # <40% overlap -> kept separate
    c = DigitBox(25, 25, 45, 45)  # overlap=5, min_w=20 -> 25%
    separate = merge_overlapping_x_boxes([a, c], overlap_threshold=0.40)
    assert len(separate) == 2


def test_python_js_preprocessing_parity() -> None:
    """Assert Python preprocess.py and web/preprocess.js agree within max_diff < 1e-4."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not available to verify JS parity")

    test_cases = {
        "two_stroke_five": _make_two_stroke_five(),
        "multi_digit_2026": _make_multi_digit_2026(),
        "paper_photo": 1.0 - _make_two_stroke_five() * 0.85,
    }

    payload = {
        name: {"h": img.shape[0], "w": img.shape[1], "data": img.ravel().tolist()}
        for name, img in test_cases.items()
    }

    js_script = f"""
    const fs = require('fs');
    const pre = require({json.dumps(str(JS_PREPROCESS))});
    const input = JSON.parse(fs.readFileSync(0, 'utf8'));
    const out = {{}};
    for (const [name, item] of Object.entries(input)) {{
      const res = pre.segmentAndPreprocess(Float32Array.from(item.data), item.h, item.w);
      out[name] = res.map(d => ({{
        box: d.box,
        image: Array.from(d.image28x28),
        normalized: Array.from(d.normalized28x28),
      }}));
    }}
    process.stdout.write(JSON.stringify(out));
    """

    proc = subprocess.run(
        [node, "-e", js_script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    js_results = json.loads(proc.stdout)

    for name, img in test_cases.items():
        py_digits = segment_and_preprocess(img)
        js_digits = js_results[name]
        assert len(py_digits) == len(js_digits), f"Count mismatch on {name}"

        for py_d, js_d in zip(py_digits, js_digits):
            assert (py_d.box.x0, py_d.box.y0, py_d.box.x1, py_d.box.y1) == (
                js_d["box"]["x0"],
                js_d["box"]["y0"],
                js_d["box"]["x1"],
                js_d["box"]["y1"],
            )
            js_norm = np.asarray(js_d["normalized"], dtype=np.float32).reshape(28, 28)
            max_diff = float(np.max(np.abs(py_d.normalized_28x28 - js_norm)))
            assert max_diff < 1e-4, f"Python/JS parity drift on {name}: max_diff={max_diff}"
