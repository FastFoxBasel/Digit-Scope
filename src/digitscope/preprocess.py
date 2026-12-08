"""MNIST-faithful preprocessing and horizontal x-overlap multi-digit segmentation.

Designed for 1:1 numerical parity with ``web/preprocess.js`` (max_diff < 1e-4):
- Automatic polarity inversion (dark ink on light paper -> white ink on black)
- 8-connected component extraction with tiny-speck filtering
- Iterative horizontal x-overlap bounding-box merging (>40% overlap keeps
  two-stroke '4', '5', '7' intact as one digit)
- Exact 1998 MNIST center-of-mass framing (aspect-preserving 20x20 bilinear
  resize -> center inside 28x28 -> sub-pixel center-of-mass shift to (14, 14))
- Standard MNIST normalization: (x - 0.1307) / 0.3081
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


@dataclass(frozen=True)
class DigitBox:
    """Axis-aligned inclusive-exclusive bounding box ``[x0, x1) x [y0, y1)``."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class SegmentedDigit:
    """One segmented digit box alongside its normalized and raw [0, 1] 28x28 tensors."""

    box: DigitBox
    image_28x28: np.ndarray       # float32 [28, 28] in [0, 1]
    normalized_28x28: np.ndarray  # float32 [28, 28] normalized with MNIST stats


def to_grayscale_ink(image: np.ndarray, auto_invert: bool = True) -> np.ndarray:
    """Convert an HxW or HxWxC image to float32 [0, 1] with white ink on black background."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        # Standard Rec.601 luminance on first 3 channels
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    if arr.size == 0:
        return arr.astype(np.float32)

    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    if auto_invert:
        # Inspect border pixels: if background is bright (e.g. paper photo), invert
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
        if float(np.median(border)) > 0.5:
            arr = 1.0 - arr

    return arr.astype(np.float32, copy=False)


def _find_component_boxes(
    ink: np.ndarray,
    ink_threshold: float = 0.08,
    min_pixels: int = 4,
    min_peak: float = 0.15,
) -> list[DigitBox]:
    """Find 8-connected ink component bounding boxes, dropping tiny specks."""
    h, w = ink.shape
    mask = ink >= ink_threshold
    visited = np.zeros((h, w), dtype=np.bool_)
    boxes: list[DigitBox] = []

    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue

        queue: deque[tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        min_x = max_x = sx
        min_y = max_y = sy
        pixel_count = 0
        peak = 0.0

        while queue:
            cy, cx = queue.popleft()
            pixel_count += 1
            val = float(ink[cy, cx])
            peak = max(peak, val)
            min_x = min(min_x, cx)
            max_x = max(max_x, cx)
            min_y = min(min_y, cy)
            max_y = max(max_y, cy)

            y_lo = max(0, cy - 1)
            y_hi = min(h - 1, cy + 1)
            x_lo = max(0, cx - 1)
            x_hi = min(w - 1, cx + 1)
            for ny in range(y_lo, y_hi + 1):
                for nx in range(x_lo, x_hi + 1):
                    if mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))

        if pixel_count >= min_pixels and peak >= min_peak:
            boxes.append(DigitBox(min_x, min_y, max_x + 1, max_y + 1))

    return boxes


def _x_overlap_ratio(a: DigitBox, b: DigitBox) -> float:
    """Horizontal overlap divided by the narrower box's width."""
    overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
    if overlap <= 0:
        return 0.0
    min_w = min(a.width, b.width)
    return overlap / float(min_w) if min_w > 0 else 0.0


def merge_overlapping_x_boxes(
    boxes: list[DigitBox],
    overlap_threshold: float = 0.40,
) -> list[DigitBox]:
    """Iteratively merge boxes whose horizontal intervals overlap by > overlap_threshold.

    Keeps multi-stroke digits ('4', '5', '7') unified as a single bounding box,
    then returns boxes sorted left-to-right.
    """
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            for j in range(i + 1, n):
                if _x_overlap_ratio(merged[i], merged[j]) > overlap_threshold:
                    a, b = merged[i], merged[j]
                    merged[i] = DigitBox(
                        x0=min(a.x0, b.x0),
                        y0=min(a.y0, b.y0),
                        x1=max(a.x1, b.x1),
                        y1=max(a.y1, b.y1),
                    )
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break

    merged.sort(key=lambda b: (b.x0, b.y0))
    return merged


def bilinear_resize(src: np.ndarray, dst_h: int, dst_w: int) -> np.ndarray:
    """Exact center-aligned bilinear resize matching ``web/preprocess.js``."""
    src_h, src_w = src.shape
    out = np.zeros((dst_h, dst_w), dtype=np.float32)

    scale_y = src_h / float(dst_h)
    scale_x = src_w / float(dst_w)

    for dy in range(dst_h):
        sy = (dy + 0.5) * scale_y - 0.5
        sy = min(max(sy, 0.0), float(src_h - 1))
        y0 = int(np.floor(sy))
        y1 = min(y0 + 1, src_h - 1)
        wy = sy - y0

        for dx in range(dst_w):
            sx = (dx + 0.5) * scale_x - 0.5
            sx = min(max(sx, 0.0), float(src_w - 1))
            x0 = int(np.floor(sx))
            x1 = min(x0 + 1, src_w - 1)
            wx = sx - x0

            top = src[y0, x0] * (1.0 - wx) + src[y0, x1] * wx
            bot = src[y1, x0] * (1.0 - wx) + src[y1, x1] * wx
            out[dy, dx] = top * (1.0 - wy) + bot * wy

    return out


def bilinear_shift(img: np.ndarray, shift_y: float, shift_x: float) -> np.ndarray:
    """Sub-pixel bilinear translation matching ``web/preprocess.js`` (zero-padded)."""
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.float32)

    for dy in range(h):
        sy = dy - shift_y
        y0 = int(np.floor(sy))
        y1 = y0 + 1
        wy = sy - y0

        for dx in range(w):
            sx = dx - shift_x
            x0 = int(np.floor(sx))
            x1 = x0 + 1
            wx = sx - x0

            v00 = img[y0, x0] if (0 <= y0 < h and 0 <= x0 < w) else 0.0
            v01 = img[y0, x1] if (0 <= y0 < h and 0 <= x1 < w) else 0.0
            v10 = img[y1, x0] if (0 <= y1 < h and 0 <= x0 < w) else 0.0
            v11 = img[y1, x1] if (0 <= y1 < h and 0 <= x1 < w) else 0.0

            top = v00 * (1.0 - wx) + v01 * wx
            bot = v10 * (1.0 - wx) + v11 * wx
            out[dy, dx] = top * (1.0 - wy) + bot * wy

    return out


def center_of_mass(img: np.ndarray) -> tuple[float, float]:
    """Return ``(cy, cx)`` intensity-weighted center of mass."""
    total = float(img.sum())
    if total <= 1e-8:
        return (img.shape[0] - 1) / 2.0, (img.shape[1] - 1) / 2.0
    ys = np.arange(img.shape[0], dtype=np.float32)[:, None]
    xs = np.arange(img.shape[1], dtype=np.float32)[None, :]
    cy = float((img * ys).sum() / total)
    cx = float((img * xs).sum() / total)
    return cy, cx


def frame_digit_mnist(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact MNIST framing to a cropped white-on-black ink patch.

    1. Aspect-preserving resize so ``max(h, w) == 20``.
    2. Place centered inside a ``28x28`` canvas.
    3. Shift so pixel center-of-mass sits at ``(14.0, 14.0)``.
    4. Return ``(image_28x28_in_0_1, normalized_28x28)``.
    """
    h, w = crop.shape
    if h == 0 or w == 0 or float(crop.max()) <= 1e-6:
        zeros = np.zeros((28, 28), dtype=np.float32)
        return zeros, (zeros - MNIST_MEAN) / MNIST_STD

    if h >= w:
        new_h = 20
        new_w = max(1, round(w * (20.0 / h)))
    else:
        new_w = 20
        new_h = max(1, round(h * (20.0 / w)))

    resized = bilinear_resize(crop, new_h, new_w)

    canvas = np.zeros((28, 28), dtype=np.float32)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    cy, cx = center_of_mass(canvas)
    # Clamp shift slightly so thin strokes near edges stay inside 28x28
    shift_y = float(np.clip(14.0 - cy, -4.0, 4.0))
    shift_x = float(np.clip(14.0 - cx, -4.0, 4.0))
    framed = np.clip(bilinear_shift(canvas, shift_y, shift_x), 0.0, 1.0).astype(np.float32)

    normalized = ((framed - MNIST_MEAN) / MNIST_STD).astype(np.float32)
    return framed, normalized


def segment_and_preprocess(
    image: np.ndarray,
    *,
    auto_invert: bool = True,
    ink_threshold: float = 0.08,
    min_pixels: int = 4,
    overlap_threshold: float = 0.40,
) -> list[SegmentedDigit]:
    """Segment a canvas/photo into left-to-right MNIST-framed digits."""
    ink = to_grayscale_ink(image, auto_invert=auto_invert)
    raw_boxes = _find_component_boxes(
        ink,
        ink_threshold=ink_threshold,
        min_pixels=min_pixels,
    )
    if not raw_boxes:
        return []

    merged_boxes = merge_overlapping_x_boxes(raw_boxes, overlap_threshold=overlap_threshold)

    results: list[SegmentedDigit] = []
    for box in merged_boxes:
        crop = ink[box.y0 : box.y1, box.x0 : box.x1]
        framed, normalized = frame_digit_mnist(crop)
        results.append(SegmentedDigit(box=box, image_28x28=framed, normalized_28x28=normalized))

    return results
