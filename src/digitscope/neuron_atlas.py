"""Mechanistic interpretability atlas for every learned neuron in HardenedCNN.

Extracts real BN-folded kernels, inter-layer connection weights, 10k MNIST
digit-selectivity profiles, spatial focus regions, activation-weighted prototypes,
and top-3 maximally activating MNIST examples with spatial heat overlays for all
170 learned neurons (24 Conv1 + 24 Conv2 + 48 Conv3 + 64 FC1 + 10 Output).

Run:
    python -m digitscope.neuron_atlas

Produces:
- web/models/neuron_atlas.json   (metadata, BN-folded Conv1 kernels, FC2 weights,
                                  top upstream/downstream wiring, 0-9 selectivity)
- web/models/neuron_sprites.png  (170 x 4 grid of 28x28 RGB prototype + top-3 tiles)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from digitscope.data import MNIST_MEAN, MNIST_STD, get_mnist_loaders, set_seed
from digitscope.models import HardenedCNN

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HARDENED_CKPT = REPO_ROOT / "artifacts" / "hardened.pt"
DEFAULT_NEURON_JSON = REPO_ROOT / "web" / "models" / "neuron_atlas.json"
DEFAULT_NEURON_SPRITES = REPO_ROOT / "web" / "models" / "neuron_sprites.png"

# Matches FILTER_PALETTE in web/xray-network.js exactly so every neuron's
# spatial heatmap matches its node & synapse hue in the live simulator.
FILTER_PALETTE: list[tuple[int, int, int]] = [
    (251, 113, 133),  # rose
    (56, 189, 248),   # sky
    (250, 204, 21),   # amber
    (52, 211, 153),   # emerald
    (167, 139, 250),  # violet
    (251, 146, 60),   # orange
    (45, 212, 191),   # teal
    (244, 114, 182),  # pink
]


def fold_conv_bn(
    conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold a BatchNorm2d layer into its preceding Conv2d layer exactly."""
    w = conv.weight.detach().float()
    b = (
        conv.bias.detach().float()
        if conv.bias is not None
        else torch.zeros(w.size(0), dtype=w.dtype, device=w.device)
    )
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()

    scale = gamma / torch.sqrt(var + bn.eps)
    w_eff = w * scale.view(-1, 1, 1, 1)
    b_eff = (b - mean) * scale + beta
    return w_eff, b_eff


def classify_conv1_kernel(kernel_3x3: np.ndarray) -> tuple[str, str]:
    """Classify a 3x3 BN-folded Conv1 kernel by its real geometric structure."""
    k = kernel_3x3.astype(np.float64)
    abs_sum = float(np.abs(k).sum())
    if abs_sum < 1e-6:
        return "Dormant 3×3 filter", "Near-zero kernel weights; produces minimal response."

    total = float(k.sum())
    polarity = total / abs_sum

    # Directional gradient projections
    gx = float(k[:, 2].sum() - k[:, 0].sum())  # + means bright on right, dark on left
    gy = float(k[2, :].sum() - k[0, :].sum())  # + means bright on bottom, dark on top
    grad_mag = math.hypot(gx, gy) / abs_sum

    center = float(k[1, 1])
    surround = float((total - center) / 8.0)
    center_contrast = (center - surround) / (abs_sum / 9.0 + 1e-6)

    if polarity > 0.62:
        return (
            "Bright ink / stroke fill",
            "Positive 3×3 weights across the patch; fires wherever foreground white ink is present.",
        )
    if polarity < -0.62:
        # Check whether the negative-space filter also has a clear directional ink-suppression tilt
        k_centered = k - k.mean()
        c_abs = float(np.abs(k_centered).sum())
        if c_abs > 1e-6:
            cgx = float(k_centered[:, 2].sum() - k_centered[:, 0].sum())
            cgy = float(k_centered[2, :].sum() - k_centered[0, :].sum())
            if math.hypot(cgx, cgy) / c_abs > 0.35:
                ang = math.degrees(math.atan2(-cgy, -cgx))  # direction of strongest negative (ink-suppressing) weight
                dir_idx = int(round(ang / 45.0)) % 8
                dir_names = [
                    "right-weighted",
                    "lower-right",
                    "bottom-weighted",
                    "lower-left",
                    "left-weighted",
                    "upper-left",
                    "top-weighted",
                    "upper-right",
                ]
                d_lbl = dir_names[dir_idx]
                return (
                    f"Negative-space ({d_lbl})",
                    f"Negative 3×3 weights with positive bias (strongest ink suppression on the {d_lbl} side); maps empty space & stroke silhouettes.",
                )
        return (
            "Negative-space / background mask",
            "Negative 3×3 weights paired with positive bias; fires on empty background and ink-free cavities.",
        )

    if grad_mag > 0.28:
        angle_deg = math.degrees(math.atan2(gy, gx))  # [-180, 180]
        # Bin into 8 clean geometric orientations
        sector = int(round(angle_deg / 45.0)) % 8
        orientations = {
            0: (
                "Left stroke boundary",
                "Detects dark-to-bright transitions moving right (left edge of vertical strokes).",
            ),
            1: (
                "Upper-left diagonal edge",
                "Detects diagonal edges where bright ink lies below-right of dark space.",
            ),
            2: (
                "Top stroke boundary",
                "Detects dark-to-bright transitions moving downward (top edge of horizontal bars & loops).",
            ),
            3: (
                "Upper-right diagonal edge",
                "Detects diagonal edges where bright ink lies below-left of dark space.",
            ),
            4: (
                "Right stroke boundary",
                "Detects bright-to-dark transitions moving right (right edge of vertical strokes).",
            ),
            5: (
                "Lower-right diagonal edge",
                "Detects diagonal edges where bright ink lies above-left of dark space.",
            ),
            6: (
                "Bottom stroke boundary",
                "Detects bright-to-dark transitions moving downward (bottom edge of strokes & loops).",
            ),
            7: (
                "Lower-left diagonal edge",
                "Detects diagonal edges where bright ink lies above-right of dark space.",
            ),
        }
        return orientations[sector]

    if center_contrast > 0.9:
        return (
            "Center-bright stroke tip",
            "Excitatory center with inhibitory surround; fires on tight stroke endpoints, peaks, and thin ridges.",
        )
    if center_contrast < -0.9:
        return (
            "Center-dark notch / hole edge",
            "Inhibitory center with excitatory surround; fires along stroke gaps, concavities, and inner loop margins.",
        )

    return (
        "Corner / multi-edge texture",
        "Mixed positive and negative weights tuned to stroke corners, junctions, and curvature changes.",
    )


def describe_spatial_focus(spatial_map: np.ndarray) -> dict:
    """Compute center-of-mass and readable spatial region from a 2D activation/weight map."""
    m = np.maximum(spatial_map.astype(np.float64), 0.0)
    total = float(m.sum())
    h, w = m.shape
    if total < 1e-8:
        return {"cx": 0.5, "cy": 0.5, "spread": 1.0, "label": "diffuse"}

    yy, xx = np.mgrid[0:h, 0:w]
    cx = float((m * (xx + 0.5) / w).sum() / total)
    cy = float((m * (yy + 0.5) / h).sum() / total)
    var = float((m * (((xx + 0.5) / w - cx) ** 2 + ((yy + 0.5) / h - cy) ** 2)).sum() / total)
    spread = math.sqrt(max(0.0, var))

    if spread > 0.30:
        region = "full-digit"
    else:
        v_band = "upper" if cy < 0.42 else ("lower" if cy > 0.58 else "mid")
        h_band = "left" if cx < 0.42 else ("right" if cx > 0.58 else "center")
        if v_band == "mid" and h_band == "center":
            region = "center"
        elif h_band == "center":
            region = v_band
        elif v_band == "mid":
            region = h_band
        else:
            region = f"{v_band}-{h_band}"

    return {
        "cx": round(cx, 3),
        "cy": round(cy, 3),
        "spread": round(spread, 3),
        "label": region,
    }


def _selectivity_stats(class_means: np.ndarray, active_frac: float) -> tuple[list[float], list[int], float, bool]:
    """Return (normalized_profile[10], preferred_digits, normalized_entropy, is_dormant)."""
    cm = np.maximum(class_means.astype(np.float64), 0.0)
    peak = float(cm.max())
    if peak < 1e-6 or active_frac < 0.008:
        return [0.0] * 10, [], 1.0, True

    norm_profile = [round(float(v / peak), 3) for v in cm]
    probs = cm / float(cm.sum())
    ent = -float(np.sum(probs[probs > 1e-12] * np.log(probs[probs > 1e-12])))
    ent_norm = ent / math.log(10.0)

    order = np.argsort(-cm)
    preferred = [int(d) for d in order if cm[d] >= 0.65 * peak][:4]
    return norm_profile, preferred, float(ent_norm), False


def _pick_diverse_top_examples(
    scores: np.ndarray,
    labels: np.ndarray,
    k: int = 3,
    prefer_diverse: bool = True,
) -> list[int]:
    """Pick top-k activating image indices (preferring distinct digits for shared features)."""
    if scores.size == 0 or float(scores.max()) <= 1e-7:
        return []
    cand_count = min(40, int(scores.size))
    top_idx = np.argpartition(-scores, cand_count - 1)[:cand_count]
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    if not prefer_diverse:
        return [int(i) for i in top_idx[:k]]

    chosen: list[int] = []
    seen_labels: set[int] = set()
    for idx in top_idx:
        if scores[idx] <= 1e-7:
            break
        lbl = int(labels[idx])
        if lbl not in seen_labels:
            chosen.append(int(idx))
            seen_labels.add(lbl)
            if len(chosen) == k:
                return chosen

    for idx in top_idx:
        if int(idx) not in chosen and scores[idx] > 1e-7:
            chosen.append(int(idx))
            if len(chosen) == k:
                break
    return chosen


def _upsample_28(map_2d: np.ndarray) -> np.ndarray:
    """Bilinearly upsample any 2D array to 28x28 float32."""
    if map_2d.shape == (28, 28):
        return map_2d.astype(np.float32)
    t = torch.from_numpy(map_2d.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(28, 28), mode="bilinear", align_corners=False)
    return up.squeeze(0).squeeze(0).numpy()


def _render_overlay_tile(
    gray_28: np.ndarray,
    heat_28: np.ndarray | None,
    color: tuple[int, int, int],
    *,
    heat_alpha: float = 0.72,
) -> np.ndarray:
    """Render a crisp 28x28 RGB tile: grayscale digit + colored spatial activation overlay."""
    g = np.clip(gray_28.astype(np.float32), 0.0, 1.0)
    # Dark graphite base (#0f0f10) + crisp white digit ink
    r = 15.0 + g * 205.0
    gr = 15.0 + g * 205.0
    b = 16.0 + g * 206.0

    if heat_28 is not None:
        h = np.maximum(heat_28.astype(np.float32), 0.0)
        h_max = float(h.max())
        if h_max > 1e-6:
            h = np.power(np.clip(h / h_max, 0.0, 1.0), 0.75)
            a = h * heat_alpha
            r = r * (1.0 - a) + color[0] * a + (255.0 - color[0]) * np.maximum(0.0, h - 0.75) * 0.65
            gr = gr * (1.0 - a) + color[1] * a + (255.0 - color[1]) * np.maximum(0.0, h - 0.75) * 0.65
            b = b * (1.0 - a) + color[2] * a + (255.0 - color[2]) * np.maximum(0.0, h - 0.75) * 0.65

    rgb = np.stack([r, gr, b], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def _render_diverging_spatial_tile(weight_7x7: np.ndarray) -> np.ndarray:
    """Render a signed 7x7 spatial weight map upsampled to 28x28 (blue +, rose -)."""
    up = _upsample_28(weight_7x7)
    peak = float(np.abs(up).max())
    if peak < 1e-6:
        return np.full((28, 28, 3), (15, 15, 16), dtype=np.uint8)
    v = np.clip(up / peak, -1.0, 1.0)
    pos = np.maximum(v, 0.0)
    neg = np.maximum(-v, 0.0)
    r = 15.0 + pos * 56.0 + neg * 236.0
    g = 15.0 + pos * 153.0 + neg * 72.0
    b = 16.0 + pos * 239.0 + neg * 90.0
    return np.clip(np.round(np.stack([r, g, b], axis=-1)), 0, 255).astype(np.uint8)


def _top_weighted_links(
    signed_weights: np.ndarray,
    *,
    layer_idx: int,
    pos_k: int = 4,
    neg_k: int = 2,
    regions: list[str] | None = None,
) -> list[dict]:
    """Extract top positive (excitatory) and negative (inhibitory) connections."""
    w = signed_weights.astype(np.float64)
    max_abs = float(np.abs(w).max())
    if max_abs < 1e-8:
        return []

    links: list[dict] = []
    pos_order = np.argsort(-w)
    for idx in pos_order[:pos_k]:
        val = float(w[idx])
        if val <= 0.0:
            break
        entry: dict = {
            "layer": layer_idx,
            "idx": int(idx),
            "w": round(val, 3),
            "rel": round(val / max_abs, 3),
        }
        if regions is not None:
            entry["region"] = regions[int(idx)]
        links.append(entry)

    neg_order = np.argsort(w)
    for idx in neg_order[:neg_k]:
        val = float(w[idx])
        if val >= 0.0:
            break
        entry = {
            "layer": layer_idx,
            "idx": int(idx),
            "w": round(val, 3),
            "rel": round(val / max_abs, 3),
        }
        if regions is not None:
            entry["region"] = regions[int(idx)]
        links.append(entry)

    return links


@torch.no_grad()
def build_neuron_atlas(
    *,
    hardened_ckpt: Path = DEFAULT_HARDENED_CKPT,
    json_output: Path = DEFAULT_NEURON_JSON,
    sprites_output: Path = DEFAULT_NEURON_SPRITES,
    data_dir: Path = REPO_ROOT / "data",
    seed: int = 42,
) -> dict:
    """Analyze all 170 learned neurons in HardenedCNN and export JSON + sprite sheet."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(hardened_ckpt, map_location=device, weights_only=True)
    model = HardenedCNN().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 1. Fold BatchNorm into Conv1, Conv2, Conv3 for exact effective weights
    w1_eff, b1_eff = fold_conv_bn(model.conv1, model.bn1)  # [24, 1, 3, 3]
    w2_eff, _ = fold_conv_bn(model.conv2, model.bn2)       # [24, 24, 3, 3]
    w3_eff, _ = fold_conv_bn(model.conv3, model.bn3)       # [48, 24, 3, 3]
    w_fc1 = model.fc1.weight.detach().float().cpu().numpy()  # [64, 48*7*7]
    w_fc2 = model.fc2.weight.detach().float().cpu().numpy()  # [10, 64]
    b_fc2 = model.fc2.bias.detach().float().cpu().numpy()    # [10]

    w1_np = w1_eff.cpu().numpy()
    b1_np = b1_eff.cpu().numpy()
    w2_np = w2_eff.cpu().numpy()
    w3_np = w3_eff.cpu().numpy()

    # 2. Pass 1: Stream all 10,000 MNIST test images to collect real stats & prototypes
    loaders = get_mnist_loaders(data_dir=data_dir, batch_size=256, augment=False, seed=seed)
    test_loader = loaders["test"]
    n_test = len(test_loader.dataset)

    all_imgs_01 = np.zeros((n_test, 28, 28), dtype=np.float32)
    all_labels = np.zeros(n_test, dtype=np.int64)

    c1_scores = np.zeros((n_test, 24), dtype=np.float32)
    c2_scores = np.zeros((n_test, 24), dtype=np.float32)
    c3_scores = np.zeros((n_test, 48), dtype=np.float32)
    fc1_scores = np.zeros((n_test, 64), dtype=np.float32)
    out_scores = np.zeros((n_test, 10), dtype=np.float32)

    c1_spatial_sum = np.zeros((24, 28, 28), dtype=np.float64)
    c2_spatial_sum = np.zeros((24, 14, 14), dtype=np.float64)
    c3_spatial_sum = np.zeros((48, 14, 14), dtype=np.float64)

    c1_proto_num = np.zeros((24, 28, 28), dtype=np.float64)
    c1_proto_den = np.zeros(24, dtype=np.float64)
    c2_proto_num = np.zeros((24, 28, 28), dtype=np.float64)
    c2_proto_den = np.zeros(24, dtype=np.float64)
    c3_proto_num = np.zeros((48, 28, 28), dtype=np.float64)
    c3_proto_den = np.zeros(48, dtype=np.float64)
    fc1_proto_num = np.zeros((64, 28, 28), dtype=np.float64)
    fc1_proto_den = np.zeros(64, dtype=np.float64)
    out_proto_num = np.zeros((10, 28, 28), dtype=np.float64)
    out_proto_den = np.zeros(10, dtype=np.float64)

    offset = 0
    for x, y in test_loader:
        bsz = x.size(0)
        x_dev = x.to(device, non_blocking=True)
        logits, emb, c1, c2, c3 = model.forward_all_layers(x_dev)
        probs = F.softmax(logits, dim=1)

        imgs01 = np.clip(x.numpy()[:, 0] * MNIST_STD + MNIST_MEAN, 0.0, 1.0)
        all_imgs_01[offset : offset + bsz] = imgs01
        all_labels[offset : offset + bsz] = y.numpy()

        c1_np = c1.cpu().numpy()
        c2_np = c2.cpu().numpy()
        c3_np = c3.cpu().numpy()
        emb_np = emb.cpu().numpy()
        probs_np = probs.cpu().numpy()

        # Spatial mean activation matches conv*_energy in GlassBoxWrapper
        c1_e = c1_np.mean(axis=(2, 3))
        c2_e = c2_np.mean(axis=(2, 3))
        c3_e = c3_np.mean(axis=(2, 3))

        c1_scores[offset : offset + bsz] = c1_e
        c2_scores[offset : offset + bsz] = c2_e
        c3_scores[offset : offset + bsz] = c3_e
        fc1_scores[offset : offset + bsz] = emb_np
        out_scores[offset : offset + bsz] = probs_np

        c1_spatial_sum += c1_np.sum(axis=0, dtype=np.float64)
        c2_spatial_sum += c2_np.sum(axis=0, dtype=np.float64)
        c3_spatial_sum += c3_np.sum(axis=0, dtype=np.float64)

        # Activation-squared weighted digit prototypes (crisp composite shapes)
        imgs_flat = imgs01.reshape(bsz, 28 * 28).astype(np.float64)
        for scores_b, p_num, p_den in [
            (c1_e, c1_proto_num, c1_proto_den),
            (c2_e, c2_proto_num, c2_proto_den),
            (c3_e, c3_proto_num, c3_proto_den),
            (emb_np, fc1_proto_num, fc1_proto_den),
            (probs_np, out_proto_num, out_proto_den),
        ]:
            w_sq = (scores_b.astype(np.float64)) ** 2
            p_num += (w_sq.T @ imgs_flat).reshape(-1, 28, 28)
            p_den += w_sq.sum(axis=0)

        offset += bsz

    c1_spatial_mean = c1_spatial_sum / n_test
    c2_spatial_mean = c2_spatial_sum / n_test
    c3_spatial_mean = c3_spatial_sum / n_test

    # Class mean activation tables [C, 10]
    def _class_means(scores: np.ndarray) -> np.ndarray:
        cm = np.zeros((scores.shape[1], 10), dtype=np.float64)
        for d in range(10):
            mask = all_labels == d
            if mask.any():
                cm[:, d] = scores[mask].mean(axis=0)
        return cm

    c1_cm = _class_means(c1_scores)
    c2_cm = _class_means(c2_scores)
    c3_cm = _class_means(c3_scores)
    fc1_cm = _class_means(fc1_scores)
    out_cm = _class_means(out_scores)

    # 3. Pick top-3 examples for every neuron & collect unique image indices for Pass 2
    layer_example_indices: dict[str, list[list[int]]] = {
        "conv1": [],
        "conv2": [],
        "conv3": [],
        "fc1": [],
        "output": [],
    }
    unique_img_ids: set[int] = set()

    for ch in range(24):
        ex = _pick_diverse_top_examples(c1_scores[:, ch], all_labels, k=3, prefer_diverse=True)
        layer_example_indices["conv1"].append(ex)
        unique_img_ids.update(ex)
    for ch in range(24):
        ex = _pick_diverse_top_examples(c2_scores[:, ch], all_labels, k=3, prefer_diverse=True)
        layer_example_indices["conv2"].append(ex)
        unique_img_ids.update(ex)
    for ch in range(48):
        _, _, ent_n, _ = _selectivity_stats(c3_cm[ch], float((c3_scores[:, ch] > 0.05).mean()))
        ex = _pick_diverse_top_examples(c3_scores[:, ch], all_labels, k=3, prefer_diverse=(ent_n > 0.45))
        layer_example_indices["conv3"].append(ex)
        unique_img_ids.update(ex)
    for dim in range(64):
        _, _, ent_n, _ = _selectivity_stats(fc1_cm[dim], float((fc1_scores[:, dim] > 0.05).mean()))
        ex = _pick_diverse_top_examples(fc1_scores[:, dim], all_labels, k=3, prefer_diverse=(ent_n > 0.40))
        layer_example_indices["fc1"].append(ex)
        unique_img_ids.update(ex)
    for d in range(10):
        # For output digit d, pick top-3 highest-probability examples of digit d
        d_scores = np.where(all_labels == d, out_scores[:, d], -1.0)
        ex = _pick_diverse_top_examples(d_scores, all_labels, k=3, prefer_diverse=False)
        layer_example_indices["output"].append(ex)
        unique_img_ids.update(ex)

    # 4. Pass 2: Extract exact spatial maps for only the ~350 unique top-example images
    sorted_unique = sorted(unique_img_ids)
    id_to_pos = {img_id: pos for pos, img_id in enumerate(sorted_unique)}
    ex_x = torch.from_numpy(
        ((all_imgs_01[sorted_unique] - MNIST_MEAN) / MNIST_STD)[:, None, :, :]
    ).to(device)
    ex_c1_list, ex_c2_list, ex_c3_list = [], [], []
    for start in range(0, len(sorted_unique), 128):
        _, _, c1_b, c2_b, c3_b = model.forward_all_layers(ex_x[start : start + 128])
        ex_c1_list.append(c1_b.cpu().numpy())
        ex_c2_list.append(c2_b.cpu().numpy())
        ex_c3_list.append(c3_b.cpu().numpy())
    ex_c1 = np.concatenate(ex_c1_list, axis=0) if ex_c1_list else np.zeros((0, 24, 28, 28))
    ex_c2 = np.concatenate(ex_c2_list, axis=0) if ex_c2_list else np.zeros((0, 24, 14, 14))
    ex_c3 = np.concatenate(ex_c3_list, axis=0) if ex_c3_list else np.zeros((0, 48, 14, 14))

    # 5. Precompute inter-layer net signed coupling strengths
    # Conv1 -> Conv2: [24_out, 24_in] sum of 3x3 weights
    w12_net = w2_np.sum(axis=(2, 3))
    # Conv2 -> Conv3: [48_out, 24_in] sum of 3x3 weights
    w23_net = w3_np.sum(axis=(2, 3))
    # Conv3 -> FC1: [64_out, 48_in, 7, 7]
    w34_spatial = w_fc1.reshape(64, 48, 7, 7)
    w34_net = w34_spatial.sum(axis=(2, 3))  # [64, 48]

    # 6. Assemble sprite sheet (170 rows x 4 cols of 28x28 RGB tiles) + metadata
    total_rows = 24 + 24 + 48 + 64 + 10
    sprite_img = np.full((total_rows * 28, 4 * 28, 3), (15, 15, 16), dtype=np.uint8)

    def _put_tile(row: int, col: int, tile_rgb: np.ndarray) -> None:
        sprite_img[row * 28 : (row + 1) * 28, col * 28 : (col + 1) * 28] = tile_rgb

    conv1_entries: list[dict] = []
    conv2_entries: list[dict] = []
    conv3_entries: list[dict] = []
    fc1_entries: list[dict] = []
    output_entries: list[dict] = []

    row_cursor = 0

    # --- Layer 1: Conv1 (24 primitive feature filters) ---
    for ch in range(24):
        k3 = w1_np[ch, 0]
        title, geom_desc = classify_conv1_kernel(k3)
        active_frac = float((c1_scores[:, ch] > 0.05).mean())
        profile, pref, ent_n, dormant = _selectivity_stats(c1_cm[ch], active_frac)
        focus = describe_spatial_focus(c1_spatial_mean[ch])
        color = FILTER_PALETTE[ch % 8]

        proto = c1_proto_num[ch] / max(c1_proto_den[ch], 1e-8)
        if proto.max() > 1e-6:
            proto = proto / proto.max()
        _put_tile(row_cursor, 0, _render_overlay_tile(proto, c1_spatial_mean[ch], color, heat_alpha=0.68))

        ex_ids = layer_example_indices["conv1"][ch]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            pos = id_to_pos[img_id]
            _put_tile(row_cursor, s_idx + 1, _render_overlay_tile(all_imgs_01[img_id], ex_c1[pos, ch], color, heat_alpha=0.72))
            ex_labels.append(int(all_labels[img_id]))

        if dormant:
            sel_txt = "Rarely activates across the 10k MNIST test set."
        elif ent_n > 0.88:
            sel_txt = "Shared low-level feature firing broadly across all digits 0–9."
        else:
            sel_txt = f"Fires strongest on digits {', '.join(map(str, pref))} (focused around {focus['label']})."

        conv1_entries.append({
            "idx": ch,
            "sprite_row": row_cursor,
            "is_combination": False,
            "role_badge": "Primitive feature",
            "rf": "3×3 px",
            "title": title,
            "summary": f"{geom_desc} {sel_txt}",
            "kernel": [round(float(v), 4) for v in k3.reshape(-1)],
            "bias": round(float(b1_np[ch]), 4),
            "class_profile": profile,
            "preferred_digits": pref,
            "active_pct": round(active_frac * 100.0, 1),
            "dormant": dormant,
            "spatial_focus": focus,
            "example_labels": ex_labels,
            "top_inputs": [],
            "top_outputs": _top_weighted_links(w12_net[:, ch], layer_idx=2, pos_k=4, neg_k=2),
        })
        row_cursor += 1

    # --- Layer 2: Conv2+Pool (24 combinations of Conv1 features) ---
    for ch in range(24):
        active_frac = float((c2_scores[:, ch] > 0.05).mean())
        profile, pref, ent_n, dormant = _selectivity_stats(c2_cm[ch], active_frac)
        focus = describe_spatial_focus(c2_spatial_mean[ch])
        color = FILTER_PALETTE[(ch + 2) % 8]

        proto = c2_proto_num[ch] / max(c2_proto_den[ch], 1e-8)
        if proto.max() > 1e-6:
            proto = proto / proto.max()
        _put_tile(row_cursor, 0, _render_overlay_tile(proto, _upsample_28(c2_spatial_mean[ch]), color, heat_alpha=0.68))

        ex_ids = layer_example_indices["conv2"][ch]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            pos = id_to_pos[img_id]
            _put_tile(row_cursor, s_idx + 1, _render_overlay_tile(all_imgs_01[img_id], _upsample_28(ex_c2[pos, ch]), color, heat_alpha=0.74))
            ex_labels.append(int(all_labels[img_id]))

        top_in = _top_weighted_links(w12_net[ch], layer_idx=1, pos_k=4, neg_k=2)
        pos_in = [lnk for lnk in top_in if lnk["w"] > 0]
        neg_in = [lnk for lnk in top_in if lnk["w"] < 0]
        if dormant:
            title = "Sparse / quiet Conv2 combination"
            summary = "Combines Conv1 edges via 3×3 weights but rarely activates on MNIST test digits."
        else:
            lead_parts = [
                f"Conv1 #{lnk['idx']} ({conv1_entries[lnk['idx']]['title'].lower()})"
                for lnk in pos_in[:2]
            ]
            lead_txt = " + ".join(lead_parts) if lead_parts else "multiple Conv1 filters"
            if neg_in:
                lead_txt += f", inhibited by Conv1 #{neg_in[0]['idx']}"
            region_prefix = "" if focus["label"] == "full-digit" else f"{focus['label'].capitalize()} "
            if ent_n > 0.86:
                title = f"{region_prefix}stroke & curve combination".strip().capitalize()
                summary = f"Combines 24 Conv1 filters (led by {lead_txt}) into a mid-level curve/corner detector shared across digits 0–9."
            else:
                d_str = ", ".join(map(str, pref[:3]))
                title = f"{region_prefix}curve feature ({d_str})".strip().capitalize()
                summary = f"Combines 24 Conv1 filters (led by {lead_txt}), firing strongest in the {focus['label']} zone on digits {d_str}."

        conv2_entries.append({
            "idx": ch,
            "sprite_row": row_cursor,
            "is_combination": True,
            "role_badge": "Feature combination (2nd order)",
            "rf": "5×5 px",
            "title": title,
            "summary": summary,
            "class_profile": profile,
            "preferred_digits": pref,
            "active_pct": round(active_frac * 100.0, 1),
            "dormant": dormant,
            "spatial_focus": focus,
            "example_labels": ex_labels,
            "top_inputs": top_in,
            "top_outputs": _top_weighted_links(w23_net[:, ch], layer_idx=3, pos_k=4, neg_k=2),
        })
        row_cursor += 1

    # --- Layer 3: Conv3+Pool (48 part combinations of Conv2 features) ---
    for ch in range(48):
        active_frac = float((c3_scores[:, ch] > 0.05).mean())
        profile, pref, ent_n, dormant = _selectivity_stats(c3_cm[ch], active_frac)
        focus = describe_spatial_focus(c3_spatial_mean[ch])
        color = FILTER_PALETTE[ch % 8]

        proto = c3_proto_num[ch] / max(c3_proto_den[ch], 1e-8)
        if proto.max() > 1e-6:
            proto = proto / proto.max()
        _put_tile(row_cursor, 0, _render_overlay_tile(proto, _upsample_28(c3_spatial_mean[ch]), color, heat_alpha=0.70))

        ex_ids = layer_example_indices["conv3"][ch]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            pos = id_to_pos[img_id]
            _put_tile(row_cursor, s_idx + 1, _render_overlay_tile(all_imgs_01[img_id], _upsample_28(ex_c3[pos, ch]), color, heat_alpha=0.76))
            ex_labels.append(int(all_labels[img_id]))

        top_in = _top_weighted_links(w23_net[ch], layer_idx=2, pos_k=4, neg_k=2)
        pos_ids = [f"Conv2 #{lnk['idx']}" for lnk in top_in if lnk["w"] > 0][:2]
        neg_ids = [f"Conv2 #{lnk['idx']}" for lnk in top_in if lnk["w"] < 0][:1]
        in_clause = ", ".join(pos_ids) if pos_ids else "Conv2 filters"
        if neg_ids:
            in_clause += f" (inhibited by {neg_ids[0]})"

        if dormant:
            title = "Sparse / quiet Conv3 part"
            summary = f"Combines {in_clause}, but stays nearly silent on standard MNIST test digits."
        else:
            region_prefix = "" if focus["label"] == "full-digit" else f"{focus['label'].capitalize()} "
            if ent_n > 0.84:
                title = f"{region_prefix}shared stroke/loop part".strip().capitalize()
                summary = f"Combines {in_clause} over a 10×10 receptive field into a broad structural part used across most digits."
            else:
                d_str = ", ".join(map(str, pref[:3]))
                title = f"{region_prefix}digit part ({d_str})".strip().capitalize()
                summary = f"Combines {in_clause} into a composite loop/hook/stem part focused on the {focus['label']} zone (strongest on {d_str})."

        conv3_entries.append({
            "idx": ch,
            "sprite_row": row_cursor,
            "is_combination": True,
            "role_badge": "Part combination (3rd order)",
            "rf": "10×10 px",
            "title": title,
            "summary": summary,
            "class_profile": profile,
            "preferred_digits": pref,
            "active_pct": round(active_frac * 100.0, 1),
            "dormant": dormant,
            "spatial_focus": focus,
            "example_labels": ex_labels,
            "top_inputs": top_in,
            "top_outputs": _top_weighted_links(w34_net[:, ch], layer_idx=4, pos_k=4, neg_k=2),
        })
        row_cursor += 1

    # --- Layer 4: FC1 emb (64 global combinations of spatially anchored Conv3 parts) ---
    for dim in range(64):
        active_frac = float((fc1_scores[:, dim] > 0.05).mean())
        profile, pref, ent_n, dormant = _selectivity_stats(fc1_cm[dim], active_frac)

        # Positive spatial footprint across the 7x7 pooled Conv3 grid
        w_dim_spatial = w34_spatial[dim]  # [48, 7, 7]
        pos_spatial_7x7 = np.maximum(w_dim_spatial, 0.0).sum(axis=0)
        net_spatial_7x7 = w_dim_spatial.sum(axis=0)
        focus = describe_spatial_focus(pos_spatial_7x7)

        # Region label for each Conv3 channel's peak weight inside this FC1 neuron
        c3_regions = [describe_spatial_focus(np.abs(w_dim_spatial[c]))["label"] for c in range(48)]
        top_in = _top_weighted_links(w34_net[dim], layer_idx=3, pos_k=4, neg_k=2, regions=c3_regions)
        top_out = _top_weighted_links(w_fc2[:, dim], layer_idx=5, pos_k=4, neg_k=3)

        proto = fc1_proto_num[dim] / max(fc1_proto_den[dim], 1e-8)
        if not dormant and proto.max() > 1e-6:
            proto = proto / proto.max()
            _put_tile(row_cursor, 0, _render_overlay_tile(proto, _upsample_28(pos_spatial_7x7), (71, 168, 255), heat_alpha=0.52))
        else:
            _put_tile(row_cursor, 0, _render_diverging_spatial_tile(net_spatial_7x7))

        ex_ids = layer_example_indices["fc1"][dim]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            _put_tile(row_cursor, s_idx + 1, _render_overlay_tile(all_imgs_01[img_id], _upsample_28(pos_spatial_7x7), (71, 168, 255), heat_alpha=0.35))
            ex_labels.append(int(all_labels[img_id]))

        pos_digits = [str(lnk["idx"]) for lnk in top_out if lnk["w"] > 0][:3]
        neg_digits = [str(lnk["idx"]) for lnk in top_out if lnk["w"] < 0][:2]

        if dormant:
            title = "Dormant / pruned FC1 dimension"
            summary = (
                f"Fires on <1% of MNIST digits (ReLU dead/sparse unit). "
                f"Its learned weights point toward digits {', '.join(pos_digits) or '—'} "
                f"and away from {', '.join(neg_digits) or '—'}."
            )
        else:
            d_str = ", ".join(map(str, pref[:3])) if pref else (", ".join(pos_digits) or "mixed")
            title = (
                f"Shared global concept ({d_str})"
                if ent_n > 0.72
                else f"Digit {d_str} composite concept"
            )
            vote_for = ", ".join(pos_digits) if pos_digits else "none"
            vote_against = ", ".join(neg_digits) if neg_digits else "none"
            summary = (
                f"Combines all 48 Conv3 part maps across the 7×7 grid (active on {active_frac * 100:.0f}% of digits). "
                f"Votes FOR digits {vote_for} and AGAINST {vote_against}."
            )

        fc1_entries.append({
            "idx": dim,
            "sprite_row": row_cursor,
            "is_combination": True,
            "role_badge": "Global concept combination",
            "rf": "Full 28×28",
            "title": title,
            "summary": summary,
            "class_profile": profile,
            "preferred_digits": pref,
            "active_pct": round(active_frac * 100.0, 1),
            "dormant": dormant,
            "spatial_focus": focus,
            "example_labels": ex_labels,
            "top_inputs": top_in,
            "top_outputs": top_out,
        })
        row_cursor += 1

    # --- Layer 5: Output (10 digit classifiers) ---
    for d in range(10):
        profile, pref, _, _ = _selectivity_stats(out_cm[d], 0.1)
        proto = out_proto_num[d] / max(out_proto_den[d], 1e-8)
        if proto.max() > 1e-6:
            proto = proto / proto.max()
        _put_tile(row_cursor, 0, _render_overlay_tile(proto, proto, (71, 168, 255), heat_alpha=0.35))

        ex_ids = layer_example_indices["output"][d]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            _put_tile(row_cursor, s_idx + 1, _render_overlay_tile(all_imgs_01[img_id], None, (71, 168, 255)))
            ex_labels.append(int(all_labels[img_id]))

        top_in = _top_weighted_links(w_fc2[d], layer_idx=4, pos_k=5, neg_k=3)
        pos_fc = [f"FC1 #{lnk['idx']}" for lnk in top_in if lnk["w"] > 0][:3]
        neg_fc = [f"FC1 #{lnk['idx']}" for lnk in top_in if lnk["w"] < 0][:2]
        summary = (
            f"Final linear classifier for digit {d}. Sums weighted evidence from all 64 FC1 concepts "
            f"(most supported by {', '.join(pos_fc)}; inhibited by {', '.join(neg_fc)})."
        )

        output_entries.append({
            "idx": d,
            "sprite_row": row_cursor,
            "is_combination": True,
            "role_badge": "Digit classifier",
            "rf": "Full 28×28",
            "title": f"Class logit · Digit {d}",
            "summary": summary,
            "class_profile": profile,
            "preferred_digits": [d],
            "active_pct": 10.0,
            "dormant": False,
            "spatial_focus": {"cx": 0.5, "cy": 0.5, "spread": 0.25, "label": "full-digit"},
            "example_labels": ex_labels,
            "top_inputs": top_in,
            "top_outputs": [],
        })
        row_cursor += 1

    atlas = {
        "version": 1,
        "sprite_cols": 4,
        "sprite_rows": total_rows,
        "tile_size": 28,
        "fc2_weights": [[round(float(v), 4) for v in row] for row in w_fc2],
        "fc2_bias": [round(float(v), 4) for v in b_fc2],
        "layers": {
            "1": conv1_entries,
            "2": conv2_entries,
            "3": conv3_entries,
            "4": fc1_entries,
            "5": output_entries,
        },
    }

    json_output.parent.mkdir(parents=True, exist_ok=True)
    sprites_output.parent.mkdir(parents=True, exist_ok=True)
    json_output.write_text(json.dumps(atlas, separators=(",", ":")), encoding="utf-8")
    Image.fromarray(sprite_img, mode="RGB").save(sprites_output, format="PNG", optimize=True)

    print(
        f"Saved neuron atlas: {json_output} ({json_output.stat().st_size / 1024:.1f} KB) "
        f"& {sprites_output} ({sprites_output.stat().st_size / 1024:.1f} KB)"
    )
    return atlas


def main() -> None:
    parser = argparse.ArgumentParser(description="Build mechanistic neuron interpretability atlas for HardenedCNN")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HARDENED_CKPT)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_NEURON_JSON)
    parser.add_argument("--sprites-output", type=Path, default=DEFAULT_NEURON_SPRITES)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_neuron_atlas(
        hardened_ckpt=args.checkpoint,
        json_output=args.json_output,
        sprites_output=args.sprites_output,
        data_dir=args.data_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
