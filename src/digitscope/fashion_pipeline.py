"""End-to-end Fashion-MNIST GlassBox pipeline: calibration, OOD, UMAP, ONNX, and atlases.

Run:
    python -m digitscope.fashion_pipeline

Produces:
- artifacts/fashion_glassbox.pt          (full checkpoint with scalers, OOD, UMAP, top-8 indices)
- web/models/fashion_baseline.onnx       (BaseLineFashionCNN: input [B,1,28,28] -> logits [B,10])
- web/models/fashion_glassbox.onnx       (21-output cascade GlassBox ONNX graph)
- web/models/fashion_test_atlas.json     (10k UMAP coords, confusion matrices, mistakes, 30-item gallery)
- web/models/fashion_neuron_atlas.json   (490-neuron mechanistic interpretability metadata)
- web/models/fashion_neuron_sprites.png  (490 x 4 grid of 28x28 RGB prototype + top-3 tiles)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from digitscope.calibrate_and_umap import fit_parametric_umap
from digitscope.data import default_num_workers, set_seed
from digitscope.export_onnx import _run_torch_onnx_export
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
from digitscope.models import (
    MahalanobisOOD,
    ParametricUMAPHead,
    TemperatureScaler,
    compute_ece,
)
from digitscope.neuron_atlas import (
    FILTER_PALETTE,
    _pick_diverse_top_examples,
    _render_diverging_spatial_tile,
    _render_overlay_tile,
    _selectivity_stats,
    _top_weighted_links,
    _upsample_28,
    classify_conv1_kernel,
    describe_spatial_focus,
    fold_conv_bn,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LEARN_PYTORCH_FASHION_DATA = Path(
    r"c:\Users\bisle\OneDrive\Desktop\AI learning\LearnPyTorch\03\data"
)

DEFAULT_BASELINE_CKPT = REPO_ROOT / "artifacts" / "fashion_baseline.pth"
DEFAULT_CASCADE_CKPT = REPO_ROOT / "artifacts" / "fashion_weighted_cascade.pth"
DEFAULT_GLASSBOX_CKPT = REPO_ROOT / "artifacts" / "fashion_glassbox.pt"

DEFAULT_FASHION_BASELINE_ONNX = REPO_ROOT / "web" / "models" / "fashion_baseline.onnx"
DEFAULT_FASHION_GLASSBOX_ONNX = REPO_ROOT / "web" / "models" / "fashion_glassbox.onnx"
DEFAULT_FASHION_TEST_ATLAS = REPO_ROOT / "web" / "models" / "fashion_test_atlas.json"
DEFAULT_FASHION_NEURON_ATLAS = REPO_ROOT / "web" / "models" / "fashion_neuron_atlas.json"
DEFAULT_FASHION_NEURON_SPRITES = REPO_ROOT / "web" / "models" / "fashion_neuron_sprites.png"


def resolve_fashion_data_dir(data_dir: Path | None = None) -> Path:
    """Return existing FashionMNIST data root or fallback to ``REPO_ROOT / 'data'``."""
    if data_dir is not None:
        return data_dir
    if (LEARN_PYTORCH_FASHION_DATA / "FashionMNIST" / "raw").exists():
        return LEARN_PYTORCH_FASHION_DATA
    return REPO_ROOT / "data"


def get_fashion_loaders(
    data_dir: Path | None = None,
    *,
    batch_size: int = 256,
    seed: int = 42,
    num_workers: int | None = None,
) -> dict[str, DataLoader]:
    """Return raw ``[0, 1]`` FashionMNIST loaders with exact 55k/5k train/val split + 10k test."""
    root = resolve_fashion_data_dir(data_dir)
    workers = default_num_workers() if num_workers is None else num_workers
    tf = transforms.ToTensor()  # Raw [0.0, 1.0] ONLY — no mean/std normalization

    train_full = datasets.FashionMNIST(root=str(root), train=True, download=True, transform=tf)
    test_ds = datasets.FashionMNIST(root=str(root), train=False, download=True, transform=tf)

    train_sub, val_sub = random_split(
        train_full,
        [55_000, 5_000],
        generator=torch.Generator().manual_seed(seed),
    )

    pin = torch.cuda.is_available()
    return {
        "train": DataLoader(
            train_sub, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin
        ),
        "val": DataLoader(
            val_sub, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin
        ),
        "test": DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin
        ),
    }


def export_fashion_baseline_onnx(
    model: BaseLineFashionCNN,
    output_path: str | Path = DEFAULT_FASHION_BASELINE_ONNX,
    opset_version: int = 17,
) -> Path:
    """Export ``BaseLineFashionCNN`` to a single self-contained ONNX file."""
    model = model.to("cpu").eval()
    dummy_input = torch.rand(1, 1, 28, 28, dtype=torch.float32)
    return _run_torch_onnx_export(
        model,
        dummy_input,
        Path(output_path),
        opset_version=opset_version,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )


def export_fashion_glassbox_onnx(
    wrapper: FashionGlassBoxWrapper,
    output_path: str | Path = DEFAULT_FASHION_GLASSBOX_ONNX,
    opset_version: int = 17,
) -> Path:
    """Export 21-output ``FashionGlassBoxWrapper`` to a single self-contained ONNX file."""
    wrapper = wrapper.to("cpu").eval()
    dummy_input = torch.rand(1, 1, 28, 28, dtype=torch.float32)
    dynamic_axes = {"input": {0: "batch_size"}}
    for name in FASHION_GLASSBOX_OUTPUT_NAMES:
        dynamic_axes[name] = {0: "batch_size"}

    return _run_torch_onnx_export(
        wrapper,
        dummy_input,
        Path(output_path),
        opset_version=opset_version,
        input_names=["input"],
        output_names=FASHION_GLASSBOX_OUTPUT_NAMES,
        dynamic_axes=dynamic_axes,
    )


def _encode_png_b64(img_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_uint8, mode="L").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _select_capped_mistakes(
    mistakes: list[dict],
    *,
    cap: int = 250,
    min_per_pair: int = 3,
) -> list[dict]:
    """Keep top-``min_per_pair`` mistakes per non-zero confusion pair, then fill up to ``cap``."""
    sorted_all = sorted(mistakes, key=lambda m: m["conf"], reverse=True)
    if len(sorted_all) <= cap:
        return sorted_all

    pair_counts: dict[tuple[int, int], int] = {}
    selected: list[dict] = []
    selected_indices: set[int] = set()

    # Pass 1: guarantee at least min_per_pair highest-confidence items per confusion pair
    for m in sorted_all:
        pair = (int(m["true"]), int(m["pred"]))
        cnt = pair_counts.get(pair, 0)
        if cnt < min_per_pair:
            selected.append(m)
            selected_indices.add(int(m["index"]))
            pair_counts[pair] = cnt + 1

    # Pass 2: fill remaining budget up to cap with globally highest-confidence mistakes
    if len(selected) < cap:
        for m in sorted_all:
            if len(selected) >= cap:
                break
            idx = int(m["index"])
            if idx not in selected_indices:
                selected.append(m)
                selected_indices.add(idx)

    selected.sort(key=lambda m: m["conf"], reverse=True)
    return selected


@torch.no_grad()
def _collect_large_cnn(
    model: FashionMNISTLargeCNN,
    loader: DataLoader,
    device: torch.device,
    *,
    track_conv_energy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int], list[int]]:
    model.eval()
    logits_list, embs_list, labels_list = [], [], []
    c1_energy = torch.zeros(32, dtype=torch.float64)
    c2_energy = torch.zeros(64, dtype=torch.float64)
    c3_energy = torch.zeros(128, dtype=torch.float64)
    batches = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, emb, c1, c2, c3, _ = model.forward_all_layers(x)
        logits_list.append(logits.cpu())
        embs_list.append(emb.cpu())
        labels_list.append(y.cpu())
        if track_conv_energy:
            c1_energy += c1.detach().cpu().std(dim=(2, 3)).mean(dim=0).double()
            c2_energy += c2.detach().cpu().std(dim=(2, 3)).mean(dim=0).double()
            c3_energy += c3.detach().cpu().std(dim=(2, 3)).mean(dim=0).double()
            batches += 1

    c1_top8 = (
        torch.topk(c1_energy / max(1, batches), k=8).indices.tolist()
        if track_conv_energy
        else list(range(8))
    )
    c2_top8 = (
        torch.topk(c2_energy / max(1, batches), k=8).indices.tolist()
        if track_conv_energy
        else list(range(8))
    )
    c3_top8 = (
        torch.topk(c3_energy / max(1, batches), k=8).indices.tolist()
        if track_conv_energy
        else list(range(8))
    )
    return (
        torch.cat(logits_list),
        torch.cat(embs_list),
        torch.cat(labels_list),
        c1_top8,
        c2_top8,
        c3_top8,
    )


def _format_garment_list(class_ids: list[int], *, use_short: bool = False, limit: int = 3) -> str:
    names = FASHION_SHORT_NAMES if use_short else FASHION_CLASSES
    chosen = [names[i] for i in class_ids[:limit]]
    return ", ".join(chosen) if chosen else "mixed"


def _adapt_spatial_label(focus: dict) -> dict:
    out = dict(focus)
    if out.get("label") == "full-digit":
        out["label"] = "full-garment"
    return out


def _adapt_conv1_desc_for_fashion(title: str, geom_desc: str) -> tuple[str, str]:
    replacements = [
        ("stroke", "edge"),
        ("Stroke", "Edge"),
        ("ink", "fabric"),
        ("Ink", "Fabric"),
    ]
    t, d = title, geom_desc
    for old, new in replacements:
        t = t.replace(old, new)
        d = d.replace(old, new)
    return t, d


@torch.no_grad()
def build_fashion_neuron_atlas(
    *,
    base_model: FashionMNISTLargeCNN,
    test_loader: DataLoader,
    json_output: Path = DEFAULT_FASHION_NEURON_ATLAS,
    sprites_output: Path = DEFAULT_FASHION_NEURON_SPRITES,
    device: torch.device | None = None,
) -> dict:
    """Build 490-neuron mechanistic interpretability atlas + sprite sheet for FashionMNISTLargeCNN."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = base_model.to(device).eval()
    f = model.features

    # 1. Exact BN-folded weights & effective inter-layer signed coupling matrices
    w1a_eff, b1a_eff = fold_conv_bn(f[0], f[1])   # [32, 1, 3, 3]
    w1b_eff, _ = fold_conv_bn(f[3], f[4])         # [32, 32, 3, 3]
    w2a_eff, _ = fold_conv_bn(f[8], f[9])         # [64, 32, 3, 3]
    w2b_eff, _ = fold_conv_bn(f[11], f[12])       # [64, 64, 3, 3]
    w3a_eff, _ = fold_conv_bn(f[16], f[17])       # [128, 64, 3, 3]
    w3b_eff, _ = fold_conv_bn(f[19], f[20])       # [128, 128, 3, 3]

    w1_np = w1a_eff.cpu().numpy()                 # [32, 1, 3, 3]
    b1_np = b1a_eff.cpu().numpy()                 # [32]
    m1b = w1b_eff.cpu().numpy().sum(axis=(2, 3))  # [32, 32]
    m2a = w2a_eff.cpu().numpy().sum(axis=(2, 3))  # [64, 32]
    m2b = w2b_eff.cpu().numpy().sum(axis=(2, 3))  # [64, 64]
    m3a = w3a_eff.cpu().numpy().sum(axis=(2, 3))  # [128, 64]
    m3b = w3b_eff.cpu().numpy().sum(axis=(2, 3))  # [128, 128]

    # Composed linear DC coupling between tapped layers (scaled cleanly by sqrt fan-in)
    w12_net = (m2b @ m2a @ m1b) / math.sqrt(32.0 * 64.0)  # [64_out, 32_in]
    w23_net = (m3b @ m3a) / math.sqrt(128.0)              # [128_out, 64_in]

    w_fc1 = model.classifier[1].weight.detach().float().cpu().numpy()  # [256, 128*3*3]
    w_fc2 = model.classifier[4].weight.detach().float().cpu().numpy()  # [10, 256]
    b_fc2 = model.classifier[4].bias.detach().float().cpu().numpy()    # [10]

    w34_spatial = w_fc1.reshape(256, 128, 3, 3)
    w34_net = w34_spatial.sum(axis=(2, 3))  # [256_out, 128_in]

    # 2. Pass 1: Stream all 10,000 Fashion-MNIST test items
    n_test = len(test_loader.dataset)
    all_imgs_01 = np.zeros((n_test, 28, 28), dtype=np.float32)
    all_labels = np.zeros(n_test, dtype=np.int64)

    c1_scores = np.zeros((n_test, 32), dtype=np.float32)
    c2_scores = np.zeros((n_test, 64), dtype=np.float32)
    c3_scores = np.zeros((n_test, 128), dtype=np.float32)
    fc1_scores = np.zeros((n_test, 256), dtype=np.float32)
    out_scores = np.zeros((n_test, 10), dtype=np.float32)

    c1_spatial_sum = np.zeros((32, 28, 28), dtype=np.float64)
    c2_spatial_sum = np.zeros((64, 14, 14), dtype=np.float64)
    c3_spatial_sum = np.zeros((128, 7, 7), dtype=np.float64)

    c1_proto_num = np.zeros((32, 28, 28), dtype=np.float64)
    c1_proto_den = np.zeros(32, dtype=np.float64)
    c2_proto_num = np.zeros((64, 28, 28), dtype=np.float64)
    c2_proto_den = np.zeros(64, dtype=np.float64)
    c3_proto_num = np.zeros((128, 28, 28), dtype=np.float64)
    c3_proto_den = np.zeros(128, dtype=np.float64)
    fc1_proto_num = np.zeros((256, 28, 28), dtype=np.float64)
    fc1_proto_den = np.zeros(256, dtype=np.float64)
    out_proto_num = np.zeros((10, 28, 28), dtype=np.float64)
    out_proto_den = np.zeros(10, dtype=np.float64)

    offset = 0
    for x, y in test_loader:
        bsz = x.size(0)
        x_dev = x.to(device, non_blocking=True)
        logits, emb, c1, c2, c3, _ = model.forward_all_layers(x_dev)
        probs = F.softmax(logits, dim=1)

        imgs01 = np.clip(x.numpy()[:, 0], 0.0, 1.0)
        all_imgs_01[offset : offset + bsz] = imgs01
        all_labels[offset : offset + bsz] = y.numpy()

        c1_np = c1.cpu().numpy()
        c2_np = c2.cpu().numpy()
        c3_np = c3.cpu().numpy()
        emb_np = emb.cpu().numpy()
        probs_np = probs.cpu().numpy()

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

    # 3. Pick top-3 examples for every neuron (490 neurons) & collect unique image IDs for Pass 2
    layer_example_indices: dict[str, list[list[int]]] = {
        "conv1": [],
        "conv2": [],
        "conv3": [],
        "fc1": [],
        "output": [],
    }
    unique_img_ids: set[int] = set()

    for ch in range(32):
        ex = _pick_diverse_top_examples(c1_scores[:, ch], all_labels, k=3, prefer_diverse=True)
        layer_example_indices["conv1"].append(ex)
        unique_img_ids.update(ex)
    for ch in range(64):
        ex = _pick_diverse_top_examples(c2_scores[:, ch], all_labels, k=3, prefer_diverse=True)
        layer_example_indices["conv2"].append(ex)
        unique_img_ids.update(ex)
    for ch in range(128):
        _, _, ent_n, _ = _selectivity_stats(c3_cm[ch], float((c3_scores[:, ch] > 0.05).mean()))
        ex = _pick_diverse_top_examples(
            c3_scores[:, ch], all_labels, k=3, prefer_diverse=(ent_n > 0.45)
        )
        layer_example_indices["conv3"].append(ex)
        unique_img_ids.update(ex)
    for dim in range(256):
        _, _, ent_n, _ = _selectivity_stats(fc1_cm[dim], float((fc1_scores[:, dim] > 0.05).mean()))
        ex = _pick_diverse_top_examples(
            fc1_scores[:, dim], all_labels, k=3, prefer_diverse=(ent_n > 0.40)
        )
        layer_example_indices["fc1"].append(ex)
        unique_img_ids.update(ex)
    for d in range(10):
        d_scores = np.where(all_labels == d, out_scores[:, d], -1.0)
        ex = _pick_diverse_top_examples(d_scores, all_labels, k=3, prefer_diverse=False)
        layer_example_indices["output"].append(ex)
        unique_img_ids.update(ex)

    # 4. Pass 2: Extract exact spatial maps for only the unique top-example images
    sorted_unique = sorted(unique_img_ids)
    id_to_pos = {img_id: pos for pos, img_id in enumerate(sorted_unique)}
    ex_x = torch.from_numpy(all_imgs_01[sorted_unique][:, None, :, :]).to(device)

    ex_c1_list, ex_c2_list, ex_c3_list = [], [], []
    for start in range(0, len(sorted_unique), 128):
        _, _, c1_b, c2_b, c3_b, _ = model.forward_all_layers(ex_x[start : start + 128])
        ex_c1_list.append(c1_b.cpu().numpy())
        ex_c2_list.append(c2_b.cpu().numpy())
        ex_c3_list.append(c3_b.cpu().numpy())
    ex_c1 = np.concatenate(ex_c1_list, axis=0) if ex_c1_list else np.zeros((0, 32, 28, 28))
    ex_c2 = np.concatenate(ex_c2_list, axis=0) if ex_c2_list else np.zeros((0, 64, 14, 14))
    ex_c3 = np.concatenate(ex_c3_list, axis=0) if ex_c3_list else np.zeros((0, 128, 7, 7))

    # 5. Assemble sprite sheet (490 rows x 4 cols of 28x28 RGB tiles = 112 x 13720) + JSON metadata
    total_rows = 32 + 64 + 128 + 256 + 10
    sprite_img = np.full((total_rows * 28, 4 * 28, 3), (15, 15, 16), dtype=np.uint8)

    def _put_tile(row: int, col: int, tile_rgb: np.ndarray) -> None:
        sprite_img[row * 28 : (row + 1) * 28, col * 28 : (col + 1) * 28] = tile_rgb

    conv1_entries: list[dict] = []
    conv2_entries: list[dict] = []
    conv3_entries: list[dict] = []
    fc1_entries: list[dict] = []
    output_entries: list[dict] = []

    row_cursor = 0

    # --- Layer 1: Block1 Conv1a (32 primitive 3x3 filters) ---
    for ch in range(32):
        k3 = w1_np[ch, 0]
        raw_title, raw_geom_desc = classify_conv1_kernel(k3)
        title, geom_desc = _adapt_conv1_desc_for_fashion(raw_title, raw_geom_desc)
        active_frac = float((c1_scores[:, ch] > 0.05).mean())
        profile, pref, ent_n, dormant = _selectivity_stats(c1_cm[ch], active_frac)
        focus = _adapt_spatial_label(describe_spatial_focus(c1_spatial_mean[ch]))
        color = FILTER_PALETTE[ch % 8]

        proto = c1_proto_num[ch] / max(c1_proto_den[ch], 1e-8)
        if proto.max() > 1e-6:
            proto = proto / proto.max()
        _put_tile(row_cursor, 0, _render_overlay_tile(proto, c1_spatial_mean[ch], color, heat_alpha=0.68))

        ex_ids = layer_example_indices["conv1"][ch]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            pos = id_to_pos[img_id]
            _put_tile(
                row_cursor,
                s_idx + 1,
                _render_overlay_tile(all_imgs_01[img_id], ex_c1[pos, ch], color, heat_alpha=0.72),
            )
            ex_labels.append(int(all_labels[img_id]))

        if dormant:
            sel_txt = "Rarely activates across the 10k Fashion-MNIST test set."
        elif ent_n > 0.88:
            sel_txt = "Shared low-level texture/edge filter firing broadly across all 10 garment classes."
        else:
            g_str = _format_garment_list(pref, use_short=False, limit=3)
            sel_txt = f"Fires strongest on {g_str} (focused around {focus['label']})."

        conv1_entries.append({
            "idx": ch,
            "sprite_row": row_cursor,
            "is_combination": False,
            "role_badge": "Primitive filter",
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

    # --- Layer 2: Block2 Conv2b (64 mid-level garment texture/contour filters @ 14x14) ---
    for ch in range(64):
        active_frac = float((c2_scores[:, ch] > 0.05).mean())
        profile, pref, ent_n, dormant = _selectivity_stats(c2_cm[ch], active_frac)
        focus = _adapt_spatial_label(describe_spatial_focus(c2_spatial_mean[ch]))
        color = FILTER_PALETTE[(ch + 2) % 8]

        proto = c2_proto_num[ch] / max(c2_proto_den[ch], 1e-8)
        if proto.max() > 1e-6:
            proto = proto / proto.max()
        _put_tile(
            row_cursor,
            0,
            _render_overlay_tile(proto, _upsample_28(c2_spatial_mean[ch]), color, heat_alpha=0.68),
        )

        ex_ids = layer_example_indices["conv2"][ch]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            pos = id_to_pos[img_id]
            _put_tile(
                row_cursor,
                s_idx + 1,
                _render_overlay_tile(all_imgs_01[img_id], _upsample_28(ex_c2[pos, ch]), color, heat_alpha=0.74),
            )
            ex_labels.append(int(all_labels[img_id]))

        top_in = _top_weighted_links(w12_net[ch], layer_idx=1, pos_k=4, neg_k=2)
        pos_in = [lnk for lnk in top_in if lnk["w"] > 0]
        neg_in = [lnk for lnk in top_in if lnk["w"] < 0]

        if dormant:
            title = "Sparse / quiet Block2 feature"
            summary = "Combines Block1 edges into a rarely active Fashion-MNIST channel."
        else:
            lead_parts = [
                f"Block1 #{lnk['idx']} ({conv1_entries[lnk['idx']]['title'].lower()})"
                for lnk in pos_in[:2]
            ]
            lead_txt = " + ".join(lead_parts) if lead_parts else "multiple Block1 filters"
            if neg_in:
                lead_txt += f", inhibited by Block1 #{neg_in[0]['idx']}"
            region_prefix = "" if focus["label"] == "full-garment" else f"{focus['label'].capitalize()} "
            if ent_n > 0.86:
                title = f"{region_prefix}fabric contour & seam feature".strip().capitalize()
                summary = f"Combines 32 Block1 filters (led by {lead_txt}) into a mid-level seam/contour detector shared across garments."
            else:
                g_short = _format_garment_list(pref, use_short=True, limit=3)
                g_full = _format_garment_list(pref, use_short=False, limit=3)
                title = f"{region_prefix}garment contour ({g_short})".strip().capitalize()
                summary = f"Combines 32 Block1 filters (led by {lead_txt}), firing strongest in the {focus['label']} zone on {g_full}."

        conv2_entries.append({
            "idx": ch,
            "sprite_row": row_cursor,
            "is_combination": True,
            "role_badge": "Mid-level texture (Block 2)",
            "rf": "14×14 px",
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

    # --- Layer 3: Block3 Conv3b (128 high-level garment part detectors @ 7x7) ---
    for ch in range(128):
        active_frac = float((c3_scores[:, ch] > 0.05).mean())
        profile, pref, ent_n, dormant = _selectivity_stats(c3_cm[ch], active_frac)
        focus = _adapt_spatial_label(describe_spatial_focus(c3_spatial_mean[ch]))
        color = FILTER_PALETTE[ch % 8]

        proto = c3_proto_num[ch] / max(c3_proto_den[ch], 1e-8)
        if proto.max() > 1e-6:
            proto = proto / proto.max()
        _put_tile(
            row_cursor,
            0,
            _render_overlay_tile(proto, _upsample_28(c3_spatial_mean[ch]), color, heat_alpha=0.70),
        )

        ex_ids = layer_example_indices["conv3"][ch]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            pos = id_to_pos[img_id]
            _put_tile(
                row_cursor,
                s_idx + 1,
                _render_overlay_tile(all_imgs_01[img_id], _upsample_28(ex_c3[pos, ch]), color, heat_alpha=0.76),
            )
            ex_labels.append(int(all_labels[img_id]))

        top_in = _top_weighted_links(w23_net[ch], layer_idx=2, pos_k=4, neg_k=2)
        pos_ids = [f"Block2 #{lnk['idx']}" for lnk in top_in if lnk["w"] > 0][:2]
        neg_ids = [f"Block2 #{lnk['idx']}" for lnk in top_in if lnk["w"] < 0][:1]
        in_clause = ", ".join(pos_ids) if pos_ids else "Block2 filters"
        if neg_ids:
            in_clause += f" (inhibited by {neg_ids[0]})"

        if dormant:
            title = "Sparse / quiet Block3 part"
            summary = f"Combines {in_clause}, staying nearly silent on standard Fashion-MNIST items."
        else:
            region_prefix = "" if focus["label"] == "full-garment" else f"{focus['label'].capitalize()} "
            if ent_n > 0.84:
                title = f"{region_prefix}shared silhouette part".strip().capitalize()
                summary = f"Combines {in_clause} into a structural garment silhouette part shared across most apparel classes."
            else:
                g_short = _format_garment_list(pref, use_short=True, limit=3)
                g_full = _format_garment_list(pref, use_short=False, limit=3)
                title = f"{region_prefix}apparel part ({g_short})".strip().capitalize()
                summary = f"Combines {in_clause} into a garment part detector (collar/sleeve/sole/strap) focused on the {focus['label']} zone ({g_full})."

        conv3_entries.append({
            "idx": ch,
            "sprite_row": row_cursor,
            "is_combination": True,
            "role_badge": "Garment part (Block 3)",
            "rf": "24×24 px",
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

    # --- Layer 4: FC1 emb (256 global combinations of spatially anchored 3x3 Block3 parts) ---
    for dim in range(256):
        active_frac = float((fc1_scores[:, dim] > 0.05).mean())
        profile, pref, ent_n, dormant = _selectivity_stats(fc1_cm[dim], active_frac)

        w_dim_spatial = w34_spatial[dim]  # [128, 3, 3]
        pos_spatial_3x3 = np.maximum(w_dim_spatial, 0.0).sum(axis=0)
        net_spatial_3x3 = w_dim_spatial.sum(axis=0)
        focus = _adapt_spatial_label(describe_spatial_focus(pos_spatial_3x3))

        c3_regions = [
            _adapt_spatial_label(describe_spatial_focus(np.abs(w_dim_spatial[c])))["label"]
            for c in range(128)
        ]
        top_in = _top_weighted_links(w34_net[dim], layer_idx=3, pos_k=4, neg_k=2, regions=c3_regions)
        top_out = _top_weighted_links(w_fc2[:, dim], layer_idx=5, pos_k=4, neg_k=3)

        proto = fc1_proto_num[dim] / max(fc1_proto_den[dim], 1e-8)
        if not dormant and proto.max() > 1e-6:
            proto = proto / proto.max()
            _put_tile(
                row_cursor,
                0,
                _render_overlay_tile(proto, _upsample_28(pos_spatial_3x3), (71, 168, 255), heat_alpha=0.52),
            )
        else:
            _put_tile(row_cursor, 0, _render_diverging_spatial_tile(net_spatial_3x3))

        ex_ids = layer_example_indices["fc1"][dim]
        ex_labels = []
        for s_idx, img_id in enumerate(ex_ids[:3]):
            _put_tile(
                row_cursor,
                s_idx + 1,
                _render_overlay_tile(all_imgs_01[img_id], _upsample_28(pos_spatial_3x3), (71, 168, 255), heat_alpha=0.35),
            )
            ex_labels.append(int(all_labels[img_id]))

        pos_ids = [int(lnk["idx"]) for lnk in top_out if lnk["w"] > 0][:3]
        neg_ids = [int(lnk["idx"]) for lnk in top_out if lnk["w"] < 0][:2]
        vote_for = _format_garment_list(pos_ids, use_short=False, limit=3) if pos_ids else "none"
        vote_against = _format_garment_list(neg_ids, use_short=False, limit=2) if neg_ids else "none"

        if dormant:
            title = "Dormant / sparse FC1 unit"
            summary = (
                f"Fires on <1% of Fashion-MNIST items (ReLU sparse unit). "
                f"Learned weights point toward {vote_for} and away from {vote_against}."
            )
        else:
            label_ids = pref[:3] if pref else pos_ids[:3]
            g_short = _format_garment_list(label_ids, use_short=True, limit=3)
            title = (
                f"Shared apparel concept ({g_short})"
                if ent_n > 0.72
                else f"{g_short} composite concept"
            )
            summary = (
                f"Combines all 128 Block3 part maps across the 3×3 pooled grid "
                f"(active on {active_frac * 100:.0f}% of garments). "
                f"Votes FOR {vote_for} and AGAINST {vote_against}."
            )

        fc1_entries.append({
            "idx": dim,
            "sprite_row": row_cursor,
            "is_combination": True,
            "role_badge": "Global concept (FC1)",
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

    # --- Layer 5: Output (10 garment classifiers) ---
    for d in range(10):
        profile, _, _, _ = _selectivity_stats(out_cm[d], 0.1)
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
        cascade_note = (
            " Routed through the Weighted Specialist cascade when predicted."
            if d in FOCUS_CLASS_IDS
            else ""
        )
        summary = (
            f"Final linear classifier for {FASHION_CLASSES[d]}. Sums weighted evidence from all 256 FC1 concepts "
            f"(most supported by {', '.join(pos_fc)}; inhibited by {', '.join(neg_fc)}).{cascade_note}"
        )

        output_entries.append({
            "idx": d,
            "sprite_row": row_cursor,
            "is_combination": True,
            "role_badge": "Focus-class classifier" if d in FOCUS_CLASS_IDS else "Garment classifier",
            "rf": "Full 28×28",
            "title": f"Class logit · {FASHION_CLASSES[d]}",
            "summary": summary,
            "class_profile": profile,
            "preferred_digits": [d],
            "active_pct": 10.0,
            "dormant": False,
            "spatial_focus": {"cx": 0.5, "cy": 0.5, "spread": 0.25, "label": "full-garment"},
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
        "class_names": FASHION_CLASSES,
        "short_names": FASHION_SHORT_NAMES,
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
        f"Saved Fashion neuron atlas -> {json_output} ({json_output.stat().st_size / 1024:.1f} KB) "
        f"& {sprites_output} ({sprites_output.stat().st_size / 1024:.1f} KB)"
    )
    return atlas


def run_fashion_pipeline(
    *,
    baseline_ckpt: Path = DEFAULT_BASELINE_CKPT,
    cascade_ckpt: Path = DEFAULT_CASCADE_CKPT,
    glassbox_ckpt: Path = DEFAULT_GLASSBOX_CKPT,
    baseline_onnx: Path = DEFAULT_FASHION_BASELINE_ONNX,
    glassbox_onnx: Path = DEFAULT_FASHION_GLASSBOX_ONNX,
    test_atlas_output: Path = DEFAULT_FASHION_TEST_ATLAS,
    neuron_atlas_output: Path = DEFAULT_FASHION_NEURON_ATLAS,
    neuron_sprites_output: Path = DEFAULT_FASHION_NEURON_SPRITES,
    data_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """Run the full Fashion-MNIST calibration, OOD, UMAP, ONNX export, and atlas pipeline."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load pre-trained checkpoints (strict=True)
    baseline_model = load_fashion_baseline(baseline_ckpt, device=device)
    base_model, specialist_model, _ = load_fashion_cascade(cascade_ckpt, device=device)

    loaders = get_fashion_loaders(data_dir=data_dir, batch_size=256, seed=seed)

    # 2. Validation pass on base_model -> base_scaler + top-8 conv channel selection + Parametric UMAP
    val_logits, val_embs, val_labels, c1_top8, c2_top8, c3_top8 = _collect_large_cnn(
        base_model, loaders["val"], device, track_conv_energy=True
    )
    base_scaler = TemperatureScaler()
    base_temp = base_scaler.fit(val_logits, val_labels)
    base_scaler.eval()

    # 3. Validation pass on specialist_model (focus classes {0, 4, 6} -> {0, 1, 2}) -> spec_scaler
    spec_val_logits_list, spec_val_labels_list = [], []
    focus_map = {class_id: slot for slot, class_id in enumerate(FOCUS_CLASS_IDS)}
    with torch.no_grad():
        for x, y in loaders["val"]:
            mask = (y == 0) | (y == 4) | (y == 6)
            if mask.any():
                x_f = x[mask].to(device, non_blocking=True)
                y_f = torch.tensor([focus_map[int(v)] for v in y[mask].tolist()], dtype=torch.long)
                spec_val_logits_list.append(specialist_model(x_f).cpu())
                spec_val_labels_list.append(y_f)
    spec_val_logits = torch.cat(spec_val_logits_list)
    spec_val_labels = torch.cat(spec_val_labels_list)

    spec_scaler = TemperatureScaler()
    spec_temp = spec_scaler.fit(spec_val_logits, spec_val_labels)
    spec_scaler.eval()

    # 4. Fit MahalanobisOOD(10, 256) on 55k train embeddings
    _, tr_embs, tr_labels, _, _, _ = _collect_large_cnn(base_model, loaders["train"], device)
    ood_head = MahalanobisOOD(num_classes=10, embedding_dim=FashionMNISTLargeCNN.EMBEDDING_DIM)
    ood_head.fit(tr_embs, tr_labels)
    ood_head.eval()

    # 5. Fit ParametricUMAPHead(256) on 5k val embeddings
    umap_head, umap_r2 = fit_parametric_umap(val_embs, seed=seed)
    print(
        f"Fitted Fashion heads | base T={base_temp:.3f} | spec T={spec_temp:.3f} | "
        f"UMAP R^2={umap_r2:.4f}"
    )

    # 6. Assemble FashionGlassBoxWrapper on CPU, save checkpoint, export both ONNX models
    wrapper = FashionGlassBoxWrapper(
        base_model=base_model.cpu(),
        specialist_model=specialist_model.cpu(),
        base_scaler=base_scaler.cpu(),
        spec_scaler=spec_scaler.cpu(),
        ood_head=ood_head.cpu(),
        umap_head=umap_head.cpu(),
        conv1_indices=c1_top8,
        conv2_indices=c2_top8,
        conv3_indices=c3_top8,
    ).eval()

    glassbox_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": wrapper.state_dict(),
            "base_temperature": base_temp,
            "spec_temperature": spec_temp,
            "conv1_indices": c1_top8,
            "conv2_indices": c2_top8,
            "conv3_indices": c3_top8,
            "umap_r2": umap_r2,
            "class_names": FASHION_CLASSES,
            "short_names": FASHION_SHORT_NAMES,
            "focus_class_ids": list(FOCUS_CLASS_IDS),
        },
        glassbox_ckpt,
    )

    export_fashion_baseline_onnx(baseline_model.cpu(), output_path=baseline_onnx)
    export_fashion_glassbox_onnx(wrapper, output_path=glassbox_onnx)
    print(
        f"Exported ONNX -> {baseline_onnx.name} ({baseline_onnx.stat().st_size / 1024:.1f} KB) | "
        f"{glassbox_onnx.name} ({glassbox_onnx.stat().st_size / (1024 * 1024):.2f} MB)"
    )

    # 7-8. Compute OOD threshold, evaluate all 10k test items, and export full error atlas
    test_atlas_payload = _export_fashion_test_atlas(
        wrapper=wrapper,
        baseline_model=baseline_model,
        loaders=loaders,
        base_temp=base_temp,
        spec_temp=spec_temp,
        umap_r2=umap_r2,
        test_atlas_output=test_atlas_output,
        device=device,
    )

    # 9. Build 490-neuron mechanistic atlas & sprite sheet
    neuron_atlas = build_fashion_neuron_atlas(
        base_model=base_model,
        test_loader=loaders["test"],
        json_output=neuron_atlas_output,
        sprites_output=neuron_sprites_output,
        device=device,
    )

    return {
        "test_atlas": test_atlas_payload,
        "neuron_atlas": neuron_atlas,
    }


def _export_fashion_test_atlas(
    *,
    wrapper: FashionGlassBoxWrapper,
    baseline_model: BaseLineFashionCNN,
    loaders: dict[str, DataLoader],
    base_temp: float,
    spec_temp: float,
    umap_r2: float,
    test_atlas_output: Path,
    device: torch.device,
) -> dict:
    """Evaluate baseline + cascade wrapper on all 10k test items and export uncapped error atlas."""
    wrapper_dev = wrapper.to(device).eval()
    val_ood_list = []
    with torch.no_grad():
        for x, _ in loaders["val"]:
            out = wrapper_dev(x.to(device, non_blocking=True))
            val_ood_list.append(out[1].squeeze(1).cpu())
    val_ood_scores = torch.cat(val_ood_list).numpy()
    ood_threshold = round(float(np.clip(np.percentile(val_ood_scores, 96.5), 0.28, 0.55)), 3)

    baseline_dev = baseline_model.to(device).eval()
    cal_probs_list, base_large_probs_list, ood_list, xy_list, routed_list = [], [], [], [], []
    tiny_logits_list, test_labels_list = [], []

    with torch.no_grad():
        for x, y in loaders["test"]:
            x_dev = x.to(device, non_blocking=True)
            out = wrapper_dev(x_dev)
            cal_probs_list.append(out[0].cpu())
            ood_list.append(out[1].squeeze(1).cpu())
            xy_list.append(out[2].cpu())
            base_large_probs_list.append(out[14].cpu())
            routed_list.append(out[16].squeeze(1).cpu())

            tiny_logits_list.append(baseline_dev(x_dev).cpu())
            test_labels_list.append(y.cpu())

    test_probs = torch.cat(cal_probs_list)
    test_base_large_probs = torch.cat(base_large_probs_list)
    test_ood = torch.cat(ood_list).numpy()
    test_xy = torch.cat(xy_list).numpy()
    test_routed = torch.cat(routed_list)
    test_labels = torch.cat(test_labels_list)

    tiny_probs = F.softmax(torch.cat(tiny_logits_list), dim=1)
    tiny_conf, tiny_preds = tiny_probs.max(dim=1)
    tiny_acc = 100.0 * (tiny_preds == test_labels).float().mean().item()
    tiny_ece = compute_ece(tiny_probs, test_labels)

    test_conf, test_preds = test_probs.max(dim=1)
    test_acc = 100.0 * (test_preds == test_labels).float().mean().item()
    test_ece = compute_ece(test_probs, test_labels)

    base_large_preds = test_base_large_probs.argmax(dim=1)
    base_large_acc = 100.0 * (base_large_preds == test_labels).float().mean().item()
    cascade_routed_count = int((test_routed > 0.5).sum().item())

    conf_matrix = np.zeros((10, 10), dtype=int)
    base_cm = np.zeros((10, 10), dtype=int)
    raw_test_imgs = loaders["test"].dataset.data.numpy()  # (10000, 28, 28) uint8

    all_hard_mistakes: list[dict] = []
    all_base_mistakes: list[dict] = []
    both_wrong = 0
    only_base_wrong = 0
    only_hard_wrong = 0

    for idx in range(len(test_labels)):
        t = int(test_labels[idx].item())
        hp = int(test_preds[idx].item())
        hc = float(test_conf[idx].item())
        bp = int(tiny_preds[idx].item())
        bc = float(tiny_conf[idx].item())

        conf_matrix[t, hp] += 1
        base_cm[t, bp] += 1

        h_wrong = t != hp
        b_wrong = t != bp
        if h_wrong and b_wrong:
            both_wrong += 1
        elif b_wrong:
            only_base_wrong += 1
        elif h_wrong:
            only_hard_wrong += 1

        if h_wrong:
            all_hard_mistakes.append({
                "index": idx,
                "true": t,
                "pred": hp,
                "conf": round(hc, 4),
                "x": round(float(test_xy[idx, 0]), 3),
                "y": round(float(test_xy[idx, 1]), 3),
                "other_pred": bp,
                "other_conf": round(bc, 4),
                "both_wrong": b_wrong,
            })

        if b_wrong:
            all_base_mistakes.append({
                "index": idx,
                "true": t,
                "pred": bp,
                "conf": round(bc, 4),
                "other_pred": hp,
                "other_conf": round(hc, 4),
                "both_wrong": h_wrong,
            })

    sorted_hard = sorted(all_hard_mistakes, key=lambda m: m["conf"], reverse=True)
    sorted_base = sorted(all_base_mistakes, key=lambda m: m["conf"], reverse=True)

    # Encode each unique misclassified test image once in a deduplicated lookup table
    png_cache: dict[int, str] = {}

    def _get_png(img_idx: int) -> str:
        if img_idx not in png_cache:
            png_cache[img_idx] = _encode_png_b64(raw_test_imgs[img_idx])
        return png_cache[img_idx]

    mistake_pngs: dict[str, str] = {}
    for m in sorted_hard:
        mistake_pngs[str(m["index"])] = _get_png(m["index"])
    for m in sorted_base:
        mistake_pngs[str(m["index"])] = _get_png(m["index"])

    # Build 30-item sample_gallery (3 clean, high-confidence correctly classified items per class 0..9)
    sample_gallery: list[dict] = []
    for cls_id in range(10):
        correct_mask = (test_labels == cls_id) & (test_preds == cls_id)
        correct_indices = correct_mask.nonzero(as_tuple=True)[0]
        confs = test_conf[correct_indices]
        ranked = correct_indices[torch.argsort(confs, descending=True)].tolist()
        pick_offsets = [0, min(8, len(ranked) - 1), min(20, len(ranked) - 1)]
        picked: list[int] = []
        for off in pick_offsets:
            cand = int(ranked[off])
            if cand not in picked:
                picked.append(cand)
        for cand in ranked:
            if len(picked) >= 3:
                break
            if int(cand) not in picked:
                picked.append(int(cand))
        for img_idx in picked[:3]:
            sample_gallery.append({
                "label": cls_id,
                "name": FASHION_CLASSES[cls_id],
                "index": img_idx,
                "png": _get_png(img_idx),
            })

    xs = [round(float(v), 3) for v in test_xy[:, 0]]
    ys = [round(float(v), 3) for v in test_xy[:, 1]]
    bounds = {
        "xmin": round(float(np.percentile(test_xy[:, 0], 0.5)), 3),
        "xmax": round(float(np.percentile(test_xy[:, 0], 99.5)), 3),
        "ymin": round(float(np.percentile(test_xy[:, 1], 0.5)), 3),
        "ymax": round(float(np.percentile(test_xy[:, 1], 99.5)), 3),
    }

    test_atlas_payload = {
        "version": 3,
        "count": len(test_labels),
        "test_acc": round(test_acc, 2),
        "test_ece": round(test_ece, 4),
        "base_large_test_acc": round(base_large_acc, 2),
        "cascade_routed_count": cascade_routed_count,
        "temperature": round(base_temp, 4),
        "spec_temperature": round(spec_temp, 4),
        "ood_threshold": ood_threshold,
        "umap_r2": round(umap_r2, 4),
        "class_names": FASHION_CLASSES,
        "short_names": FASHION_SHORT_NAMES,
        "focus_class_ids": list(FOCUS_CLASS_IDS),
        "bounds": bounds,
        "confusion_matrix": conf_matrix.tolist(),
        "x": xs,
        "y": ys,
        "true": test_labels.tolist(),
        "pred": test_preds.tolist(),
        "conf": [round(float(v), 3) for v in test_conf.tolist()],
        "ood": [round(float(v), 3) for v in test_ood.tolist()],
        "mistake_pngs": mistake_pngs,
        "mistakes": sorted_hard,
        "baseline": {
            "test_acc": round(tiny_acc, 2),
            "test_ece": round(tiny_ece, 4),
            "confusion_matrix": base_cm.tolist(),
            "mistakes": sorted_base,
            "diff_summary": {
                "both_wrong": both_wrong,
                "only_baseline_wrong": only_base_wrong,
                "only_hardened_wrong": only_hard_wrong,
            },
        },
        "sample_gallery": sample_gallery,
    }

    test_atlas_output.parent.mkdir(parents=True, exist_ok=True)
    test_atlas_output.write_text(
        json.dumps(test_atlas_payload, separators=(",", ":")), encoding="utf-8"
    )
    print(
        f"Saved Fashion test atlas -> {test_atlas_output} ({test_atlas_output.stat().st_size / 1024:.1f} KB) | "
        f"cascade_errors={len(sorted_hard)} | baseline_errors={len(sorted_base)} | "
        f"unique_pngs={len(mistake_pngs)} | cascade_acc={test_acc:.2f}% | "
        f"baseline_acc={tiny_acc:.2f}% | routed={cascade_routed_count}/10000"
    )
    return test_atlas_payload


def rebuild_fashion_test_atlas(
    *,
    baseline_ckpt: Path = DEFAULT_BASELINE_CKPT,
    glassbox_ckpt: Path = DEFAULT_GLASSBOX_CKPT,
    test_atlas_output: Path = DEFAULT_FASHION_TEST_ATLAS,
    data_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """Fast path to regenerate fashion_test_atlas.json from existing checkpoints without retraining UMAP/sprites."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    baseline_model = load_fashion_baseline(baseline_ckpt, device=device)
    ckpt = torch.load(glassbox_ckpt, map_location="cpu", weights_only=False)
    wrapper = FashionGlassBoxWrapper(
        base_model=FashionMNISTLargeCNN(num_classes=10),
        specialist_model=FashionMNISTLargeCNN(num_classes=len(FOCUS_CLASS_IDS)),
        base_scaler=TemperatureScaler(float(ckpt["base_temperature"])),
        spec_scaler=TemperatureScaler(float(ckpt["spec_temperature"])),
        ood_head=MahalanobisOOD(num_classes=10, embedding_dim=FashionMNISTLargeCNN.EMBEDDING_DIM),
        umap_head=ParametricUMAPHead(embedding_dim=FashionMNISTLargeCNN.EMBEDDING_DIM),
        conv1_indices=ckpt["conv1_indices"],
        conv2_indices=ckpt["conv2_indices"],
        conv3_indices=ckpt["conv3_indices"],
    )
    wrapper.load_state_dict(ckpt["state_dict"], strict=True)
    wrapper.eval()

    loaders = get_fashion_loaders(data_dir=data_dir, batch_size=256, seed=seed)
    return _export_fashion_test_atlas(
        wrapper=wrapper,
        baseline_model=baseline_model,
        loaders=loaders,
        base_temp=float(ckpt["base_temperature"]),
        spec_temp=float(ckpt["spec_temperature"]),
        umap_r2=float(ckpt["umap_r2"]),
        test_atlas_output=test_atlas_output,
        device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Fashion-MNIST GlassBox ONNX exports, 10k test atlas, and 490-neuron atlas."
    )
    parser.add_argument("--baseline-ckpt", type=Path, default=DEFAULT_BASELINE_CKPT)
    parser.add_argument("--cascade-ckpt", type=Path, default=DEFAULT_CASCADE_CKPT)
    parser.add_argument("--glassbox-ckpt", type=Path, default=DEFAULT_GLASSBOX_CKPT)
    parser.add_argument("--baseline-onnx", type=Path, default=DEFAULT_FASHION_BASELINE_ONNX)
    parser.add_argument("--glassbox-onnx", type=Path, default=DEFAULT_FASHION_GLASSBOX_ONNX)
    parser.add_argument("--test-atlas-output", type=Path, default=DEFAULT_FASHION_TEST_ATLAS)
    parser.add_argument("--neuron-atlas-output", type=Path, default=DEFAULT_FASHION_NEURON_ATLAS)
    parser.add_argument("--neuron-sprites-output", type=Path, default=DEFAULT_FASHION_NEURON_SPRITES)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--atlas-only",
        action="store_true",
        help="Rebuild only web/models/fashion_test_atlas.json from saved fashion_baseline.pth and fashion_glassbox.pt.",
    )
    args = parser.parse_args()

    if args.atlas_only:
        rebuild_fashion_test_atlas(
            baseline_ckpt=args.baseline_ckpt,
            glassbox_ckpt=args.glassbox_ckpt,
            test_atlas_output=args.test_atlas_output,
            data_dir=args.data_dir,
            seed=args.seed,
        )
        return

    run_fashion_pipeline(
        baseline_ckpt=args.baseline_ckpt,
        cascade_ckpt=args.cascade_ckpt,
        glassbox_ckpt=args.glassbox_ckpt,
        baseline_onnx=args.baseline_onnx,
        glassbox_onnx=args.glassbox_onnx,
        test_atlas_output=args.test_atlas_output,
        neuron_atlas_output=args.neuron_atlas_output,
        neuron_sprites_output=args.neuron_sprites_output,
        data_dir=args.data_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
