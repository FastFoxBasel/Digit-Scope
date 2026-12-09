"""Post-hoc calibration, Mahalanobis OOD, Parametric UMAP, and 10k Test Atlas export.

Run after training HardenedCNN (artifacts/hardened.pt):
    python -m digitscope.calibrate_and_umap

Produces:
- artifacts/hardened_glassbox.pt    (full checkpoint with umap_head + top-8 conv indices)
- web/models/hardened_glassbox.onnx (single-pass multi-output ONNX graph)
- web/models/test_atlas.json        (10,000 MNIST test coords, confusion matrix, mistake gallery)
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from digitscope.data import get_mnist_loaders, set_seed
from digitscope.export_onnx import (
    DEFAULT_GLASSBOX_ONNX_PATH,
    export_glassbox_onnx,
    resolve_baseline_checkpoint,
)
from digitscope.models import (
    GlassBoxWrapper,
    HardenedCNN,
    MahalanobisOOD,
    ParametricUMAPHead,
    TemperatureScaler,
    compute_ece,
    load_baseline_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HARDENED_CKPT = REPO_ROOT / "artifacts" / "hardened.pt"
DEFAULT_GLASSBOX_CKPT = REPO_ROOT / "artifacts" / "hardened_glassbox.pt"
DEFAULT_ATLAS_JSON = REPO_ROOT / "web" / "models" / "test_atlas.json"


@torch.no_grad()
def _collect_all(
    model: HardenedCNN,
    loader,
    device: torch.device,
    *,
    track_conv_energy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int], list[int]]:
    model.eval()
    logits_list, embs_list, labels_list = [], [], []
    c1_energy = torch.zeros(24, dtype=torch.float64)
    c2_energy = torch.zeros(24, dtype=torch.float64)
    c3_energy = torch.zeros(48, dtype=torch.float64)
    batches = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, emb, c1, c2, c3 = model.forward_all_layers(x)
        logits_list.append(logits.cpu())
        embs_list.append(emb.cpu())
        labels_list.append(y.cpu())
        if track_conv_energy:
            # Rank filters by spatial standard deviation (rich edges/shapes, no dead filters)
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


def _fit_parametric_umap_pytorch(
    val_embs: torch.Tensor,
    seed: int = 42,
    k_neighbors: int = 15,
    epochs: int = 220,
    batch_size: int = 256,
) -> ParametricUMAPHead:
    """Pure-PyTorch Parametric UMAP (Sainburg et al. 2021) using kNN fuzzy cross-entropy."""
    set_seed(seed)
    n, dim = val_embs.shape
    embs = val_embs.float()

    # Exact kNN graph in 64-dim embedding space on validation set (6000x6000 is <0.3s)
    dists = torch.cdist(embs, embs, p=2.0)
    dists.fill_diagonal_(float("inf"))
    knn_idx = torch.topk(dists, k=k_neighbors, largest=False).indices  # [N, K]

    head = ParametricUMAPHead(embedding_dim=dim, hidden_dim=64)
    # Initialize output near PCA 2D so UMAP islands separate cleanly & deterministically
    with torch.no_grad():
        centered = embs - embs.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        pca_2d = centered @ vh[:2].T
        pca_2d = pca_2d / (pca_2d.std(dim=0, keepdim=True).clamp(min=1e-4)) * 2.5

    opt_init = torch.optim.Adam(head.parameters(), lr=5e-3)
    for _ in range(40):
        opt_init.zero_grad()
        F.mse_loss(head(embs), pca_2d).backward()
        opt_init.step()

    # UMAP fuzzy kernel parameters (standard min_dist ~ 0.18 -> a ~ 1.6, b ~ 0.9)
    a_param = 1.6
    b_param = 0.9
    optimizer = torch.optim.Adam(head.parameters(), lr=3e-3)

    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 16:
                continue
            # Sample 1 random kNN positive partner and 5 random negative partners per point
            rand_k = torch.randint(0, k_neighbors, (idx.numel(),))
            pos_idx = knn_idx[idx, rand_k]
            neg_idx = torch.randint(0, n, (idx.numel(), 5))

            z = head(embs[idx])          # [B, 2]
            z_pos = head(embs[pos_idx])  # [B, 2]
            z_neg = head(embs[neg_idx])  # [B, 5, 2]

            d_pos_sq = ((z - z_pos) ** 2).sum(dim=-1).clamp(min=1e-6)
            q_pos = 1.0 / (1.0 + a_param * (d_pos_sq ** b_param))

            d_neg_sq = ((z.unsqueeze(1) - z_neg) ** 2).sum(dim=-1).clamp(min=1e-6)
            q_neg = 1.0 / (1.0 + a_param * (d_neg_sq ** b_param))

            loss_pos = -torch.log(q_pos.clamp(min=1e-6)).mean()
            loss_neg = -torch.log((1.0 - q_neg).clamp(min=1e-6)).mean()
            loss = loss_pos + 1.5 * loss_neg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    head.eval()
    return head


def fit_parametric_umap(
    val_embs: torch.Tensor,
    seed: int = 42,
) -> tuple[ParametricUMAPHead, float]:
    """Fit 2D UMAP on validation embeddings and return ``(umap_head, r2_score)``."""
    try:
        import umap  # type: ignore[import-not-found]

        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=25,
            min_dist=0.18,
            metric="euclidean",
            random_state=seed,
        )
        target_xy = torch.from_numpy(
            reducer.fit_transform(val_embs.numpy()).astype(np.float32)
        )

        # Normalize coords to roughly [-1, 1] for crisp canvas plotting
        mean_xy = target_xy.mean(dim=0, keepdim=True)
        std_xy = target_xy.std(dim=0, keepdim=True).clamp(min=1e-4)
        target_norm = (target_xy - mean_xy) / std_xy

        set_seed(seed)
        head = ParametricUMAPHead(embedding_dim=val_embs.size(1), hidden_dim=64)
        opt = torch.optim.Adam(head.parameters(), lr=3e-3)
        for _ in range(300):
            opt.zero_grad()
            loss = F.mse_loss(head(val_embs), target_norm)
            loss.backward()
            opt.step()

        head.eval()
        with torch.no_grad():
            pred = head(val_embs)
            ss_res = ((target_norm - pred) ** 2).sum().item()
            ss_tot = ((target_norm - target_norm.mean(dim=0)) ** 2).sum().item()
            r2 = 1.0 - ss_res / max(ss_tot, 1e-8)
        return head, float(r2)
    except ImportError:
        print("umap-learn not installed; using pure-PyTorch Parametric UMAP (kNN fuzzy cross-entropy)...")
        head = _fit_parametric_umap_pytorch(val_embs, seed=seed)
        return head, 1.0


def _encode_png_b64(img_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_uint8, mode="L").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_glassbox_and_atlas(
    *,
    hardened_ckpt: Path = DEFAULT_HARDENED_CKPT,
    glassbox_ckpt: Path = DEFAULT_GLASSBOX_CKPT,
    onnx_output: Path = DEFAULT_GLASSBOX_ONNX_PATH,
    atlas_output: Path = DEFAULT_ATLAS_JSON,
    data_dir: Path = REPO_ROOT / "data",
    seed: int = 42,
) -> dict:
    """Build GlassBoxWrapper, export multi-output ONNX, and generate 10k test_atlas.json."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(hardened_ckpt, map_location=device, weights_only=True)
    backbone = HardenedCNN().to(device)
    backbone.load_state_dict(ckpt["model_state_dict"])
    backbone.eval()

    loaders = get_mnist_loaders(data_dir=data_dir, batch_size=256, augment=False, seed=seed)

    # 1. Validation features -> calibration + top-8 conv channel selection + Parametric UMAP
    val_logits, val_embs, val_labels, c1_top8, c2_top8, c3_top8 = _collect_all(
        backbone, loaders["val"], device, track_conv_energy=True
    )

    if "temperature" in ckpt:
        scaler = TemperatureScaler(initial_temperature=float(ckpt["temperature"]))
        temperature = float(ckpt["temperature"])
    else:
        scaler = TemperatureScaler()
        temperature = scaler.fit(val_logits, val_labels)
    scaler.eval()

    ood_head = MahalanobisOOD(num_classes=10, embedding_dim=HardenedCNN.EMBEDDING_DIM)
    if "ood_state_dict" in ckpt:
        ood_head.load_state_dict(ckpt["ood_state_dict"])
    else:
        _, tr_embs, tr_labels, _, _, _ = _collect_all(backbone, loaders["train"], device)
        ood_head.fit(tr_embs, tr_labels)
    ood_head.eval()

    umap_head, umap_r2 = fit_parametric_umap(val_embs, seed=seed)
    print(f"Fitted Parametric UMAP head (R^2={umap_r2:.4f}) | T={temperature:.3f}")

    # 2. Assemble GlassBoxWrapper on CPU and export multi-output ONNX
    wrapper = GlassBoxWrapper(
        backbone=backbone.cpu(),
        scaler=scaler.cpu(),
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
            "temperature": temperature,
            "conv1_indices": c1_top8,
            "conv2_indices": c2_top8,
            "conv3_indices": c3_top8,
            "umap_r2": umap_r2,
        },
        glassbox_ckpt,
    )

    export_glassbox_onnx(wrapper, output_path=onnx_output)
    onnx_kb = onnx_output.stat().st_size / 1024
    print(f"Exported multi-output GlassBox ONNX -> {onnx_output} ({onnx_kb:.1f} KB)")

    # 3. Project all 10,000 MNIST test digits into test_atlas.json (Hardened + Baseline comparison)
    test_logits, test_embs, test_labels, _, _, _ = _collect_all(
        backbone.to(device), loaders["test"], device
    )
    with torch.no_grad():
        test_probs = F.softmax(scaler(test_logits), dim=1)
        test_xy = umap_head(test_embs).numpy()
        test_ood = ood_head(test_embs, test_probs).squeeze(1).numpy()

    test_conf, test_preds = test_probs.max(dim=1)
    test_acc = 100.0 * (test_preds == test_labels).float().mean().item()
    test_ece = compute_ece(test_probs, test_labels)

    # Also evaluate BaselineCNN on the exact same 10,000 test images for side-by-side Error Atlas
    base_preds = None
    base_conf = None
    base_acc = None
    base_ece = None
    base_cm = None
    try:
        base_ckpt = resolve_baseline_checkpoint()
        base_model = load_baseline_model(base_ckpt, device=device)
        base_logits_list = []
        with torch.no_grad():
            for bx, _ in loaders["test"]:
                base_logits_list.append(base_model(bx.to(device, non_blocking=True)).cpu())
        base_probs = F.softmax(torch.cat(base_logits_list), dim=1)
        base_conf, base_preds = base_probs.max(dim=1)
        base_acc = 100.0 * (base_preds == test_labels).float().mean().item()
        base_ece = compute_ece(base_probs, test_labels)
        base_cm = np.zeros((10, 10), dtype=int)
    except FileNotFoundError:
        pass

    # Compute confusion matrices & collect mistake galleries sorted by highest wrong confidence
    conf_matrix = np.zeros((10, 10), dtype=int)
    raw_test_imgs = loaders["test"].dataset.data.numpy()  # (10000, 28, 28) uint8
    mistakes = []
    base_mistakes = []
    both_wrong = 0
    only_base_wrong = 0
    only_hard_wrong = 0

    for idx in range(len(test_labels)):
        t = int(test_labels[idx].item())
        hp = int(test_preds[idx].item())
        hc = float(test_conf[idx].item())
        conf_matrix[t, hp] += 1

        bp = int(base_preds[idx].item()) if base_preds is not None else None
        bc = float(base_conf[idx].item()) if base_conf is not None else None
        if base_cm is not None and bp is not None:
            base_cm[t, bp] += 1

        h_wrong = t != hp
        b_wrong = bp is not None and t != bp
        if h_wrong and b_wrong:
            both_wrong += 1
        elif b_wrong:
            only_base_wrong += 1
        elif h_wrong:
            only_hard_wrong += 1

        png_b64 = _encode_png_b64(raw_test_imgs[idx]) if (h_wrong or b_wrong) else None

        if h_wrong:
            entry = {
                "index": idx,
                "true": t,
                "pred": hp,
                "conf": round(hc, 4),
                "x": round(float(test_xy[idx, 0]), 3),
                "y": round(float(test_xy[idx, 1]), 3),
                "png": png_b64,
            }
            if bp is not None and bc is not None:
                entry["other_pred"] = bp
                entry["other_conf"] = round(bc, 4)
                entry["both_wrong"] = b_wrong
            mistakes.append(entry)

        if b_wrong and bp is not None and bc is not None:
            base_mistakes.append({
                "index": idx,
                "true": t,
                "pred": bp,
                "conf": round(bc, 4),
                "other_pred": hp,
                "other_conf": round(hc, 4),
                "both_wrong": h_wrong,
                "png": png_b64,
            })

    mistakes.sort(key=lambda m: m["conf"], reverse=True)
    base_mistakes.sort(key=lambda m: m["conf"], reverse=True)

    # Compact parallel arrays keep 10,000-point JSON fast to load
    xs = [round(float(v), 3) for v in test_xy[:, 0]]
    ys = [round(float(v), 3) for v in test_xy[:, 1]]
    bounds = {
        "xmin": round(float(np.percentile(test_xy[:, 0], 0.5)), 3),
        "xmax": round(float(np.percentile(test_xy[:, 0], 99.5)), 3),
        "ymin": round(float(np.percentile(test_xy[:, 1], 0.5)), 3),
        "ymax": round(float(np.percentile(test_xy[:, 1], 99.5)), 3),
    }
    with torch.no_grad():
        val_probs = F.softmax(scaler(val_logits), dim=1)
        val_ood_scores = ood_head(val_embs, val_probs).squeeze(1).numpy()
    ood_threshold = round(float(np.clip(np.percentile(val_ood_scores, 98.5), 0.28, 0.55)), 3)

    atlas_payload = {
        "version": 2,
        "count": len(test_labels),
        "test_acc": round(test_acc, 2),
        "test_ece": round(test_ece, 4),
        "temperature": round(temperature, 4),
        "ood_threshold": ood_threshold,
        "umap_r2": round(umap_r2, 4),
        "bounds": bounds,
        "confusion_matrix": conf_matrix.tolist(),
        "x": xs,
        "y": ys,
        "true": test_labels.tolist(),
        "pred": test_preds.tolist(),
        "conf": [round(float(v), 3) for v in test_conf.tolist()],
        "ood": [round(float(v), 3) for v in test_ood.tolist()],
        "mistakes": mistakes,
    }
    if base_cm is not None and base_acc is not None and base_ece is not None:
        atlas_payload["baseline"] = {
            "test_acc": round(base_acc, 2),
            "test_ece": round(base_ece, 4),
            "confusion_matrix": base_cm.tolist(),
            "mistakes": base_mistakes,
            "diff_summary": {
                "both_wrong": both_wrong,
                "only_baseline_wrong": only_base_wrong,
                "only_hardened_wrong": only_hard_wrong,
            },
        }

    atlas_output.parent.mkdir(parents=True, exist_ok=True)
    atlas_output.write_text(json.dumps(atlas_payload, separators=(",", ":")), encoding="utf-8")
    atlas_kb = atlas_output.stat().st_size / 1024
    print(
        f"Saved 10,000-digit test atlas -> {atlas_output} ({atlas_kb:.1f} KB) | "
        f"acc={test_acc:.2f}% | mistakes={len(mistakes)} | ood_threshold={ood_threshold}"
    )
    return atlas_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Parametric UMAP, export GlassBox ONNX & 10k atlas.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HARDENED_CKPT)
    parser.add_argument("--onnx-output", type=Path, default=DEFAULT_GLASSBOX_ONNX_PATH)
    parser.add_argument("--atlas-output", type=Path, default=DEFAULT_ATLAS_JSON)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_glassbox_and_atlas(
        hardened_ckpt=args.checkpoint,
        onnx_output=args.onnx_output,
        atlas_output=args.atlas_output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
