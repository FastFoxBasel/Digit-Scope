"""Evaluate BaselineCNN and HardenedCNN on MNIST test + held-out personal freehand benchmark."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from digitscope.data import MNIST_MEAN, MNIST_STD, get_mnist_loaders
from digitscope.models import (
    BaselineCNN,
    HardenedCNN,
    MahalanobisOOD,
    TemperatureScaler,
    compute_ece,
    load_baseline_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = REPO_ROOT / "benchmarks" / "benchmark_300.json"
DEFAULT_BASELINE_CKPT = REPO_ROOT / "artifacts" / "baseline.pt"
DEFAULT_HARDENED_CKPT = REPO_ROOT / "artifacts" / "hardened.pt"
DEFAULT_REPORT_PATH = REPO_ROOT / "experiments" / "benchmark_eval.json"


def compute_auroc(id_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    """Exact AUROC where higher scores indicate OOD (Mann-Whitney U with tie handling)."""
    # Pairwise comparison: P(ood > id) + 0.5 * P(ood == id)
    diff = ood_scores[:, None] - id_scores[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(len(id_scores) * len(ood_scores))


def normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Normalized Shannon entropy in [0, 1] for 10-class probabilities."""
    ent = -(probs * torch.log(probs.clamp(min=1e-7))).sum(dim=1)
    return ent / math.log(10.0)


def load_hardened_bundle(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[HardenedCNN, TemperatureScaler, MahalanobisOOD]:
    """Load HardenedCNN + fitted TemperatureScaler + fitted MahalanobisOOD."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = HardenedCNN().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scaler = TemperatureScaler(initial_temperature=float(ckpt.get("temperature", 1.0))).to(device)
    scaler.eval()

    ood_head = MahalanobisOOD(num_classes=10, embedding_dim=HardenedCNN.EMBEDDING_DIM).to(device)
    if "ood_state_dict" in ckpt:
        ood_head.load_state_dict(ckpt["ood_state_dict"])
    ood_head.eval()

    return model, scaler, ood_head


def _to_norm_tensor(flat_list: list[list[float]], device: torch.device) -> torch.Tensor:
    arr = np.asarray(flat_list, dtype=np.float32).reshape(-1, 1, 28, 28)
    arr = (arr - MNIST_MEAN) / MNIST_STD
    return torch.from_numpy(arr).to(device)


@torch.no_grad()
def _score_batch(
    model: BaselineCNN | HardenedCNN,
    x: torch.Tensor,
    scaler: TemperatureScaler | None = None,
    ood_head: MahalanobisOOD | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(probs [B, 10], ood_score [B])`` on CPU."""
    if isinstance(model, HardenedCNN) and scaler is not None and ood_head is not None:
        logits, emb, _, _ = model.forward_features(x)
        cal_logits = scaler(logits)
        probs = F.softmax(cal_logits, dim=1)
        ood = ood_head(emb, probs).squeeze(1)
        return probs.cpu(), ood.cpu()

    logits = model(x)
    probs = F.softmax(logits, dim=1)
    ood = normalized_entropy(probs)
    return probs.cpu(), ood.cpu()


@torch.no_grad()
def evaluate_model(
    name: str,
    model: BaselineCNN | HardenedCNN,
    benchmark_samples: list[dict],
    device: torch.device,
    *,
    mnist_test_loader=None,
    scaler: TemperatureScaler | None = None,
    ood_head: MahalanobisOOD | None = None,
) -> dict:
    """Evaluate a model across MNIST test (optional) and the held-out freehand benchmark."""
    model.eval()
    result: dict = {"model": name}

    # 1. Clean MNIST test set (accuracy + ECE)
    if mnist_test_loader is not None:
        all_probs = []
        all_labels = []
        for x, y in mnist_test_loader:
            probs, _ = _score_batch(model, x.to(device), scaler, ood_head)
            all_probs.append(probs)
            all_labels.append(y)
        probs_cat = torch.cat(all_probs)
        labels_cat = torch.cat(all_labels)
        mnist_acc = 100.0 * (probs_cat.argmax(dim=1) == labels_cat).float().mean().item()
        mnist_ece = compute_ece(probs_cat, labels_cat)
        result["mnist_test_acc"] = round(mnist_acc, 2)
        result["mnist_test_ece"] = round(mnist_ece, 4)

    # 2. Split benchmark into digits vs OOD
    digit_samples = [s for s in benchmark_samples if not s["is_ood"]]
    ood_samples = [s for s in benchmark_samples if s["is_ood"]]
    digit_labels = torch.tensor([s["label"] for s in digit_samples], dtype=torch.long)

    # 2a. Raw 28x28 (un-framed) accuracy if present
    if digit_samples and "raw_28x28" in digit_samples[0]:
        x_raw = _to_norm_tensor([s["raw_28x28"] for s in digit_samples], device)
        raw_probs, _ = _score_batch(model, x_raw, scaler, ood_head)
        raw_acc = 100.0 * (raw_probs.argmax(dim=1) == digit_labels).float().mean().item()
        result["freehand_raw_acc"] = round(raw_acc, 2)

    # 2b. MNIST-framed 28x28 accuracy + per-style breakdown + ECE
    x_framed = _to_norm_tensor([s["image_28x28"] for s in digit_samples], device)
    id_probs, id_ood = _score_batch(model, x_framed, scaler, ood_head)
    id_preds = id_probs.argmax(dim=1)
    framed_acc = 100.0 * (id_preds == digit_labels).float().mean().item()
    framed_ece = compute_ece(id_probs, digit_labels)

    style_correct: dict[str, int] = defaultdict(int)
    style_total: dict[str, int] = defaultdict(int)
    for sample, pred, true_y in zip(digit_samples, id_preds.tolist(), digit_labels.tolist()):
        style = sample.get("style", "Unknown")
        style_total[style] += 1
        if pred == true_y:
            style_correct[style] += 1

    result["freehand_framed_acc"] = round(framed_acc, 2)
    result["freehand_ece"] = round(framed_ece, 4)
    result["per_style_acc"] = {
        style: round(100.0 * style_correct[style] / total, 1)
        for style, total in style_total.items()
    }

    # 3. Non-digit OOD rejection (AUROC + False-Confident Rate >= 80%)
    if ood_samples:
        x_ood = _to_norm_tensor([s["image_28x28"] for s in ood_samples], device)
        ood_probs, ood_scores = _score_batch(model, x_ood, scaler, ood_head)
        ood_max_conf = ood_probs.max(dim=1).values
        false_conf_80 = 100.0 * (ood_max_conf >= 0.80).float().mean().item()
        mean_ood_conf = 100.0 * ood_max_conf.mean().item()
        auroc = compute_auroc(id_ood.numpy(), ood_scores.numpy())

        result["ood_auroc"] = round(auroc, 4)
        result["ood_false_conf_80_pct"] = round(false_conf_80, 1)
        result["ood_mean_max_conf_pct"] = round(mean_ood_conf, 1)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DigitScope models on MNIST + personal benchmark.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_CKPT)
    parser.add_argument("--hardened", type=Path, default=DEFAULT_HARDENED_CKPT)
    parser.add_argument("--skip-mnist", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bench_data = json.loads(args.benchmark.read_text(encoding="utf-8"))
    samples = bench_data["samples"]

    mnist_test_loader = None
    if not args.skip_mnist:
        mnist_test_loader = get_mnist_loaders(data_dir=REPO_ROOT / "data")["test"]

    reports: list[dict] = []

    baseline_path = args.baseline if args.baseline.exists() else (REPO_ROOT / "baseline.pt")
    if baseline_path.exists():
        base_model = load_baseline_model(baseline_path, device=device)
        reports.append(
            evaluate_model(
                "BaselineCNN",
                base_model,
                samples,
                device,
                mnist_test_loader=mnist_test_loader,
            )
        )

    if args.hardened.exists():
        hard_model, scaler, ood_head = load_hardened_bundle(args.hardened, device=device)
        reports.append(
            evaluate_model(
                "HardenedCNN",
                hard_model,
                samples,
                device,
                mnist_test_loader=mnist_test_loader,
                scaler=scaler,
                ood_head=ood_head,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")

    # Pretty console summary
    print(f"\nBenchmark: {args.benchmark} ({len(samples)} samples)\n")
    for rep in reports:
        print(f"=== {rep['model']} ===")
        if "mnist_test_acc" in rep:
            print(f"  Clean MNIST Test Acc : {rep['mnist_test_acc']:.2f}% (ECE: {rep['mnist_test_ece']:.4f})")
        if "freehand_raw_acc" in rep:
            print(f"  Freehand Acc (Raw)   : {rep['freehand_raw_acc']:.2f}%")
        print(f"  Freehand Acc (Framed): {rep['freehand_framed_acc']:.2f}% (ECE: {rep['freehand_ece']:.4f})")
        print(
            f"  Non-Digit OOD        : AUROC={rep['ood_auroc']:.4f} | "
            f"False-Confident (>=80%)={rep['ood_false_conf_80_pct']:.1f}% | "
            f"Mean Max Conf={rep['ood_mean_max_conf_pct']:.1f}%"
        )
        print("  Per-Style Accuracy (MNIST-Framed):")
        for style, acc in rep["per_style_acc"].items():
            print(f"    - {style}: {acc:.1f}%")
        print()


if __name__ == "__main__":
    main()
