"""Reproducible training pipeline for BaselineCNN and HardenedCNN (with Outlier Exposure).

Usage examples:
    python -m digitscope.train --model hardened --epochs 25
    python -m digitscope.train --model hardened --epochs 20 --no-emnist
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from digitscope.data import (
    default_num_workers,
    get_mnist_loaders,
    get_outlier_dataset,
    set_seed,
)
from digitscope.models import (
    BaselineCNN,
    HardenedCNN,
    MahalanobisOOD,
    TemperatureScaler,
    compute_ece,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _set_bn_train(model: HardenedCNN, mode: bool) -> None:
    """Toggle BatchNorm layers independently so OOD passes never corrupt digit BN running stats."""
    model.bn1.train(mode)
    model.bn2.train(mode)
    model.bn3.train(mode)


@torch.no_grad()
def _recalibrate_bn(model: HardenedCNN, clean_loader: DataLoader, device: torch.device, max_batches: int = 60) -> None:
    """Refresh BatchNorm running stats on clean digits before validation/export."""
    model.eval()
    _set_bn_train(model, True)
    for idx, (x, _) in enumerate(clean_loader):
        if idx >= max_batches:
            break
        model(x.to(device, non_blocking=True))
    model.eval()


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate raw-logit model on a DataLoader -> ``(avg_loss, accuracy_pct)``."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)

    return total_loss / max(1, total), 100.0 * correct / max(1, total)


@torch.no_grad()
def collect_features(
    model: HardenedCNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect ``(logits, embeddings, labels)`` across a DataLoader on CPU."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_embs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, emb, _, _ = model.forward_features(x)
        all_logits.append(logits.cpu())
        all_embs.append(emb.cpu())
        all_labels.append(y.cpu())

    return torch.cat(all_logits), torch.cat(all_embs), torch.cat(all_labels)


def train_hardened(
    *,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 2e-3,
    oe_weight: float = 0.25,
    use_emnist: bool = True,
    seed: int = 42,
    data_dir: Path = REPO_ROOT / "data",
    artifact_path: Path = REPO_ROOT / "artifacts" / "hardened.pt",
    results_path: Path = REPO_ROOT / "experiments" / "results.json",
) -> dict[str, float | int | str]:
    """Train HardenedCNN with BN-safe Outlier Exposure, Temp Scaling (T>=1) & Mahalanobis stats."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training HardenedCNN on {device} (epochs={epochs}, use_emnist={use_emnist})")

    loaders = get_mnist_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        augment=True,
        seed=seed,
    )
    oe_ds = get_outlier_dataset(data_dir=data_dir, use_emnist=use_emnist, seed=seed)
    oe_loader = DataLoader(
        oe_ds,
        batch_size=max(32, batch_size // 4),
        shuffle=True,
        num_workers=default_num_workers(),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    model = HardenedCNN(dropout=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_score = (-1.0, float("-inf"))  # (val_acc, -val_loss)
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    oe_iter = iter(oe_loader)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x_id, y_id in loaders["train"]:
            try:
                x_ood, _ = next(oe_iter)
            except StopIteration:
                oe_iter = iter(oe_loader)
                x_ood, _ = next(oe_iter)

            x_id = x_id.to(device, non_blocking=True)
            y_id = y_id.to(device, non_blocking=True)
            x_ood = x_ood.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # 1. In-distribution pass updates BatchNorm running stats on real digits
            _set_bn_train(model, True)
            id_logits = model(x_id)
            loss_id = criterion(id_logits, y_id)

            # 2. Outlier Exposure pass freezes BatchNorm running stats (matches eval-time BN!)
            _set_bn_train(model, False)
            ood_logits = model(x_ood)
            loss_ood = -F.log_softmax(ood_logits, dim=1).mean()
            _set_bn_train(model, True)

            loss = loss_id + oe_weight * loss_ood
            loss.backward()
            optimizer.step()

            running_loss += loss_id.item() * y_id.size(0)
            seen += y_id.size(0)

        scheduler.step()
        _recalibrate_bn(model, loaders["train_clean"], device, max_batches=50)
        val_loss, val_acc = evaluate_loader(model, loaders["val"], device)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_id_loss={running_loss / max(1, seen):.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.2f}%"
        )

        score = (round(val_acc, 3), -val_loss)
        if score > best_score:
            best_score = score
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()

    # Post-hoc temperature scaling (T >= 1.0) on validation set
    val_logits, _, val_labels = collect_features(model, loaders["val"], device)
    ece_before = compute_ece(F.softmax(val_logits, dim=1), val_labels)
    scaler = TemperatureScaler()
    temperature = scaler.fit(val_logits, val_labels)
    ece_after = compute_ece(F.softmax(scaler(val_logits), dim=1), val_labels)

    # Fit Mahalanobis embedding stats on all 54,000 clean training embeddings
    _, train_embs, train_labels = collect_features(model, loaders["train_clean"], device)
    ood_head = MahalanobisOOD(num_classes=10, embedding_dim=HardenedCNN.EMBEDDING_DIM)
    ood_head.fit(train_embs, train_labels)

    test_loss, test_acc = evaluate_loader(model, loaders["test"], device)
    elapsed_s = time.perf_counter() - t0

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "HardenedCNN",
            "epoch": best_epoch,
            "seed": seed,
            "model_state_dict": best_state,
            "temperature": temperature,
            "ood_state_dict": ood_head.state_dict(),
            "val_loss": best_val_loss,
            "val_acc": best_val_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "ece_before": ece_before,
            "ece_after": ece_after,
        },
        artifact_path,
    )

    summary: dict[str, float | int | str] = {
        "model": "HardenedCNN",
        "device": str(device),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "use_emnist": int(use_emnist),
        "val_loss": round(best_val_loss, 5),
        "val_acc": round(best_val_acc, 3),
        "test_loss": round(test_loss, 5),
        "test_acc": round(test_acc, 3),
        "temperature": round(temperature, 4),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "train_seconds": round(elapsed_s, 1),
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if results_path.exists():
        existing = json.loads(results_path.read_text(encoding="utf-8"))
    existing.append(summary)
    results_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nSaved {artifact_path} (best epoch {best_epoch}) | "
        f"test_acc={test_acc:.2f}% | test_loss={test_loss:.4f} | "
        f"T={temperature:.3f} | ECE: {ece_before:.4f} -> {ece_after:.4f} ({elapsed_s:.1f}s)"
    )
    return summary


def train_baseline(
    *,
    epochs: int = 10,
    batch_size: int = 100,
    lr: float = 1e-3,
    seed: int = 42,
    data_dir: Path = REPO_ROOT / "data",
    artifact_path: Path = REPO_ROOT / "artifacts" / "baseline.pt",
) -> dict[str, float | int | str]:
    """Reproducible CLI equivalent of the fixed BaselineCNN notebook."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = get_mnist_loaders(data_dir=data_dir, batch_size=batch_size, augment=False, seed=seed)
    model = BaselineCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        val_loss, val_acc = evaluate_loader(model, loaders["val"], device)
        print(f"Epoch {epoch:02d}/{epochs} | val_loss={val_loss:.4f} | val_acc={val_acc:.2f}%")
        if val_loss < best_val_loss:
            best_val_loss, best_val_acc, best_epoch = val_loss, val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate_loader(model, loaders["test"], device)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "BaselineCNN",
            "epoch": best_epoch,
            "seed": seed,
            "model_state_dict": best_state,
            "val_loss": best_val_loss,
            "val_acc": best_val_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
        },
        artifact_path,
    )
    print(f"Saved {artifact_path} | test_acc={test_acc:.2f}% | test_loss={test_loss:.4f}")
    return {"model": "BaselineCNN", "test_acc": test_acc, "test_loss": test_loss}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DigitScope BaselineCNN or HardenedCNN.")
    parser.add_argument("--model", choices=["baseline", "hardened"], default="hardened")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--oe-weight", type=float, default=0.25)
    parser.add_argument("--no-emnist", action="store_true", help="Use procedural doodles only for OOD.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.model == "baseline":
        train_baseline(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)
    else:
        train_hardened(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            oe_weight=args.oe_weight,
            use_emnist=not args.no_emnist,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
