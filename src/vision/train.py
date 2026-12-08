"""Training and evaluation script for the PyTorch IndustrialDefectNet."""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.metrics import classification_report
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import DEFECT_CLASSES, settings
from src.vision.dataset import SyntheticIndustrialDataset
from src.vision.model import IndustrialDefectNet


def train_and_evaluate(
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 3e-4,
    samples_per_class: int = 40,
    checkpoint_path: Path = settings.checkpoint_path,
) -> dict[str, float]:
    """Train IndustrialDefectNet on synthetic industrial defects and save best weights."""
    device = torch.device(settings.device)
    train_ds = SyntheticIndustrialDataset(samples_per_class=samples_per_class, train=True, base_seed=42)
    val_ds = SyntheticIndustrialDataset(samples_per_class=max(10, samples_per_class // 4), train=False, base_seed=9999)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = IndustrialDefectNet(num_classes=len(DEFECT_CLASSES), pretrained=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        scheduler.step()

        val_acc, preds, targets = evaluate(model, val_loader, device)
        avg_loss = running_loss / len(train_ds)
        print(f"Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | val_acc={val_acc:.4f}")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({"model_state_dict": model.state_dict(), "val_acc": best_acc}, checkpoint_path)

    print("\nValidation Classification Report:")
    print(classification_report(targets, preds, target_names=DEFECT_CLASSES, zero_division=0))
    return {"best_val_acc": best_acc}


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, list[int], list[int]]:
    """Compute validation accuracy and predictions."""
    model.eval()
    preds: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            batch_preds = logits.argmax(dim=1).cpu().tolist()
            preds.extend(batch_preds)
            targets.extend(labels.tolist())
    correct = sum(p == t for p, t in zip(preds, targets))
    acc = correct / max(1, len(targets))
    return acc, preds, targets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IndusGuard-AI PyTorch defect classifier")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--samples-per-class", type=int, default=40)
    args = parser.parse_args()
    train_and_evaluate(
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_class=args.samples_per_class,
    )
