"""Train MobileNetV3-Large on DeepWeeds (Track B) with class-weighted loss,
cosine annealing, and Robust Macro F1 checkpointing.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from dataset import CLASS_NAMES, DeepWeedsDataset
import model as model_lib


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    for fn_name in ("build_model", "create_model", "build_mobilenetv3_large", "get_model"):
        builder = getattr(model_lib, fn_name, None)
        if callable(builder):
            sig = inspect.signature(builder)
            kwargs = {}
            if "num_classes" in sig.parameters:
                kwargs["num_classes"] = num_classes
            if "pretrained" in sig.parameters:
                kwargs["pretrained"] = pretrained
            return builder(**kwargs)

    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    net = mobilenet_v3_large(weights=weights)
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, num_classes)
    return net


def compute_class_weights(dataset: DeepWeedsDataset, num_classes: int) -> torch.Tensor:
    labels = np.array([lbl for _, lbl in dataset.samples], dtype=np.int64)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    net.eval()
    y_true = []
    y_pred = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = net(images)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        y_pred.append(preds)
        y_true.append(targets.numpy())

    y_true_arr = np.concatenate(y_true)
    y_pred_arr = np.concatenate(y_pred)
    return 100.0 * float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))


def train_one_epoch(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    net.train()
    running_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = net(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = targets.size(0)
        running_loss += float(loss.item()) * bs
        total_samples += bs

    return running_loss / max(total_samples, 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Track B MobileNetV3-Large on DeepWeeds.")
    p.add_argument("--images-dir", default="../DeepWeeds/images")
    p.add_argument("--labels-dir", default="../DeepWeeds/labels")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--output-dir", default="runs/track_b_v1")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    num_classes = len(CLASS_NAMES)

    train_csv = os.path.join(args.labels_dir, f"train_subset{args.subset}.csv")
    val_csv = os.path.join(args.labels_dir, f"val_subset{args.subset}.csv")
    test_csv = os.path.join(args.labels_dir, f"test_subset{args.subset}.csv")

    train_ds = DeepWeedsDataset(args.images_dir, train_csv, mode="train", img_size=args.img_size)
    val_clean_ds = DeepWeedsDataset(args.images_dir, val_csv, mode="clean", img_size=args.img_size)
    val_corr_ds = DeepWeedsDataset(args.images_dir, val_csv, mode="corrupted", img_size=args.img_size)
    test_clean_ds = DeepWeedsDataset(args.images_dir, test_csv, mode="clean", img_size=args.img_size)
    test_corr_ds = DeepWeedsDataset(args.images_dir, test_csv, mode="corrupted", img_size=args.img_size)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=False,
    )
    val_clean_loader = DataLoader(
        val_clean_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )
    val_corr_loader = DataLoader(
        val_corr_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )
    test_clean_loader = DataLoader(
        test_clean_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )
    test_corr_loader = DataLoader(
        test_corr_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )

    net = create_model(num_classes=num_classes, pretrained=not args.no_pretrained).to(device)
    class_weights = compute_class_weights(train_ds, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_robust_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    best_ckpt_path = os.path.join(args.output_dir, "best_model.pth")
    history = []

    print(f"Device: {device} | Train: {len(train_ds)} | Val: {len(val_clean_ds)} | Test: {len(test_clean_ds)}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(net, train_loader, criterion, optimizer, scaler, device, use_amp)
        scheduler.step()

        val_clean_f1 = evaluate(net, val_clean_loader, device)
        val_corr_f1 = evaluate(net, val_corr_loader, device)
        val_robust_f1 = 0.5 * (val_clean_f1 + val_corr_f1)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_clean_macro_f1": round(val_clean_f1, 3),
            "val_corrupted_macro_f1": round(val_corr_f1, 3),
            "val_robust_macro_f1": round(val_robust_f1, 3),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
        })

        marker = ""
        if val_robust_f1 > best_robust_f1:
            best_robust_f1 = val_robust_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": net.state_dict(),
                    "epoch": epoch,
                    "val_clean_macro_f1": val_clean_f1,
                    "val_corrupted_macro_f1": val_corr_f1,
                    "val_robust_macro_f1": val_robust_f1,
                    "class_names": CLASS_NAMES,
                },
                best_ckpt_path,
            )
            marker = "  <-- BEST"
        else:
            epochs_no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | "
            f"Loss: {train_loss:.4f} | Val Clean F1: {val_clean_f1:.2f}% | "
            f"Val Corr F1: {val_corr_f1:.2f}% | Robust F1: {val_robust_f1:.2f}%{marker}"
        )

        if epochs_no_improve >= args.patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
            break

    best_net = model_lib.load_checkpoint(best_ckpt_path, device=str(device), num_classes=num_classes)
    test_clean_f1 = evaluate(best_net, test_clean_loader, device)
    test_corr_f1 = evaluate(best_net, test_corr_loader, device)
    test_robust_f1 = 0.5 * (test_clean_f1 + test_corr_f1)

    metrics: Dict[str, object] = {
        "best_epoch": best_epoch,
        "best_val_robust_macro_f1": round(best_robust_f1, 3),
        "test_clean_macro_f1": round(test_clean_f1, 3),
        "test_corrupted_macro_f1": round(test_corr_f1, 3),
        "test_robust_macro_f1": round(test_robust_f1, 3),
        "args": vars(args),
        "history": history,
    }
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== FINAL TEST (FP32 Best Checkpoint) ===")
    print(f"Test Clean Macro F1     : {test_clean_f1:.2f}%")
    print(f"Test Corrupted Macro F1 : {test_corr_f1:.2f}%")
    print(f"Test Robust Macro F1    : {test_robust_f1:.2f}%")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
