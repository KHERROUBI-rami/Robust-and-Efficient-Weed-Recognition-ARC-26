"""Clean-to-Corrupted Knowledge Distillation (ConvNeXt-Tiny -> MobileNetV3-Large) for Track B."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from dataset import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DeepWeedsDataset,
    apply_field_distortions,
)
import model as model_lib


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_teacher(num_classes: int = 9, pretrained: bool = True) -> nn.Module:
    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    net = convnext_tiny(weights=weights)
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, num_classes)
    return net


class PairedDistillationDataset(Dataset):
    """Returns aligned (clean_tensor, student_tensor, label) from identical geometric crops."""

    def __init__(self, images_dir: str, csv_path: str, img_size: int = 256) -> None:
        self.samples: List[Tuple[str, int]] = []
        with open(csv_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                self.samples.append((os.path.join(images_dir, row["Filename"].strip()), int(row["Label"])))

        self.geo_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomRotation(degrees=180),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ])
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.cutout = transforms.RandomErasing(p=0.35, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0)

    def compute_class_weights(self, num_classes: int = 9) -> torch.Tensor:
        labels = np.array([lbl for _, lbl in self.samples], dtype=np.int64)
        counts = np.maximum(np.bincount(labels, minlength=num_classes).astype(np.float64), 1.0)
        weights = len(labels) / (num_classes * counts)
        weights = weights / weights.mean()
        return torch.tensor(weights, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            base_img = self.geo_tf(im.convert("RGB"))

        clean_tensor = self.to_tensor(base_img)

        student_img = apply_field_distortions(base_img, severity="random") if np.random.random() < 0.80 else base_img
        student_tensor = self.cutout(self.to_tensor(student_img))
        return clean_tensor, student_tensor, label


@torch.no_grad()
def evaluate(net: nn.Module, loader: DataLoader, device: torch.device) -> float:
    net.eval()
    y_true, y_pred = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        preds = torch.argmax(net(images), dim=1).cpu().numpy()
        y_pred.append(preds)
        y_true.append(targets.numpy())
    return 100.0 * float(f1_score(np.concatenate(y_true), np.concatenate(y_pred), average="macro", zero_division=0))


def train_teacher(args: argparse.Namespace, device: torch.device, use_amp: bool) -> str:
    num_classes = len(CLASS_NAMES)
    train_csv = os.path.join(args.labels_dir, f"train_subset{args.subset}.csv")
    val_csv = os.path.join(args.labels_dir, f"val_subset{args.subset}.csv")

    # Clean-only training for maximum teacher accuracy
    train_ds = DeepWeedsDataset(args.images_dir, train_csv, mode="train", img_size=args.img_size)
    val_clean_ds = DeepWeedsDataset(args.images_dir, val_csv, mode="clean", img_size=args.img_size)

    class CleanTeacherWrapper(Dataset):
        def __init__(self, base: DeepWeedsDataset) -> None:
            self.base = base

        def __len__(self) -> int:
            return len(self.base)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
            path, label = self.base.samples[idx]
            with Image.open(path) as im:
                img = self.base.geo_tf(im.convert("RGB"))
            return self.base.to_tensor(img), label

    pin = device.type == "cuda"
    train_loader = DataLoader(CleanTeacherWrapper(train_ds), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_clean_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)

    teacher = build_teacher(num_classes=num_classes, pretrained=True).to(device)
    weights = train_ds.compute_class_weights(num_classes)
    weights = (weights / weights.mean()).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=args.teacher_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.teacher_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_clean_f1 = -1.0
    teacher_ckpt = os.path.join(args.output_dir, "teacher_best.pth")
    print(f"\n=== [STAGE 1/2] Training ConvNeXt-Tiny Teacher ({args.teacher_epochs} epochs on Clean) ===")

    for epoch in range(1, args.teacher_epochs + 1):
        t0 = time.time()
        teacher.train()
        total_loss, total_n = 0.0, 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(teacher(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * targets.size(0)
            total_n += targets.size(0)
        scheduler.step()

        val_f1 = evaluate(teacher, val_loader, device)
        marker = ""
        if val_f1 > best_clean_f1:
            best_clean_f1 = val_f1
            torch.save({"model_state_dict": teacher.state_dict(), "val_clean_f1": val_f1}, teacher_ckpt)
            marker = "  <-- BEST TEACHER"
        print(f"Teacher Epoch {epoch:02d}/{args.teacher_epochs:02d} ({time.time() - t0:.1f}s) | "
              f"Loss: {total_loss / max(total_n, 1):.4f} | Val Clean F1: {val_f1:.2f}%{marker}")

    return teacher_ckpt


def train_student_kd(args: argparse.Namespace, teacher_ckpt: str, device: torch.device, use_amp: bool) -> None:
    num_classes = len(CLASS_NAMES)
    train_csv = os.path.join(args.labels_dir, f"train_subset{args.subset}.csv")
    val_csv = os.path.join(args.labels_dir, f"val_subset{args.subset}.csv")
    test_csv = os.path.join(args.labels_dir, f"test_subset{args.subset}.csv")

    paired_ds = PairedDistillationDataset(args.images_dir, train_csv, img_size=args.img_size)
    val_clean_ds = DeepWeedsDataset(args.images_dir, val_csv, mode="clean", img_size=args.img_size)
    val_corr_ds = DeepWeedsDataset(args.images_dir, val_csv, mode="corrupted", img_size=args.img_size)
    test_clean_ds = DeepWeedsDataset(args.images_dir, test_csv, mode="clean", img_size=args.img_size)
    test_corr_ds = DeepWeedsDataset(args.images_dir, test_csv, mode="corrupted", img_size=args.img_size)

    pin = device.type == "cuda"
    train_loader = DataLoader(paired_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin)
    val_clean_loader = DataLoader(val_clean_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=pin)
    val_corr_loader = DataLoader(val_corr_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=pin)
    test_clean_loader = DataLoader(test_clean_ds, batch_size=args.batch_size, shuffle=False,
                                   num_workers=args.num_workers, pin_memory=pin)
    test_corr_loader = DataLoader(test_corr_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=pin)

    # Load frozen Teacher
    teacher = build_teacher(num_classes=num_classes, pretrained=False)
    t_state = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    teacher.load_state_dict(t_state["model_state_dict"], strict=True)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Build Student
    student = model_lib.build_model(num_classes=num_classes, pretrained=True).to(device)
    if args.student_init and os.path.isfile(args.student_init):
        student = model_lib.load_checkpoint(args.student_init, device=str(device), num_classes=num_classes).train()
        print(f"Initialized Student from checkpoint: {args.student_init}")

    class_weights = paired_ds.compute_class_weights(num_classes).to(device)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    kl_criterion = nn.KLDivLoss(reduction="batchmean")

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.student_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.student_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_robust_f1 = -1.0
    best_epoch = 0
    best_ckpt_path = os.path.join(args.output_dir, "best_model.pth")
    history = []
    T = args.temperature
    alpha = args.alpha

    print(f"\n=== [STAGE 2/2] Clean-to-Corrupted KD -> MobileNetV3-Large ({args.student_epochs} epochs) ===")
    for epoch in range(1, args.student_epochs + 1):
        t0 = time.time()
        student.train()
        running_loss, total_n = 0.0, 0

        for clean_imgs, student_imgs, targets in train_loader:
            clean_imgs = clean_imgs.to(device, non_blocking=True)
            student_imgs = student_imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    teacher_logits = teacher(clean_imgs)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                student_logits = student(student_imgs)
                ce_loss = ce_criterion(student_logits, targets)
                kd_loss = kl_criterion(
                    F.log_softmax(student_logits / T, dim=1),
                    F.softmax(teacher_logits.float() / T, dim=1),
                ) * (T * T)
                loss = (1.0 - alpha) * ce_loss + alpha * kd_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            total_n += bs

        scheduler.step()
        val_clean_f1 = evaluate(student, val_clean_loader, device)
        val_corr_f1 = evaluate(student, val_corr_loader, device)
        val_robust_f1 = 0.5 * (val_clean_f1 + val_corr_f1)

        history.append({
            "epoch": epoch,
            "train_loss": round(running_loss / max(total_n, 1), 4),
            "val_clean_macro_f1": round(val_clean_f1, 3),
            "val_corrupted_macro_f1": round(val_corr_f1, 3),
            "val_robust_macro_f1": round(val_robust_f1, 3),
        })

        marker = ""
        if val_robust_f1 > best_robust_f1:
            best_robust_f1 = val_robust_f1
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": student.state_dict(),
                    "epoch": epoch,
                    "val_clean_macro_f1": val_clean_f1,
                    "val_corrupted_macro_f1": val_corr_f1,
                    "val_robust_macro_f1": val_robust_f1,
                    "class_names": CLASS_NAMES,
                },
                best_ckpt_path,
            )
            marker = "  <-- BEST STUDENT"

        print(
            f"Student Epoch {epoch:02d}/{args.student_epochs:02d} ({time.time() - t0:.1f}s) | "
            f"Loss: {running_loss / max(total_n, 1):.4f} | Val Clean F1: {val_clean_f1:.2f}% | "
            f"Val Corr F1: {val_corr_f1:.2f}% | Robust F1: {val_robust_f1:.2f}%{marker}"
        )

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

    print("\n=== FINAL TEST (exp3_distillation - FP32 Student) ===")
    print(f"Test Clean Macro F1     : {test_clean_f1:.2f}%")
    print(f"Test Corrupted Macro F1 : {test_corr_f1:.2f}%")
    print(f"Test Robust Macro F1    : {test_robust_f1:.2f}%")
    print(f"Saved metrics -> {metrics_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean-to-Corrupted KD for Track B.")
    p.add_argument("--images-dir", default="../DeepWeeds/images")
    p.add_argument("--labels-dir", default="../DeepWeeds/labels")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--output-dir", default="runs/exp3_distillation")
    p.add_argument("--stage", choices=["both", "teacher", "student"], default="both")
    p.add_argument("--teacher-ckpt", default="")
    p.add_argument("--student-init", default="")
    p.add_argument("--teacher-epochs", type=int, default=15)
    p.add_argument("--student-epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--teacher-lr", type=float, default=1.5e-4)
    p.add_argument("--student-lr", type=float, default=3e-4)
    p.add_argument("--temperature", type=float, default=3.5)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    teacher_ckpt = args.teacher_ckpt or os.path.join(args.output_dir, "teacher_best.pth")
    if args.stage in ("both", "teacher"):
        teacher_ckpt = train_teacher(args, device, use_amp)
    if args.stage in ("both", "student"):
        train_student_kd(args, teacher_ckpt, device, use_amp)


if __name__ == "__main__":
    main()
