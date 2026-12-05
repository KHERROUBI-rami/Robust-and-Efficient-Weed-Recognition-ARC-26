"""DeepWeeds RGB dataset utilities with domain-safe geometric & compound distortion augmentations."""

from __future__ import annotations

import csv
import io
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_NAMES: List[str] = [
    "Chinee apple",
    "Lantana",
    "Parkinsonia",
    "Parthenium",
    "Prickly acacia",
    "Rubber vine",
    "Siam weed",
    "Snake weed",
    "Negative",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def apply_field_distortions(img: Image.Image, severity: str = "random") -> Image.Image:
    """Apply brightness/contrast shifts and sensor/transmission distortions (no hue/color shifts)."""
    if severity == "fixed":
        rng = np.random.default_rng(42)
        img = ImageEnhance.Brightness(img).enhance(0.75)
        img = ImageEnhance.Contrast(img).enhance(0.80)
        img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=35)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        arr = np.asarray(img, dtype=np.float32)
        arr = np.clip(arr + rng.normal(0.0, 12.0, arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    rng = np.random.default_rng()
    # 55% compound stacked distortions (simulating severe field degradation), 45% moderate
    compound = bool(rng.random() < 0.55)
    p_bc = 0.85 if compound else 0.55
    p_blur = 0.85 if compound else 0.35
    p_jpeg = 0.85 if compound else 0.45
    p_noise = 0.85 if compound else 0.35

    # 1. Brightness & Contrast only (preserves natural plant hue)
    if rng.random() < p_bc:
        b_factor = float(rng.uniform(0.65, 1.35))
        c_factor = float(rng.uniform(0.70, 1.30))
        img = ImageEnhance.Brightness(img).enhance(b_factor)
        img = ImageEnhance.Contrast(img).enhance(c_factor)

    # 2. Motion / Defocus Blur distortion
    if rng.random() < p_blur:
        radius = float(rng.uniform(0.5, 2.2))
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))

    # 3. JPEG Compression distortion
    if rng.random() < p_jpeg:
        quality = int(rng.integers(22, 65))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    # 4. Sensor Gaussian Noise distortion
    if rng.random() < p_noise:
        arr = np.asarray(img, dtype=np.float32)
        sigma = float(rng.uniform(5.0, 17.0))
        arr = np.clip(arr + rng.normal(0.0, sigma, arr.shape), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    return img


class DeepWeedsDataset(Dataset):
    """DeepWeeds dataset backed by official CSV splits."""

    def __init__(
        self,
        images_dir: str,
        csv_path: str,
        mode: str = "train",
        img_size: int = 256,
    ) -> None:
        self.images_dir = images_dir
        self.mode = mode  # "train", "clean", or "corrupted"
        self.samples: List[Tuple[str, int]] = []

        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_path = os.path.join(images_dir, row["Filename"].strip())
                label = int(row["Label"])
                self.samples.append((img_path, label))

        self.geo_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomRotation(degrees=180),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
        ])
        self.eval_resize = transforms.Resize((img_size, img_size))

        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self.cutout = transforms.RandomErasing(p=0.35, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0)

    def compute_class_weights(self, num_classes: int = 9) -> torch.Tensor:
        counts = np.bincount([lbl for _, lbl in self.samples], minlength=num_classes).astype(np.float32)
        weights = len(self.samples) / (num_classes * np.maximum(counts, 1.0))
        return torch.tensor(weights, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")

        if self.mode == "train":
            img = self.geo_tf(img)
            if np.random.random() < 0.80:
                img = apply_field_distortions(img, severity="random")
            tensor = self.to_tensor(img)
            tensor = self.cutout(tensor)
            return tensor, label

        img = self.eval_resize(img)
        if self.mode == "corrupted":
            img = apply_field_distortions(img, severity="fixed")
        return self.to_tensor(img), label


def get_dataloaders(
    images_dir: str,
    labels_dir: str,
    subset: int = 0,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Tuple[Dict[str, DataLoader], torch.Tensor]:
    pin = torch.cuda.is_available()
    train_ds = DeepWeedsDataset(images_dir, os.path.join(labels_dir, f"train_subset{subset}.csv"), mode="train")
    val_clean = DeepWeedsDataset(images_dir, os.path.join(labels_dir, f"val_subset{subset}.csv"), mode="clean")
    val_corr = DeepWeedsDataset(images_dir, os.path.join(labels_dir, f"val_subset{subset}.csv"), mode="corrupted")
    test_clean = DeepWeedsDataset(images_dir, os.path.join(labels_dir, f"test_subset{subset}.csv"), mode="clean")
    test_corr = DeepWeedsDataset(images_dir, os.path.join(labels_dir, f"test_subset{subset}.csv"), mode="corrupted")

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
        "val_clean": DataLoader(val_clean, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "val_corr": DataLoader(val_corr, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "test_clean": DataLoader(test_clean, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
        "test_corr": DataLoader(test_corr, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin),
    }
    return loaders, train_ds.compute_class_weights(len(CLASS_NAMES))
