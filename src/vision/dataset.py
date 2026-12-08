"""Synthetic industrial surface dataset and image generator for training and demos."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from src.config import DEFECT_CLASSES, settings


def generate_synthetic_asset_image(
    defect_class: str,
    size: int = settings.image_size,
    seed: int | None = None,
) -> Image.Image:
    """Generate a synthetic industrial metallic surface image for a given defect class."""
    if defect_class not in DEFECT_CLASSES:
        raise ValueError(f"Unknown defect class '{defect_class}'. Expected one of {DEFECT_CLASSES}.")

    rng = np.random.default_rng(seed)
    # Brushed steel metallic base with subtle horizontal grain
    base_val = rng.integers(125, 165)
    grain = rng.normal(0, 7, size=(size, 1))
    noise = rng.normal(0, 6, size=(size, size))
    steel = np.clip(base_val + grain + noise, 40, 230).astype(np.uint8)
    rgb = np.stack([steel, steel, np.clip(steel + 4, 0, 255).astype(np.uint8)], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    # Add subtle pipe/flange seam lines
    seam_y = int(rng.integers(size // 4, 3 * size // 4))
    draw.line([(0, seam_y), (size, seam_y)], fill=(70, 75, 80, 180), width=2)

    if defect_class == "corrosion":
        for _ in range(int(rng.integers(3, 7))):
            cx = int(rng.integers(30, size - 30))
            cy = int(rng.integers(30, size - 30))
            rx = int(rng.integers(12, 34))
            ry = int(rng.integers(10, 28))
            rust_color = (
                int(rng.integers(135, 185)),
                int(rng.integers(55, 90)),
                int(rng.integers(20, 45)),
                195,
            )
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=rust_color)

    elif defect_class == "crack":
        x = int(rng.integers(20, size // 3))
        y = int(rng.integers(30, size - 30))
        pts = [(x, y)]
        for _ in range(8):
            x += int(rng.integers(12, 24))
            y += int(rng.integers(-16, 17))
            pts.append((min(size - 5, max(5, x)), min(size - 5, max(5, y))))
        draw.line(pts, fill=(22, 22, 24, 240), width=int(rng.integers(2, 4)))

    elif defect_class == "oil_leak":
        cx = int(rng.integers(50, size - 50))
        cy = int(rng.integers(40, size // 2))
        for _ in range(5):
            ox = cx + int(rng.integers(-20, 21))
            oy = cy + int(rng.integers(0, 65))
            r = int(rng.integers(10, 26))
            draw.ellipse([ox - r, oy - r, ox + r, oy + r], fill=(20, 18, 15, 185))

    elif defect_class == "thermal_hotspot":
        cx = int(rng.integers(55, size - 55))
        cy = int(rng.integers(55, size - 55))
        for radius, color in [
            (44, (220, 50, 20, 110)),
            (28, (250, 140, 20, 165)),
            (14, (255, 240, 120, 225)),
        ]:
            draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)

    return img


def get_eval_transform(image_size: int = settings.image_size) -> transforms.Compose:
    """Standard ImageNet-normalized preprocessing pipeline for defect inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_train_transform(image_size: int = settings.image_size) -> transforms.Compose:
    """Data-augmented preprocessing pipeline for training."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class SyntheticIndustrialDataset(Dataset):
    """PyTorch Dataset generating balanced synthetic industrial inspection samples."""

    def __init__(
        self,
        samples_per_class: int = 40,
        image_size: int = settings.image_size,
        train: bool = True,
        base_seed: int = 42,
    ) -> None:
        self.samples: list[tuple[str, int]] = []
        for idx, cls_name in enumerate(DEFECT_CLASSES):
            for i in range(samples_per_class):
                self.samples.append((cls_name, base_seed + idx * 10_000 + i))
        self.image_size = image_size
        self.transform = get_train_transform(image_size) if train else get_eval_transform(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        cls_name, seed = self.samples[index]
        img = generate_synthetic_asset_image(cls_name, size=self.image_size, seed=seed)
        tensor = self.transform(img)
        label = DEFECT_CLASSES.index(cls_name)
        return tensor, label
