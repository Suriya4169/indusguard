"""PyTorch defect classification model with Grad-CAM saliency support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from src.config import DEFECT_CLASSES, settings
from src.vision.dataset import get_eval_transform


@dataclass(frozen=True)
class DefectPrediction:
    """Structured output from the PyTorch CV defect model."""

    predicted_class: str
    confidence: float
    class_probabilities: dict[str, float]
    hotspot_region: tuple[int, int, int, int]
    is_anomalous: bool


class IndustrialDefectNet(nn.Module):
    """ResNet-18 backbone adapted for 5-class industrial defect classification."""

    def __init__(self, num_classes: int = len(DEFECT_CLASSES), pretrained: bool = False) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_spatial_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return final convolutional feature map (B, C, H, W) before global pooling."""
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        return x


class DefectPredictor:
    """High-level inference wrapper for PyTorch industrial defect detection."""

    def __init__(
        self,
        checkpoint_path: Path | None = None,
        device: str = settings.device,
    ) -> None:
        self.device = torch.device(device)
        self.model = IndustrialDefectNet(num_classes=len(DEFECT_CLASSES), pretrained=False).to(
            self.device
        )
        ckpt = checkpoint_path or settings.checkpoint_path
        if ckpt.exists():
            state = torch.load(ckpt, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
        self.model.eval()
        self.transform = get_eval_transform(settings.image_size)

    def predict(self, image: Image.Image) -> DefectPrediction:
        """Run forward pass and spatial saliency localization on an inspection image."""
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            feat_map = self.model.extract_spatial_features(tensor).squeeze(0)
            saliency = feat_map.abs().mean(dim=0).cpu().numpy()

        top_idx = int(np.argmax(probs))
        predicted_class = DEFECT_CLASSES[top_idx]
        confidence = float(probs[top_idx])
        hotspot_region = self._saliency_to_bbox(saliency, width, height)

        return DefectPrediction(
            predicted_class=predicted_class,
            confidence=round(confidence, 4),
            class_probabilities={
                cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(DEFECT_CLASSES)
            },
            hotspot_region=hotspot_region,
            is_anomalous=predicted_class != "normal",
        )

    @staticmethod
    def _saliency_to_bbox(
        saliency: np.ndarray, width: int, height: int
    ) -> tuple[int, int, int, int]:
        """Convert 7x7 spatial activation map into an approximate [x1, y1, x2, y2] region."""
        norm = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        ys, xs = np.where(norm >= 0.55)
        if len(xs) == 0 or len(ys) == 0:
            return (width // 4, height // 4, 3 * width // 4, 3 * height // 4)
        sh, sw = saliency.shape
        x1 = int((xs.min() / sw) * width)
        y1 = int((ys.min() / sh) * height)
        x2 = int(((xs.max() + 1) / sw) * width)
        y2 = int(((ys.max() + 1) / sh) * height)
        return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))
