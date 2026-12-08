"""Computer Vision module for industrial defect detection and localization."""

from src.vision.dataset import SyntheticIndustrialDataset, generate_synthetic_asset_image
from src.vision.model import DefectPrediction, DefectPredictor, IndustrialDefectNet

__all__ = [
    "DefectPrediction",
    "DefectPredictor",
    "IndustrialDefectNet",
    "SyntheticIndustrialDataset",
    "generate_synthetic_asset_image",
]
