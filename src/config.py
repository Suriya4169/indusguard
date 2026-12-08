"""Centralized configuration for IndusGuard-AI."""

from dataclasses import dataclass, field
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent.parent

DEFECT_CLASSES = (
    "normal",
    "corrosion",
    "crack",
    "oil_leak",
    "thermal_hotspot",
)


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with safe defaults."""

    project_name: str = "IndusGuard-AI"
    image_size: int = 224
    num_classes: int = len(DEFECT_CLASSES)
    defect_classes: tuple[str, ...] = DEFECT_CLASSES
    checkpoint_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("INDUSGUARD_CHECKPOINT", str(BASE_DIR / "checkpoints" / "defect_resnet18.pt"))
        )
    )
    sop_dir: Path = field(
        default_factory=lambda: Path(os.getenv("INDUSGUARD_SOP_DIR", str(BASE_DIR / "data" / "sops")))
    )
    vlm_backend: str = os.getenv("INDUSGUARD_VLM_BACKEND", "heuristic")
    vlm_model_id: str = os.getenv("INDUSGUARD_VLM_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
    llm_model_id: str = os.getenv("INDUSGUARD_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    hf_token: str | None = os.getenv("HF_TOKEN")
    device: str = os.getenv("INDUSGUARD_DEVICE", "cpu")


settings = Settings()
