"""VLM-based industrial visual reasoning with pluggable HuggingFace / OpenAI / local backends."""

from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
from PIL import Image

from src.config import settings
from src.vision.model import DefectPrediction


@dataclass(frozen=True)
class VLMObservation:
    """Structured semantic observation produced by the Vision-Language Model."""

    visual_summary: str
    severity: str
    component_context: str
    recommended_ndt: str
    backend_used: str


class VLMInspector:
    """Generates semantic industrial inspection descriptions from images and CV priors."""

    def __init__(self, backend: str = settings.vlm_backend) -> None:
        self.backend = backend
        self._hf_model = None
        self._hf_processor = None

    def inspect(
        self,
        image: Image.Image,
        cv_prediction: DefectPrediction,
        asset_id: str = "PIPE-UNIT-01",
    ) -> VLMObservation:
        """Analyze an industrial image and return structured VLM observations."""
        if self.backend == "huggingface":
            return self._inspect_huggingface(image, cv_prediction, asset_id)
        return self._inspect_heuristic(image, cv_prediction, asset_id)

    def _inspect_huggingface(
        self,
        image: Image.Image,
        cv_prediction: DefectPrediction,
        asset_id: str,
    ) -> VLMObservation:
        """Run inference using a HuggingFace Vision-Language Model (e.g., Qwen2-VL)."""
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        import torch

        if self._hf_model is None or self._hf_processor is None:
            self._hf_processor = AutoProcessor.from_pretrained(settings.vlm_model_id)
            self._hf_model = Qwen2VLForConditionalGeneration.from_pretrained(
                settings.vlm_model_id,
                torch_dtype=torch.float32,
            )

        prompt = (
            f"You are an industrial asset integrity inspector evaluating {asset_id}. "
            f"A CV model flagged '{cv_prediction.predicted_class}' "
            f"(confidence {cv_prediction.confidence:.2f}) at region {cv_prediction.hotspot_region}. "
            "Respond strictly as JSON with keys: visual_summary, severity (Low|Medium|High|Critical), "
            "component_context, recommended_ndt."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self._hf_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._hf_processor(text=[text], images=[image], return_tensors="pt")
        with torch.no_grad():
            output_ids = self._hf_model.generate(**inputs, max_new_tokens=180)
        decoded = self._hf_processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        try:
            payload = json.loads(decoded[decoded.find("{") : decoded.rfind("}") + 1])
            return VLMObservation(
                visual_summary=payload.get("visual_summary", decoded.strip()),
                severity=payload.get("severity", "Medium"),
                component_context=payload.get("component_context", "Process Piping / Flange"),
                recommended_ndt=payload.get("recommended_ndt", "Ultrasonic Thickness Testing"),
                backend_used="huggingface",
            )
        except Exception:
            return VLMObservation(
                visual_summary=decoded.strip()[:300],
                severity="Medium",
                component_context="Process Piping / Flange",
                recommended_ndt="Visual & Ultrasonic Inspection",
                backend_used="huggingface",
            )

    def _inspect_heuristic(
        self,
        image: Image.Image,
        cv_prediction: DefectPrediction,
        asset_id: str,
    ) -> VLMObservation:
        """Deterministic visual-feature + CV-prior reasoning for offline/CI execution."""
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        mean_r, mean_g, mean_b = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
        dark_ratio = float((arr.mean(axis=2) < 60).mean())
        warm_ratio = float(((arr[:, :, 0] - arr[:, :, 2]) > 35).mean())

        defect = cv_prediction.predicted_class
        if defect == "normal":
            severity = "Low"
            ndt = "Routine Visual Monitoring"
            summary = (
                f"Asset {asset_id} exhibits uniform metallic surface finish "
                f"(mean RGB={mean_r:.0f}/{mean_g:.0f}/{mean_b:.0f}) with no active degradation."
            )
        elif defect == "corrosion":
            severity = "High" if warm_ratio > 0.08 or cv_prediction.confidence > 0.75 else "Medium"
            ndt = "Ultrasonic Thickness (UT) Gauging"
            summary = (
                f"Localized iron-oxide discoloration detected on {asset_id} "
                f"(warm-hue coverage={warm_ratio:.1%}) within bbox {cv_prediction.hotspot_region}."
            )
        elif defect == "crack":
            severity = "Critical" if dark_ratio > 0.05 else "High"
            ndt = "Magnetic Particle Inspection (MPI) / Dye Penetrant Testing (DPT)"
            summary = (
                f"Linear surface discontinuity observed along weld/seam on {asset_id} "
                f"(dark-edge ratio={dark_ratio:.1%}) requiring structural integrity check."
            )
        elif defect == "oil_leak":
            severity = "High"
            ndt = "Flange Torque & Mechanical Seal Leak Test"
            summary = (
                f"Dark hydrocarbon sheen/pooling detected beneath {asset_id} seam "
                f"(dark coverage={dark_ratio:.1%}); potential seal/gasket weep."
            )
        else:  # thermal_hotspot
            severity = "Critical" if warm_ratio > 0.10 else "High"
            ndt = "Calibrated Radiometric IR Thermography"
            summary = (
                f"Concentrated thermal emission signature on {asset_id} "
                f"(thermal-hue ratio={warm_ratio:.1%}) indicating overheating or refractory loss."
            )

        return VLMObservation(
            visual_summary=summary,
            severity=severity,
            component_context="Process Piping & Pressure Asset Surface",
            recommended_ndt=ndt,
            backend_used="heuristic",
        )
