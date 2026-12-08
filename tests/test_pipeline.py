"""Unit and integration tests for IndusGuard-AI."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient
import torch

from api.main import app
from src.agents.crew import IndustrialInspectionCrew
from src.config import DEFECT_CLASSES
from src.rag.pipeline import SafetyRAGPipeline
from src.vision.dataset import SyntheticIndustrialDataset, generate_synthetic_asset_image
from src.vision.model import DefectPredictor, IndustrialDefectNet


def test_pytorch_model_forward_shape() -> None:
    model = IndustrialDefectNet(num_classes=len(DEFECT_CLASSES), pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, len(DEFECT_CLASSES))


def test_synthetic_dataset_and_predictor() -> None:
    ds = SyntheticIndustrialDataset(samples_per_class=2, train=False)
    assert len(ds) == 2 * len(DEFECT_CLASSES)
    tensor, label = ds[0]
    assert tensor.shape == (3, 224, 224)
    assert 0 <= label < len(DEFECT_CLASSES)

    img = generate_synthetic_asset_image("corrosion", seed=7)
    predictor = DefectPredictor()
    pred = predictor.predict(img)
    assert pred.predicted_class in DEFECT_CLASSES
    assert 0.0 <= pred.confidence <= 1.0
    assert len(pred.hotspot_region) == 4


def test_rag_pipeline_retrieves_relevant_sops() -> None:
    rag = SafetyRAGPipeline()
    res = rag.query("corrosion wall loss ultrasonic thickness API 570", top_k=2)
    assert len(res.clauses) >= 1
    assert any("corrosion" in c.source for c in res.clauses)


def test_multi_agent_inspection_crew() -> None:
    crew = IndustrialInspectionCrew()
    img = generate_synthetic_asset_image("thermal_hotspot", seed=11)
    report = crew.run_inspection(img, asset_id="FURNACE-WALL-03")
    assert report.asset_id == "FURNACE-WALL-03"
    assert 0 <= report.risk_score <= 100
    assert len(report.agent_trace) == 4
    assert "FURNACE-WALL-03" in report.to_markdown()


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    rag_resp = client.post("/rag/query", json={"query": "weld crack LOTO", "top_k": 2})
    assert rag_resp.status_code == 200
    assert len(rag_resp.json()["clauses"]) >= 1

    img = generate_synthetic_asset_image("oil_leak", seed=99)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    inspect_resp = client.post(
        "/inspect",
        files={"file": ("leak.png", buf, "image/png")},
        data={"asset_id": "PUMP-SEAL-12"},
    )
    assert inspect_resp.status_code == 200
    body = inspect_resp.json()
    assert body["asset_id"] == "PUMP-SEAL-12"
    assert "work_order_priority" in body
