"""FastAPI service exposing IndusGuard-AI inspection and RAG endpoints."""

from __future__ import annotations

import io
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from src import __version__
from src.agents.crew import IndustrialInspectionCrew
from src.rag.pipeline import SafetyRAGPipeline

app = FastAPI(
    title="IndusGuard-AI API",
    description="Multi-Modal Industrial Asset Inspection, Defect Detection & Agentic Safety Copilot",
    version=__version__,
)

crew = IndustrialInspectionCrew()
rag = crew.rag_pipeline


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Natural-language safety/SOP query")
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness and readiness check for container orchestration."""
    return {"status": "healthy", "version": __version__}


@app.post("/inspect")
async def inspect_asset(
    file: UploadFile = File(..., description="Industrial asset inspection image (PNG/JPEG)"),
    asset_id: str = Form(default="PIPE-UNIT-01"),
) -> dict[str, Any]:
    """Run PyTorch CV -> VLM -> RAG -> Agentic Safety Report pipeline on an uploaded image."""
    raw = await file.read()
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc

    report = crew.run_inspection(image=image, asset_id=asset_id)
    return report.to_dict()


@app.post("/rag/query")
def query_sops(payload: RAGQueryRequest) -> dict[str, Any]:
    """Query indexed Industrial Safety SOPs (API 570, ASME Sec VIII, OSHA 1910.119)."""
    res = rag.query(payload.query, top_k=payload.top_k)
    return {
        "query": res.query,
        "answer": res.answer,
        "clauses": [
            {
                "source": c.source,
                "section": c.section,
                "score": c.score,
                "content": c.content,
            }
            for c in res.clauses
        ],
    }
