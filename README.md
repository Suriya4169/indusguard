# IndusGuard-AI — Multi-Modal Industrial Asset Inspection & Agentic Safety Copilot

An end-to-end **Industrial AI** system designed for automated visual defect detection, Vision-Language reasoning, RAG-grounded safety compliance, and multi-agent work-order generation.

## Architecture

```mermaid
flowchart LR
    A["Industrial Asset Image"] --> B["PyTorch ResNet-18 Defect Classifier + Spatial Saliency"]
    B --> C["VLM Visual Reasoning (Qwen2-VL / Heuristic)"]
    C --> D["SmolAgents Multi-Agent Crew"]
    E["Safety SOPs (API 570, ASME, OSHA)"] --> F["LangChain + TF-IDF RAG Pipeline"]
    F --> D
    D --> G["FastAPI /inspect & Structured Work-Order Report"]
```

## Key Capabilities & Tech Stack Mapping

- **Computer Vision & Deep Learning (PyTorch)**: `IndustrialDefectNet` (ResNet-18 backbone) classifying 5 industrial failure modes (`normal`, `corrosion`, `crack`, `oil_leak`, `thermal_hotspot`) with spatial saliency bounding-box localization and a synthetic industrial surface dataset generator (`src/vision/`).
- **Vision-Language Models (VLMs)**: `VLMInspector` supporting `Qwen/Qwen2-VL-2B-Instruct` via HuggingFace `transformers` plus a deterministic offline heuristic backend (`src/vlm/`).
- **NLP & RAG Pipeline (LangChain)**: `SafetyRAGPipeline` indexing industrial compliance SOPs (`API 570`, `ASME Sec VIII`, `OSHA 1910.119`) into LangChain `Document` chunks with TF-IDF cosine retrieval and source citations (`src/rag/`).
- **AI Agents (SmolAgents)**: `IndustrialInspectionCrew` coordinating Vision Analyst, VLM Reasoning, Compliance RAG (`ToolCallingAgent` + `@tool`), and Safety Report synthesis (`src/agents/`).
- **Production Serving & DevOps**: FastAPI REST service (`api/main.py`), Docker & Docker Compose (`Dockerfile`, `docker-compose.yml`), GitHub Actions CI (`.github/workflows/ci.yml`), and `pytest` suite (`tests/`).

## Quickstart (Linux / macOS / Windows)

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. (Optional) Train the PyTorch defect classifier on synthetic industrial data
python -m src.vision.train --epochs 5 --samples-per-class 40

# 3. Run the end-to-end multi-agent inspection demo
python -m scripts.run_demo --defect corrosion --asset-id REFINERY-PIPE-402

# 4. Start the FastAPI server
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 5. Run unit & integration tests
pytest -v
```

## Docker Deployment

```bash
docker compose up --build
curl http://localhost:8000/health
```

## API Endpoints

- `GET /health` — Container liveness/readiness probe
- `POST /inspect` — Multipart image upload + `asset_id` -> returns full JSON inspection report & work-order priority
- `POST /rag/query` — Query indexed industrial safety SOPs with citations

---

## Resume Bullet Points (Tailored for Detect Technologies — AI Software Engineer 1)

Copy and adapt these bullets for your resume:

- **IndusGuard-AI | Multi-Modal Industrial Asset Inspection & Safety Copilot** *(Python, PyTorch, LangChain, SmolAgents, Qwen2-VL, FastAPI, Docker)*
  - Built an end-to-end **PyTorch (ResNet-18)** industrial defect classifier detecting 5 asset failure modes (*corrosion, cracks, oil leaks, thermal hotspots, normal*) with spatial saliency bounding-box localization and automated training/evaluation pipelines.
  - Integrated a **Vision-Language Model (Qwen2-VL)** reasoning layer with a **LangChain RAG pipeline** over API 570, ASME Sec VIII, and OSHA 1910.119 safety SOPs to generate grounded NDT recommendations and cited remediation protocols.
  - Orchestrated a **SmolAgents** multi-agent workflow (`ToolCallingAgent` + custom `@tool` wrappers) to synthesize risk-scored (0–100) maintenance work orders (`P1–P4`), served via **FastAPI** and containerized with **Docker** and **GitHub Actions CI**.
