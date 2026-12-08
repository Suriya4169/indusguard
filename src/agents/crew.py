"""Multi-agent Industrial Inspection & Safety Copilot built with SmolAgents."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from PIL import Image

from src.config import settings
from src.rag.pipeline import RAGResponse, SafetyRAGPipeline
from src.vision.model import DefectPrediction, DefectPredictor
from src.vlm.inspector import VLMInspector, VLMObservation

if TYPE_CHECKING:
    from smolagents import ToolCallingAgent


SEVERITY_WEIGHTS = {
    "Low": 20,
    "Medium": 50,
    "High": 80,
    "Critical": 95,
}


@dataclass(frozen=True)
class InspectionReport:
    """Final structured Industrial Asset Inspection & Safety Work-Order Report."""

    asset_id: str
    timestamp_utc: str
    defect_class: str
    confidence: float
    hotspot_region: tuple[int, int, int, int]
    severity: str
    risk_score: int
    work_order_priority: str
    visual_summary: str
    recommended_ndt: str
    compliance_guidance: str
    cited_sops: list[str]
    agent_trace: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        sops = ", ".join(self.cited_sops) if self.cited_sops else "None"
        trace = "\n".join(f"  - {step}" for step in self.agent_trace)
        return (
            f"# Industrial Inspection Report: {self.asset_id}\n"
            f"- **Timestamp (UTC)**: {self.timestamp_utc}\n"
            f"- **Detected Defect**: `{self.defect_class}` (Confidence: {self.confidence:.2%})\n"
            f"- **Hotspot BBox**: `{self.hotspot_region}`\n"
            f"- **Severity / Risk Score**: **{self.severity}** ({self.risk_score}/100) — "
            f"Priority: **{self.work_order_priority}**\n"
            f"- **VLM Visual Summary**: {self.visual_summary}\n"
            f"- **Recommended NDT**: {self.recommended_ndt}\n"
            f"- **Compliance Guidance**: {self.compliance_guidance}\n"
            f"- **Cited SOPs**: {sops}\n"
            f"- **Agent Execution Trace**:\n{trace}\n"
        )


class IndustrialInspectionCrew:
    """Coordinates Vision, VLM, and Compliance RAG agents into a unified inspection pipeline."""

    def __init__(
        self,
        predictor: DefectPredictor | None = None,
        vlm_inspector: VLMInspector | None = None,
        rag_pipeline: SafetyRAGPipeline | None = None,
    ) -> None:
        self.predictor = predictor or DefectPredictor()
        self.vlm_inspector = vlm_inspector or VLMInspector()
        self.rag_pipeline = rag_pipeline or SafetyRAGPipeline()

    def build_smolagent(self, model: Any) -> "ToolCallingAgent":
        """Build a live SmolAgents ToolCallingAgent bound to this crew's tools."""
        from smolagents import ToolCallingAgent, tool

        rag = self.rag_pipeline

        @tool
        def query_safety_sop(defect_type: str, severity: str) -> str:
            """Query industrial safety SOPs (API 570, ASME, OSHA) for a defect and severity.

            Args:
                defect_type: Detected defect class (e.g., corrosion, crack, oil_leak, thermal_hotspot).
                severity: Severity level (Low, Medium, High, Critical).
            """
            res = rag.query(f"{defect_type} {severity} remediation PPE action", top_k=2)
            return res.answer

        return ToolCallingAgent(
            tools=[query_safety_sop],
            model=model,
            max_steps=4,
            name="compliance_safety_agent",
            description="Retrieves industrial safety SOPs and synthesizes remediation guidance.",
        )

    def run_inspection(
        self,
        image: Image.Image,
        asset_id: str = "PIPE-UNIT-01",
        smolagent_model: Any | None = None,
    ) -> InspectionReport:
        """Execute the end-to-end multi-agent inspection workflow on an asset image."""
        trace: list[str] = []

        # Step 1: Vision Analyst Agent (PyTorch CNN)
        cv_pred: DefectPrediction = self.predictor.predict(image)
        trace.append(
            f"[VisionAnalystAgent] Classified '{cv_pred.predicted_class}' "
            f"(conf={cv_pred.confidence:.2f}, bbox={cv_pred.hotspot_region})"
        )

        # Step 2: VLM Reasoning Agent
        vlm_obs: VLMObservation = self.vlm_inspector.inspect(image, cv_pred, asset_id=asset_id)
        trace.append(
            f"[VLMReasoningAgent:{vlm_obs.backend_used}] Severity='{vlm_obs.severity}', "
            f"NDT='{vlm_obs.recommended_ndt}'"
        )

        # Step 3: Compliance RAG Agent (SmolAgents live mode or deterministic RAG tool)
        if smolagent_model is not None:
            agent = self.build_smolagent(smolagent_model)
            guidance = str(
                agent.run(
                    f"Retrieve safety SOP remediation and PPE for defect={cv_pred.predicted_class}, "
                    f"severity={vlm_obs.severity} on asset {asset_id}."
                )
            )
            rag_res = self.rag_pipeline.query(f"{cv_pred.predicted_class} {vlm_obs.severity}", top_k=2)
            trace.append("[ComplianceRAGAgent:smolagents] Synthesized SOP guidance via ToolCallingAgent.")
        else:
            rag_query = f"{cv_pred.predicted_class} {vlm_obs.severity} remediation PPE action"
            rag_res: RAGResponse = self.rag_pipeline.query(rag_query, top_k=2)
            guidance = rag_res.answer
            trace.append(
                f"[ComplianceRAGAgent:local] Retrieved {len(rag_res.clauses)} SOP clauses."
            )

        # Step 4: Safety Report Synthesizer
        base_risk = SEVERITY_WEIGHTS.get(vlm_obs.severity, 50)
        risk_score = min(100, int(round(base_risk * (0.75 + 0.25 * cv_pred.confidence))))
        if cv_pred.predicted_class == "normal":
            risk_score = min(risk_score, 15)

        priority = self._compute_priority(risk_score)
        cited_sops = sorted({f"{c.source} ({c.section})" for c in rag_res.clauses})
        trace.append(
            f"[SafetyReportAgent] Generated work-order priority='{priority}' (risk={risk_score}/100)."
        )

        return InspectionReport(
            asset_id=asset_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            defect_class=cv_pred.predicted_class,
            confidence=cv_pred.confidence,
            hotspot_region=cv_pred.hotspot_region,
            severity=vlm_obs.severity,
            risk_score=risk_score,
            work_order_priority=priority,
            visual_summary=vlm_obs.visual_summary,
            recommended_ndt=vlm_obs.recommended_ndt,
            compliance_guidance=guidance,
            cited_sops=cited_sops,
            agent_trace=trace,
        )

    @staticmethod
    def _compute_priority(risk_score: int) -> str:
        if risk_score >= 85:
            return "P1 - Immediate Shutdown / LOTO"
        if risk_score >= 65:
            return "P2 - Urgent (24h Turnaround)"
        if risk_score >= 40:
            return "P3 - Scheduled Maintenance (7d)"
        return "P4 - Routine Monitoring"
