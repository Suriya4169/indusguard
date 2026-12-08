"""LangChain-compatible RAG pipeline over Industrial Safety SOPs (API 570, ASME, OSHA)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import settings


@dataclass(frozen=True)
class RetrievedClause:
    """Single retrieved SOP chunk with similarity score."""

    source: str
    section: str
    score: float
    content: str


@dataclass(frozen=True)
class RAGResponse:
    """Grounded compliance answer with source citations."""

    query: str
    answer: str
    clauses: list[RetrievedClause]


def _chunk_markdown_document(text: str, source_name: str) -> list[Document]:
    """Split markdown SOP documents by section headings into LangChain Documents."""
    sections = re.split(r"(?m)^##\s+", text)
    docs: list[Document] = []
    doc_title = source_name
    for idx, sec in enumerate(sections):
        cleaned = sec.strip()
        if not cleaned:
            continue
        lines = cleaned.splitlines()
        if idx == 0 and cleaned.startswith("# "):
            doc_title = lines[0].lstrip("# ").strip()
            continue
        heading = lines[0].strip() if idx > 0 else "Overview"
        body = "\n".join(lines[1:]).strip() if idx > 0 else cleaned
        if body:
            docs.append(
                Document(
                    page_content=f"{doc_title} | {heading}\n{body}",
                    metadata={"source": source_name, "section": heading, "title": doc_title},
                )
            )
    return docs


class SafetyRAGPipeline:
    """Retrieves and synthesizes industrial remediation protocols from SOP documents."""

    def __init__(self, sop_dir: Path | None = None) -> None:
        self.sop_dir = sop_dir or settings.sop_dir
        self.documents: list[Document] = []
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._doc_matrix = None
        self._load_and_index()

    def _load_and_index(self) -> None:
        if not self.sop_dir.exists():
            return
        for path in sorted(self.sop_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            self.documents.extend(_chunk_markdown_document(text, path.name))

        if self.documents:
            corpus = [doc.page_content for doc in self.documents]
            self._doc_matrix = self._vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedClause]:
        """Return top-k most relevant SOP clauses using TF-IDF cosine similarity."""
        if not self.documents or self._doc_matrix is None:
            return []

        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._doc_matrix).ravel()
        ranked_indices = scores.argsort()[::-1][:top_k]

        results: list[RetrievedClause] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            doc = self.documents[int(idx)]
            results.append(
                RetrievedClause(
                    source=str(doc.metadata.get("source", "unknown")),
                    section=str(doc.metadata.get("section", "General")),
                    score=round(score, 4),
                    content=doc.page_content,
                )
            )
        return results

    def query(self, query: str, top_k: int = 3) -> RAGResponse:
        """Retrieve relevant SOP clauses and synthesize a grounded compliance summary."""
        clauses = self.retrieve(query, top_k=top_k)
        if not clauses:
            return RAGResponse(
                query=query,
                answer="No matching industrial SOP clauses found; escalate to Plant Safety Officer.",
                clauses=[],
            )

        summary_lines = [f"[{c.source} - {c.section}] {c.content.splitlines()[-1]}" for c in clauses]
        answer = " | ".join(summary_lines)
        return RAGResponse(query=query, answer=answer, clauses=clauses)
