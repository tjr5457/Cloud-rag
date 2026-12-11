from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


SourceType = Literal["private_kb", "web_search", "direct", "insufficient_evidence", ""]


class ChatRequest(BaseModel):
    """User question payload."""

    question: str = Field(..., min_length=1, max_length=4000, description="User question")
    namespace: Optional[str] = Field(
        default=None,
        description="Optional Pinecone namespace override for multi-tenant knowledge bases",
    )


class SourceCitation(BaseModel):
    """Source snippet or URL referenced while generating an answer."""

    source_type: Literal["private_kb", "web_search"]
    title: Optional[str] = None
    url: Optional[str] = None
    snippet: str = ""


class TraceStep(BaseModel):
    """Single node execution step captured during LangGraph traversal."""

    node: str
    status: Literal["completed", "skipped", "failed"] = "completed"
    detail: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """Structured Agentic RAG response."""

    question: str
    current_query: str
    answer: str
    source_used: str
    kb_grade: str = ""
    web_grade: str = ""
    retry_count: int = 0
    citations: List[SourceCitation] = Field(default_factory=list)
    trace: List[TraceStep] = Field(default_factory=list)
