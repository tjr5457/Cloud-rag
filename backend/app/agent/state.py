import operator
from typing import Annotated, Any, Dict, List, Literal
from typing_extensions import TypedDict

from langchain_core.documents import Document
from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Structured routing decision from the router node."""

    route: Literal["kb", "direct"] = Field(
        description="Use kb for technical/knowledge-base questions; direct for greetings/simple chat."
    )


class EvidenceGrade(BaseModel):
    """Structured evidence quality grade."""

    grade: Literal["good", "weak"] = Field(
        description="good means evidence can answer the question; weak means not enough evidence."
    )


class AgentState(TypedDict):
    """Shared state passed through the LangGraph Agentic RAG workflow."""

    question: str
    current_query: str
    namespace: str
    kb_docs: List[Document]
    web_results: str
    web_citations: List[Dict[str, Any]]
    kb_grade: str
    web_grade: str
    answer: str
    source_used: str
    retry_count: int
    trace: Annotated[List[Dict[str, Any]], operator.add]
