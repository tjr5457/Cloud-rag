from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from langchain_core.documents import Document

from app.agent.state import EvidenceGrade, RouteDecision
from app.schemas.chat import SourceCitation


@dataclass
class FakeAIMessage:
    content: str


class FakeStructuredLLM:
    def __init__(self, schema: Any, handler: Callable[[Any, str], Any]) -> None:
        self.schema = schema
        self.handler = handler

    def invoke(self, prompt: str) -> Any:
        return self.handler(self.schema, prompt)


class FakeLLM:
    """Deterministic fake LLM supporting structured output and plain invoke."""

    def __init__(
        self,
        route: str = "kb",
        kb_grade: str = "good",
        web_grade: str = "good",
        rewritten_query: str = "refined search query",
        answer_text: str = "Grounded test answer.",
    ) -> None:
        self.route = route
        self.kb_grade = kb_grade
        self.web_grade = web_grade
        self.rewritten_query = rewritten_query
        self.answer_text = answer_text

    def with_structured_output(self, schema: Any, method: str = "json_mode") -> FakeStructuredLLM:
        def handle(target_schema: Any, prompt: str) -> Any:
            if target_schema is RouteDecision:
                return RouteDecision(route=self.route)  # type: ignore[arg-type]
            if target_schema is EvidenceGrade:
                if "Private KB evidence:" in prompt:
                    return EvidenceGrade(grade=self.kb_grade)  # type: ignore[arg-type]
                return EvidenceGrade(grade=self.web_grade)  # type: ignore[arg-type]
            raise ValueError(f"Unsupported schema: {target_schema}")

        return FakeStructuredLLM(schema, handle)

    def invoke(self, prompt: str) -> FakeAIMessage:
        if "Rewrite the question for better retrieval" in prompt:
            return FakeAIMessage(content=self.rewritten_query)
        return FakeAIMessage(content=self.answer_text)


class FakeRetriever:
    def __init__(self, docs: Optional[List[Document]] = None) -> None:
        self.docs = docs if docs is not None else []
        self.queries: List[str] = []

    def invoke(self, query: str) -> List[Document]:
        self.queries.append(query)
        return self.docs


class FakeWebSearchService:
    def __init__(
        self,
        web_text: str = "Title: Tavily Docs\nURL: https://tavily.com\nContent: Tavily search info.",
        citations: Optional[List[SourceCitation]] = None,
    ) -> None:
        self.web_text = web_text
        self.citations = citations if citations is not None else [
            SourceCitation(
                source_type="web_search",
                title="Tavily Docs",
                url="https://tavily.com",
                snippet="Tavily search info.",
            )
        ]
        self.queries: List[str] = []

    def search(self, query: str):
        self.queries.append(query)
        return self.web_text, self.citations
