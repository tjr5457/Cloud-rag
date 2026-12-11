from langchain_core.documents import Document

from app.agent.graph import AgenticRAGService
from app.core.config import Settings
from tests.conftest import FakeLLM, FakeRetriever, FakeWebSearchService


def _settings(max_retries: int = 1) -> Settings:
    return Settings(
        GROQ_API_KEY="test-groq",
        TAVILY_API_KEY="test-tavily",
        PINECONE_API_KEY="test-pinecone",
        MAX_RETRIES=max_retries,
    )


def test_direct_route():
    llm = FakeLLM(route="direct", answer_text="Hello! How can I help?")
    service = AgenticRAGService(
        settings=_settings(),
        llm=llm,
        retriever_factory=lambda _ns: FakeRetriever(),
        web_search_service=FakeWebSearchService(),  # type: ignore[arg-type]
    )

    result = service.run("Hi there")

    assert result.source_used == "direct"
    assert result.answer == "Hello! How can I help?"
    assert [step.node for step in result.trace] == ["route_question", "direct_answer"]


def test_private_kb_good_path():
    docs = [
        Document(
            page_content="MCP standardizes how AI applications connect to tools and context.",
            metadata={"source": "https://modelcontextprotocol.io/docs/intro", "title": "MCP Intro"},
        )
    ]
    llm = FakeLLM(route="kb", kb_grade="good", answer_text="Based on Private KB: MCP standardizes tool connections.")
    retriever = FakeRetriever(docs=docs)
    web_service = FakeWebSearchService()

    service = AgenticRAGService(
        settings=_settings(),
        llm=llm,
        retriever_factory=lambda _ns: retriever,
        web_search_service=web_service,  # type: ignore[arg-type]
    )

    result = service.run("Why does MCP matter?")

    assert result.source_used == "private_kb"
    assert result.kb_grade == "good"
    assert len(result.citations) == 1
    assert result.citations[0].source_type == "private_kb"
    assert len(web_service.queries) == 0
    assert [step.node for step in result.trace] == [
        "route_question",
        "retrieve_kb",
        "grade_kb_evidence",
        "generate_from_kb",
    ]


def test_web_search_fallback_path():
    docs = [Document(page_content="Unrelated KB text", metadata={"source": "kb"})]
    llm = FakeLLM(
        route="kb",
        kb_grade="weak",
        web_grade="good",
        answer_text="Based on Web Search: Tavily provides real-time search.",
    )
    retriever = FakeRetriever(docs=docs)
    web_service = FakeWebSearchService()

    service = AgenticRAGService(
        settings=_settings(),
        llm=llm,
        retriever_factory=lambda _ns: retriever,
        web_search_service=web_service,  # type: ignore[arg-type]
    )

    result = service.run("What is Tavily Search?")

    assert result.source_used == "web_search"
    assert result.kb_grade == "weak"
    assert result.web_grade == "good"
    assert len(web_service.queries) == 1
    assert result.citations[0].url == "https://tavily.com"
    assert [step.node for step in result.trace] == [
        "route_question",
        "retrieve_kb",
        "grade_kb_evidence",
        "search_web",
        "grade_web_evidence",
        "generate_from_web",
    ]


def test_rewrite_retry_and_insufficient_evidence():
    llm = FakeLLM(
        route="kb",
        kb_grade="weak",
        web_grade="weak",
        rewritten_query="specific rewritten query",
    )
    retriever = FakeRetriever(docs=[])
    web_service = FakeWebSearchService(web_text="", citations=[])

    service = AgenticRAGService(
        settings=_settings(max_retries=1),
        llm=llm,
        retriever_factory=lambda _ns: retriever,
        web_search_service=web_service,  # type: ignore[arg-type]
    )

    result = service.run("Obscure unknown question")

    assert result.source_used == "insufficient_evidence"
    assert result.retry_count == 1
    assert result.current_query == "specific rewritten query"
    assert retriever.queries == ["Obscure unknown question", "specific rewritten query"]
    assert [step.node for step in result.trace] == [
        "route_question",
        "retrieve_kb",
        "grade_kb_evidence",
        "search_web",
        "grade_web_evidence",
        "rewrite_query",
        "retrieve_kb",
        "grade_kb_evidence",
        "search_web",
        "grade_web_evidence",
        "answer_insufficient",
    ]
