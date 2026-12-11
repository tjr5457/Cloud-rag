from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.agent.graph import AgenticRAGService
from app.api.deps import (
    get_agent_service,
    get_app_settings,
    get_ingestion_service,
    get_vectorstore_service,
)
from app.core.config import Settings
from app.main import create_app
from app.schemas.ingest import IngestResponse, KBStatsResponse, NamespaceStats
from tests.conftest import FakeLLM, FakeRetriever, FakeWebSearchService


class FakeVectorStoreService:
    def get_stats(self) -> KBStatsResponse:
        return KBStatsResponse(
            index_name="industry-agentic-rag-kb",
            default_namespace="langgraph-agentic-rag",
            dimension=384,
            total_vector_count=12,
            namespaces={"langgraph-agentic-rag": NamespaceStats(vector_count=12)},
        )


class FakeIngestionService:
    def ingest_url(self, url: str, namespace=None) -> IngestResponse:
        return IngestResponse(
            index_name="industry-agentic-rag-kb",
            namespace=namespace or "langgraph-agentic-rag",
            source=url,
            documents_loaded=1,
            chunks_indexed=5,
        )

    def ingest_text(self, title: str, content: str, source: str = "manual-upload", namespace=None) -> IngestResponse:
        return IngestResponse(
            index_name="industry-agentic-rag-kb",
            namespace=namespace or "langgraph-agentic-rag",
            source=source,
            documents_loaded=1,
            chunks_indexed=2,
        )


def _create_test_client() -> TestClient:
    settings = Settings(
        GROQ_API_KEY="test-groq",
        TAVILY_API_KEY="test-tavily",
        PINECONE_API_KEY="test-pinecone",
    )
    app = create_app(settings=settings)

    docs = [Document(page_content="MCP intro content", metadata={"source": "mcp-docs"})]
    agent_service = AgenticRAGService(
        settings=settings,
        llm=FakeLLM(route="kb", kb_grade="good", answer_text="Answer from KB."),
        retriever_factory=lambda _ns: FakeRetriever(docs=docs),
        web_search_service=FakeWebSearchService(),  # type: ignore[arg-type]
    )

    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_agent_service] = lambda: agent_service
    app.dependency_overrides[get_vectorstore_service] = lambda: FakeVectorStoreService()
    app.dependency_overrides[get_ingestion_service] = lambda: FakeIngestionService()

    return TestClient(app)


def test_health_and_graph_endpoints():
    client = _create_test_client()

    health_res = client.get("/api/v1/health")
    assert health_res.status_code == 200
    body = health_res.json()
    assert body["status"] == "ok"
    assert body["groq_configured"] is True

    graph_res = client.get("/api/v1/graph")
    assert graph_res.status_code == 200
    assert len(graph_res.json()["nodes"]) == 10


def test_chat_endpoint():
    client = _create_test_client()
    res = client.post("/api/v1/chat", json={"question": "Why does MCP matter?"})
    assert res.status_code == 200
    data = res.json()
    assert data["source_used"] == "private_kb"
    assert data["answer"] == "Answer from KB."
    assert len(data["trace"]) == 4


def test_chat_stream_endpoint():
    client = _create_test_client()
    with client.stream("POST", "/api/v1/chat/stream", json={"question": "Why does MCP matter?"}) as res:
        assert res.status_code == 200
        raw_text = "".join(res.iter_text())

    assert "event: node_update" in raw_text
    assert "event: final" in raw_text
    assert '"source_used": "private_kb"' in raw_text


def test_ingest_and_stats_endpoints():
    client = _create_test_client()

    stats_res = client.get("/api/v1/kb/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["total_vector_count"] == 12

    ingest_res = client.post(
        "/api/v1/ingest/text",
        json={
            "title": "Test Note",
            "content": "This is a test document with sufficient content length.",
            "source": "unit-test",
        },
    )
    assert ingest_res.status_code == 200
    assert ingest_res.json()["chunks_indexed"] == 2
