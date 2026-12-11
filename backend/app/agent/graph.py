from typing import Any, Callable, Dict, Iterator, List, Optional

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import build_nodes
from app.agent.state import AgentState
from app.core.config import Settings, get_settings
from app.schemas.chat import ChatResponse, SourceCitation, TraceStep
from app.schemas.health import GraphEdgeInfo, GraphNodeInfo, GraphTopologyResponse
from app.services.llm import get_llm
from app.services.vectorstore import VectorStoreService
from app.services.web_search import WebSearchService


GRAPH_TOPOLOGY = GraphTopologyResponse(
    nodes=[
        GraphNodeInfo(id="route_question", label="Route Question", description="Classifies query as kb or direct"),
        GraphNodeInfo(id="retrieve_kb", label="Retrieve KB", description="Fetches top-k chunks from Pinecone"),
        GraphNodeInfo(id="grade_kb_evidence", label="Grade KB", description="Evaluates if KB evidence is good or weak"),
        GraphNodeInfo(id="search_web", label="Web Search", description="Runs Tavily web search fallback"),
        GraphNodeInfo(id="grade_web_evidence", label="Grade Web", description="Evaluates if web evidence is good or weak"),
        GraphNodeInfo(id="rewrite_query", label="Rewrite Query", description="Refines query before retrying retrieval"),
        GraphNodeInfo(id="generate_from_kb", label="Generate (KB)", description="Synthesizes grounded answer from Private KB"),
        GraphNodeInfo(id="generate_from_web", label="Generate (Web)", description="Synthesizes grounded answer from Web Search"),
        GraphNodeInfo(id="direct_answer", label="Direct Answer", description="Handles casual chat without retrieval"),
        GraphNodeInfo(id="answer_insufficient", label="Insufficient Evidence", description="Safe fallback when evidence stays weak"),
    ],
    edges=[
        GraphEdgeInfo(source="__start__", target="route_question"),
        GraphEdgeInfo(source="route_question", target="retrieve_kb", condition="kb"),
        GraphEdgeInfo(source="route_question", target="direct_answer", condition="direct"),
        GraphEdgeInfo(source="retrieve_kb", target="grade_kb_evidence"),
        GraphEdgeInfo(source="grade_kb_evidence", target="generate_from_kb", condition="good"),
        GraphEdgeInfo(source="grade_kb_evidence", target="search_web", condition="weak"),
        GraphEdgeInfo(source="search_web", target="grade_web_evidence"),
        GraphEdgeInfo(source="grade_web_evidence", target="generate_from_web", condition="good"),
        GraphEdgeInfo(source="grade_web_evidence", target="rewrite_query", condition="weak & retry < max"),
        GraphEdgeInfo(source="grade_web_evidence", target="answer_insufficient", condition="weak & max retries"),
        GraphEdgeInfo(source="rewrite_query", target="retrieve_kb"),
        GraphEdgeInfo(source="generate_from_kb", target="__end__"),
        GraphEdgeInfo(source="generate_from_web", target="__end__"),
        GraphEdgeInfo(source="direct_answer", target="__end__"),
        GraphEdgeInfo(source="answer_insufficient", target="__end__"),
    ],
)


def compile_agentic_rag_graph(
    llm: Any,
    retriever_factory: Callable[[Optional[str]], Any],
    web_search_service: WebSearchService,
    max_retries: int = 1,
):
    """Build and compile the LangGraph StateGraph for Agentic RAG."""
    nodes = build_nodes(
        llm=llm,
        retriever_factory=retriever_factory,
        web_search_service=web_search_service,
        max_retries=max_retries,
    )

    workflow = StateGraph(AgentState)

    workflow.add_node("route_question", nodes["route_question"])
    workflow.add_node("retrieve_kb", nodes["retrieve_kb"])
    workflow.add_node("grade_kb_evidence", nodes["grade_kb_evidence"])
    workflow.add_node("search_web", nodes["search_web"])
    workflow.add_node("grade_web_evidence", nodes["grade_web_evidence"])
    workflow.add_node("rewrite_query", nodes["rewrite_query"])
    workflow.add_node("generate_from_kb", nodes["generate_from_kb"])
    workflow.add_node("generate_from_web", nodes["generate_from_web"])
    workflow.add_node("direct_answer", nodes["direct_answer"])
    workflow.add_node("answer_insufficient", nodes["answer_insufficient"])

    workflow.add_edge(START, "route_question")
    workflow.add_conditional_edges(
        "route_question",
        nodes["route_after_router"],
        {
            "retrieve_kb": "retrieve_kb",
            "direct_answer": "direct_answer",
        },
    )
    workflow.add_edge("retrieve_kb", "grade_kb_evidence")
    workflow.add_conditional_edges(
        "grade_kb_evidence",
        nodes["decide_after_kb_grade"],
        {
            "generate_from_kb": "generate_from_kb",
            "search_web": "search_web",
        },
    )
    workflow.add_edge("search_web", "grade_web_evidence")
    workflow.add_conditional_edges(
        "grade_web_evidence",
        nodes["decide_after_web_grade"],
        {
            "generate_from_web": "generate_from_web",
            "rewrite_query": "rewrite_query",
            "answer_insufficient": "answer_insufficient",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve_kb")
    workflow.add_edge("generate_from_kb", END)
    workflow.add_edge("generate_from_web", END)
    workflow.add_edge("direct_answer", END)
    workflow.add_edge("answer_insufficient", END)

    return workflow.compile()


class AgenticRAGService:
    """High-level service executing the compiled LangGraph workflow."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Any = None,
        vectorstore_service: Optional[VectorStoreService] = None,
        web_search_service: Optional[WebSearchService] = None,
        retriever_factory: Optional[Callable[[Optional[str]], Any]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._llm = llm
        self.vectorstore_service = vectorstore_service or VectorStoreService(self.settings)
        self.web_search_service = web_search_service or WebSearchService(self.settings)
        self._retriever_factory = retriever_factory
        self._compiled_graph = None

    def _get_compiled_graph(self):
        if self._compiled_graph is None:
            llm = self._llm or get_llm()
            retriever_factory = self._retriever_factory or (
                lambda ns: self.vectorstore_service.get_retriever(namespace=ns)
            )
            self._compiled_graph = compile_agentic_rag_graph(
                llm=llm,
                retriever_factory=retriever_factory,
                web_search_service=self.web_search_service,
                max_retries=self.settings.max_retries,
            )
        return self._compiled_graph

    @staticmethod
    def _initial_state(question: str, namespace: Optional[str] = None) -> AgentState:
        return {
            "question": question,
            "current_query": question,
            "namespace": namespace or "",
            "kb_docs": [],
            "web_results": "",
            "web_citations": [],
            "kb_grade": "",
            "web_grade": "",
            "answer": "",
            "source_used": "",
            "retry_count": 0,
            "trace": [],
        }

    @staticmethod
    def _build_response(result: Dict[str, Any]) -> ChatResponse:
        source_used = result.get("source_used", "")
        citations: List[SourceCitation] = []

        if source_used == "private_kb":
            for doc in result.get("kb_docs", []):
                src = str(doc.metadata.get("source", "Private KB"))
                title = doc.metadata.get("title") or src
                citations.append(
                    SourceCitation(
                        source_type="private_kb",
                        title=str(title),
                        url=src if src.startswith("http") else None,
                        snippet=doc.page_content[:320],
                    )
                )
        elif source_used == "web_search":
            for item in result.get("web_citations", []):
                citations.append(SourceCitation(**item))

        trace = [TraceStep(**step) for step in result.get("trace", [])]

        return ChatResponse(
            question=result["question"],
            current_query=result["current_query"],
            answer=result["answer"],
            source_used=source_used,
            kb_grade=result.get("kb_grade", ""),
            web_grade=result.get("web_grade", ""),
            retry_count=result.get("retry_count", 0),
            citations=citations,
            trace=trace,
        )

    def run(self, question: str, namespace: Optional[str] = None) -> ChatResponse:
        """Run the Agentic RAG workflow synchronously and return ChatResponse."""
        graph = self._get_compiled_graph()
        result = graph.invoke(self._initial_state(question, namespace))
        return self._build_response(result)

    def stream(self, question: str, namespace: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        """Stream node-level trace updates followed by the final ChatResponse."""
        graph = self._get_compiled_graph()
        final_state: Dict[str, Any] = dict(self._initial_state(question, namespace))

        for chunk in graph.stream(final_state, stream_mode="updates"):
            for node_name, update in chunk.items():
                for key, value in update.items():
                    if key == "trace":
                        final_state["trace"] = final_state.get("trace", []) + value
                    else:
                        final_state[key] = value
                yield {
                    "event": "node_update",
                    "data": {
                        "node": node_name,
                        "trace_steps": update.get("trace", []),
                    },
                }

        response = self._build_response(final_state)
        yield {
            "event": "final",
            "data": response.model_dump(),
        }

    def get_topology(self) -> GraphTopologyResponse:
        """Return static graph topology plus optional mermaid diagram."""
        mermaid_text: Optional[str] = None
        try:
            if self._llm is not None or self.settings.groq_api_key:
                graph = self._get_compiled_graph()
                mermaid_text = graph.get_graph().draw_mermaid()
        except Exception:
            mermaid_text = None

        return GraphTopologyResponse(
            nodes=GRAPH_TOPOLOGY.nodes,
            edges=GRAPH_TOPOLOGY.edges,
            mermaid=mermaid_text,
        )
