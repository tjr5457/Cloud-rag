import logging
from typing import Any, Callable, Dict, Literal

from app.agent.prompts import (
    DIRECT_ANSWER_PROMPT,
    GENERATE_FROM_KB_PROMPT,
    GENERATE_FROM_WEB_PROMPT,
    INSUFFICIENT_EVIDENCE_ANSWER,
    KB_GRADER_PROMPT,
    REWRITE_QUERY_PROMPT,
    ROUTER_PROMPT,
    WEB_GRADER_PROMPT,
)
from app.agent.state import AgentState, EvidenceGrade, RouteDecision
from app.services.web_search import WebSearchService

logger = logging.getLogger(__name__)


def build_nodes(
    llm: Any,
    retriever_factory: Callable[[str | None], Any],
    web_search_service: WebSearchService,
    max_retries: int = 1,
) -> Dict[str, Any]:
    """Create LangGraph node callables and conditional edge functions."""
    router_llm = llm.with_structured_output(RouteDecision, method="json_mode")
    kb_grader_llm = llm.with_structured_output(EvidenceGrade, method="json_mode")
    web_grader_llm = llm.with_structured_output(EvidenceGrade, method="json_mode")

    def route_question(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        decision = router_llm.invoke(ROUTER_PROMPT.format(question=question))
        logger.info("[Router] route=%s", decision.route)
        return {
            "current_query": question,
            "source_used": decision.route,
            "trace": [
                {
                    "node": "route_question",
                    "status": "completed",
                    "detail": f"Routed question to '{decision.route}'",
                    "metadata": {"route": decision.route},
                }
            ],
        }

    def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
        if state["source_used"] == "kb":
            return "retrieve_kb"
        return "direct_answer"

    def retrieve_kb(state: AgentState) -> Dict[str, Any]:
        query = state["current_query"]
        namespace = state.get("namespace") or None
        retriever = retriever_factory(namespace)
        docs = retriever.invoke(query)
        logger.info("[KB Retriever] query=%r retrieved=%d", query, len(docs))
        return {
            "kb_docs": docs,
            "trace": [
                {
                    "node": "retrieve_kb",
                    "status": "completed",
                    "detail": f"Retrieved {len(docs)} chunk(s) for query: {query}",
                    "metadata": {"query": query, "doc_count": len(docs)},
                }
            ],
        }

    def grade_kb_evidence(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        kb_docs = state.get("kb_docs", [])

        if not kb_docs:
            grade_value = "weak"
        else:
            context = "\n\n".join(
                f"Source: {doc.metadata.get('source')}\n{doc.page_content}"
                for doc in kb_docs
            )
            grade = kb_grader_llm.invoke(
                KB_GRADER_PROMPT.format(question=question, context=context)
            )
            grade_value = grade.grade

        logger.info("[KB Grader] grade=%s", grade_value)
        return {
            "kb_grade": grade_value,
            "trace": [
                {
                    "node": "grade_kb_evidence",
                    "status": "completed",
                    "detail": f"Private KB evidence graded as '{grade_value}'",
                    "metadata": {"grade": grade_value},
                }
            ],
        }

    def decide_after_kb_grade(
        state: AgentState,
    ) -> Literal["generate_from_kb", "search_web"]:
        if state["kb_grade"] == "good":
            return "generate_from_kb"
        return "search_web"

    def search_web(state: AgentState) -> Dict[str, Any]:
        query = state["current_query"]
        web_text, citations = web_search_service.search(query)
        citation_dicts = [c.model_dump() for c in citations]
        logger.info("[Tavily Search] query=%r chars=%d", query, len(web_text))
        return {
            "web_results": web_text,
            "web_citations": citation_dicts,
            "source_used": "web",
            "trace": [
                {
                    "node": "search_web",
                    "status": "completed",
                    "detail": f"Fetched {len(citation_dicts)} web result(s) via Tavily",
                    "metadata": {"query": query, "result_count": len(citation_dicts)},
                }
            ],
        }

    def grade_web_evidence(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        web_results = state.get("web_results", "")
        if not web_results.strip():
            grade_value = "weak"
        else:
            grade = web_grader_llm.invoke(
                WEB_GRADER_PROMPT.format(question=question, web_results=web_results)
            )
            grade_value = grade.grade

        logger.info("[Web Grader] grade=%s", grade_value)
        return {
            "web_grade": grade_value,
            "trace": [
                {
                    "node": "grade_web_evidence",
                    "status": "completed",
                    "detail": f"Web search evidence graded as '{grade_value}'",
                    "metadata": {"grade": grade_value},
                }
            ],
        }

    def decide_after_web_grade(
        state: AgentState,
    ) -> Literal["generate_from_web", "rewrite_query", "answer_insufficient"]:
        if state["web_grade"] == "good":
            return "generate_from_web"
        if state["retry_count"] < max_retries:
            return "rewrite_query"
        return "answer_insufficient"

    def rewrite_query(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        retry_count = state["retry_count"] + 1
        rewritten = llm.invoke(
            REWRITE_QUERY_PROMPT.format(question=question)
        ).content.strip()
        logger.info("[Rewriter] retry=%d rewritten=%r", retry_count, rewritten)
        return {
            "current_query": rewritten,
            "retry_count": retry_count,
            "trace": [
                {
                    "node": "rewrite_query",
                    "status": "completed",
                    "detail": f"Rewrote query (retry {retry_count}): {rewritten}",
                    "metadata": {"rewritten_query": rewritten, "retry_count": retry_count},
                }
            ],
        }

    def generate_from_kb(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        context = "\n\n".join(
            f"[KB Source: {doc.metadata.get('source')}]\n{doc.page_content}"
            for doc in state["kb_docs"]
        )
        answer = llm.invoke(
            GENERATE_FROM_KB_PROMPT.format(question=question, context=context)
        ).content
        return {
            "answer": answer,
            "source_used": "private_kb",
            "trace": [
                {
                    "node": "generate_from_kb",
                    "status": "completed",
                    "detail": "Generated grounded answer from Private KB",
                    "metadata": {"source_used": "private_kb"},
                }
            ],
        }

    def generate_from_web(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        web_context = state["web_results"]
        answer = llm.invoke(
            GENERATE_FROM_WEB_PROMPT.format(
                question=question, web_context=web_context
            )
        ).content
        return {
            "answer": answer,
            "source_used": "web_search",
            "trace": [
                {
                    "node": "generate_from_web",
                    "status": "completed",
                    "detail": "Generated grounded answer from Tavily Web Search",
                    "metadata": {"source_used": "web_search"},
                }
            ],
        }

    def direct_answer(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        answer = llm.invoke(
            DIRECT_ANSWER_PROMPT.format(question=question)
        ).content
        return {
            "answer": answer,
            "source_used": "direct",
            "trace": [
                {
                    "node": "direct_answer",
                    "status": "completed",
                    "detail": "Generated direct conversational response",
                    "metadata": {"source_used": "direct"},
                }
            ],
        }

    def answer_insufficient(state: AgentState) -> Dict[str, Any]:
        return {
            "answer": INSUFFICIENT_EVIDENCE_ANSWER,
            "source_used": "insufficient_evidence",
            "trace": [
                {
                    "node": "answer_insufficient",
                    "status": "completed",
                    "detail": "Returned insufficient evidence fallback after retry limit",
                    "metadata": {"source_used": "insufficient_evidence"},
                }
            ],
        }

    return {
        "route_question": route_question,
        "route_after_router": route_after_router,
        "retrieve_kb": retrieve_kb,
        "grade_kb_evidence": grade_kb_evidence,
        "decide_after_kb_grade": decide_after_kb_grade,
        "search_web": search_web,
        "grade_web_evidence": grade_web_evidence,
        "decide_after_web_grade": decide_after_web_grade,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "answer_insufficient": answer_insufficient,
    }
