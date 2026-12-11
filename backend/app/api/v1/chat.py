import json
import logging
from typing import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.agent.graph import AgenticRAGService
from app.api.deps import get_agent_service
from app.core.exceptions import AgentExecutionError, AppError
from app.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["Agentic RAG Chat"])


@router.post("", response_model=ChatResponse)
def ask_question(
    payload: ChatRequest,
    agent_service: AgenticRAGService = Depends(get_agent_service),
) -> ChatResponse:
    """Execute the full LangGraph Agentic RAG workflow and return the final response."""
    try:
        return agent_service.run(
            question=payload.question,
            namespace=payload.namespace,
        )
    except AppError:
        raise
    except Exception as exc:
        logger.exception("Agentic RAG execution failed")
        raise AgentExecutionError(f"Failed to process question: {exc}") from exc


@router.post("/stream")
def stream_question(
    payload: ChatRequest,
    agent_service: AgenticRAGService = Depends(get_agent_service),
) -> StreamingResponse:
    """Stream node execution trace events and final answer over Server-Sent Events (SSE)."""

    def event_generator() -> Iterator[str]:
        try:
            for item in agent_service.stream(
                question=payload.question,
                namespace=payload.namespace,
            ):
                event_name = item["event"]
                data_json = json.dumps(item["data"], default=str)
                yield f"event: {event_name}\ndata: {data_json}\n\n"
        except Exception as exc:
            logger.exception("Streaming Agentic RAG execution failed")
            error_payload = json.dumps({"detail": str(exc)})
            yield f"event: error\ndata: {error_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
