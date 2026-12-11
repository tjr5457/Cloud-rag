from fastapi import APIRouter, Depends

from app.api.deps import get_ingestion_service, get_vectorstore_service
from app.schemas.ingest import (
    IngestResponse,
    IngestTextRequest,
    IngestUrlRequest,
    KBStatsResponse,
)
from app.services.ingestion import IngestionService
from app.services.vectorstore import VectorStoreService

router = APIRouter(tags=["Knowledge Base"])


@router.post("/ingest/url", response_model=IngestResponse)
def ingest_url(
    payload: IngestUrlRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Load, chunk, embed, and upsert a web document into Pinecone."""
    return ingestion_service.ingest_url(
        url=str(payload.url),
        namespace=payload.namespace,
    )


@router.post("/ingest/text", response_model=IngestResponse)
def ingest_text(
    payload: IngestTextRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestResponse:
    """Chunk, embed, and upsert raw text or markdown into Pinecone."""
    return ingestion_service.ingest_text(
        title=payload.title,
        content=payload.content,
        source=payload.source,
        namespace=payload.namespace,
    )


@router.get("/kb/stats", response_model=KBStatsResponse)
def get_kb_stats(
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
) -> KBStatsResponse:
    """Return Pinecone index and namespace vector counts."""
    return vectorstore_service.get_stats()
