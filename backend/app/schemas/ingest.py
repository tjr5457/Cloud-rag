from typing import Dict, Optional
from pydantic import BaseModel, Field, HttpUrl


class IngestUrlRequest(BaseModel):
    """Ingest a web document URL into the Pinecone private knowledge base."""

    url: HttpUrl = Field(..., description="Web page URL to scrape, chunk, and index")
    namespace: Optional[str] = Field(
        default=None,
        description="Target Pinecone namespace (defaults to configured PINECONE_NAMESPACE)",
    )


class IngestTextRequest(BaseModel):
    """Ingest raw text or markdown into the Pinecone private knowledge base."""

    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=10, max_length=200000)
    source: str = Field(default="manual-upload", max_length=300)
    namespace: Optional[str] = Field(default=None)


class IngestResponse(BaseModel):
    """Ingestion summary response."""

    status: str = "success"
    index_name: str
    namespace: str
    source: str
    documents_loaded: int
    chunks_indexed: int


class NamespaceStats(BaseModel):
    vector_count: int = 0


class KBStatsResponse(BaseModel):
    """Pinecone index and namespace statistics."""

    index_name: str
    default_namespace: str
    dimension: int
    total_vector_count: int
    namespaces: Dict[str, NamespaceStats] = Field(default_factory=dict)
