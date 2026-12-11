import logging
from typing import Optional

from langchain_community.document_loaders import WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings, get_settings
from app.core.exceptions import IngestionError
from app.schemas.ingest import IngestResponse
from app.services.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)


class IngestionService:
    """Loads web pages or text, splits into chunks, and indexes into Pinecone."""

    def __init__(
        self,
        vectorstore_service: Optional[VectorStoreService] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vectorstore_service = vectorstore_service or VectorStoreService(self.settings)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            add_start_index=True,
        )

    def ingest_url(self, url: str, namespace: Optional[str] = None) -> IngestResponse:
        """Load a web page, chunk its content, and upsert chunks into Pinecone."""
        ns = namespace or self.settings.pinecone_namespace
        logger.info("Ingesting URL '%s' into namespace '%s'", url, ns)
        try:
            loader = WebBaseLoader(
                web_paths=(url,),
                requests_kwargs={
                    "headers": {"User-Agent": "Mozilla/5.0 Agentic-RAG-Production"}
                },
            )
            raw_docs = loader.load()
        except Exception as exc:
            logger.exception("Failed to load URL '%s'", url)
            raise IngestionError(f"Failed to load URL '{url}': {exc}") from exc

        if not raw_docs:
            raise IngestionError(f"No content extracted from URL '{url}'.")

        chunks = self.splitter.split_documents(raw_docs)
        if not chunks:
            raise IngestionError(f"Document splitting produced 0 chunks for '{url}'.")

        count = self.vectorstore_service.upsert_documents(chunks, namespace=ns)
        return IngestResponse(
            index_name=self.settings.pinecone_index_name,
            namespace=ns,
            source=url,
            documents_loaded=len(raw_docs),
            chunks_indexed=count,
        )

    def ingest_text(
        self,
        title: str,
        content: str,
        source: str = "manual-upload",
        namespace: Optional[str] = None,
    ) -> IngestResponse:
        """Split raw text/markdown and upsert chunks into Pinecone."""
        ns = namespace or self.settings.pinecone_namespace
        logger.info("Ingesting manual text '%s' into namespace '%s'", title, ns)
        doc = Document(
            page_content=content,
            metadata={"source": source, "title": title},
        )
        chunks = self.splitter.split_documents([doc])
        if not chunks:
            raise IngestionError("Text splitting produced 0 chunks.")

        count = self.vectorstore_service.upsert_documents(chunks, namespace=ns)
        return IngestResponse(
            index_name=self.settings.pinecone_index_name,
            namespace=ns,
            source=source,
            documents_loaded=1,
            chunks_indexed=count,
        )
