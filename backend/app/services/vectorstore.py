import logging
import time
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError, VectorStoreError
from app.schemas.ingest import KBStatsResponse, NamespaceStats
from app.services.embeddings import get_embeddings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Manages Pinecone index lifecycle, upserts, retrieval, and stats."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._client: Optional[Pinecone] = None

    @property
    def client(self) -> Pinecone:
        if self._client is None:
            if not self.settings.pinecone_api_key:
                raise ConfigurationError("PINECONE_API_KEY is not configured.")
            self._client = Pinecone(api_key=self.settings.pinecone_api_key)
        return self._client

    def ensure_index(self) -> str:
        """Create the Pinecone serverless index if it does not exist yet."""
        index_name = self.settings.pinecone_index_name
        try:
            existing = [info["name"] for info in self.client.list_indexes()]
            if index_name not in existing:
                logger.info(
                    "Creating Pinecone index '%s' (dim=%s, cloud=%s, region=%s)",
                    index_name,
                    self.settings.pinecone_dimension,
                    self.settings.pinecone_cloud,
                    self.settings.pinecone_region,
                )
                self.client.create_index(
                    name=index_name,
                    dimension=self.settings.pinecone_dimension,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud=self.settings.pinecone_cloud,
                        region=self.settings.pinecone_region,
                    ),
                )
                while not self.client.describe_index(index_name).status["ready"]:
                    time.sleep(1)
            return index_name
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("Failed to ensure Pinecone index '%s'", index_name)
            raise VectorStoreError(f"Pinecone index error: {exc}") from exc

    def get_vectorstore(self, namespace: Optional[str] = None) -> PineconeVectorStore:
        """Connect to the existing Pinecone index via LangChain PineconeVectorStore."""
        index_name = self.ensure_index()
        ns = namespace or self.settings.pinecone_namespace
        try:
            index = self.client.Index(index_name)
            return PineconeVectorStore(
                index=index,
                embedding=get_embeddings(),
                namespace=ns,
            )
        except Exception as exc:
            raise VectorStoreError(f"Unable to connect to Pinecone vector store: {exc}") from exc

    def get_retriever(
        self,
        namespace: Optional[str] = None,
        k: Optional[int] = None,
    ) -> VectorStoreRetriever:
        """Return a LangChain retriever scoped to a namespace."""
        ns = namespace or self.settings.pinecone_namespace
        top_k = k or self.settings.retriever_top_k
        vectorstore = self.get_vectorstore(namespace=ns)
        return vectorstore.as_retriever(
            search_kwargs={"k": top_k, "namespace": ns}
        )

    def upsert_documents(
        self,
        documents: List[Document],
        namespace: Optional[str] = None,
    ) -> int:
        """Embed and upsert document chunks into Pinecone."""
        if not documents:
            return 0
        ns = namespace or self.settings.pinecone_namespace
        vectorstore = self.get_vectorstore(namespace=ns)
        try:
            vectorstore.add_documents(documents)
            return len(documents)
        except Exception as exc:
            logger.exception("Failed to upsert %d chunks into Pinecone", len(documents))
            raise VectorStoreError(f"Pinecone upsert failed: {exc}") from exc

    def get_stats(self) -> KBStatsResponse:
        """Return vector counts across namespaces in the configured Pinecone index."""
        index_name = self.ensure_index()
        try:
            index = self.client.Index(index_name)
            raw = index.describe_index_stats()
            raw_namespaces = raw.get("namespaces", {}) if isinstance(raw, dict) else getattr(raw, "namespaces", {}) or {}
            namespaces: Dict[str, NamespaceStats] = {}
            for ns_name, ns_data in raw_namespaces.items():
                count = (
                    ns_data.get("vector_count", 0)
                    if isinstance(ns_data, dict)
                    else getattr(ns_data, "vector_count", 0)
                )
                namespaces[ns_name] = NamespaceStats(vector_count=int(count))

            total = (
                raw.get("total_vector_count", 0)
                if isinstance(raw, dict)
                else getattr(raw, "total_vector_count", 0)
            )
            dimension = (
                raw.get("dimension", self.settings.pinecone_dimension)
                if isinstance(raw, dict)
                else getattr(raw, "dimension", self.settings.pinecone_dimension)
            )
            return KBStatsResponse(
                index_name=index_name,
                default_namespace=self.settings.pinecone_namespace,
                dimension=int(dimension),
                total_vector_count=int(total),
                namespaces=namespaces,
            )
        except Exception as exc:
            logger.exception("Failed to describe Pinecone index stats")
            raise VectorStoreError(f"Failed to read Pinecone stats: {exc}") from exc
