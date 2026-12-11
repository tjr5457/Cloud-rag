from functools import lru_cache
import logging

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached HuggingFaceEmbeddings instance (384-dim all-MiniLM-L6-v2)."""
    settings: Settings = get_settings()
    logger.info("Initializing HuggingFace embeddings model: %s", settings.embedding_model)
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
