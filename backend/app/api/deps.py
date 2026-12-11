from functools import lru_cache

from fastapi import Depends

from app.agent.graph import AgenticRAGService
from app.core.config import Settings, get_settings
from app.services.ingestion import IngestionService
from app.services.vectorstore import VectorStoreService


@lru_cache
def _get_vectorstore_service() -> VectorStoreService:
    return VectorStoreService(settings=get_settings())


@lru_cache
def _get_agent_service() -> AgenticRAGService:
    return AgenticRAGService(
        settings=get_settings(),
        vectorstore_service=_get_vectorstore_service(),
    )


@lru_cache
def _get_ingestion_service() -> IngestionService:
    return IngestionService(
        vectorstore_service=_get_vectorstore_service(),
        settings=get_settings(),
    )


def get_app_settings() -> Settings:
    return get_settings()


def get_vectorstore_service() -> VectorStoreService:
    return _get_vectorstore_service()


def get_agent_service() -> AgenticRAGService:
    return _get_agent_service()


def get_ingestion_service() -> IngestionService:
    return _get_ingestion_service()
