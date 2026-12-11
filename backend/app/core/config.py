from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repository root .env (rag/.env) regardless of working directory
_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"
_BACKEND_ENV = Path(__file__).resolve().parents[2] / ".env"
_ENV_FILE = _ROOT_ENV if _ROOT_ENV.exists() else _BACKEND_ENV


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # API Keys
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")

    # Application
    app_name: str = Field(default="Agentic RAG Assistant", alias="APP_NAME")
    app_version: str = "1.0.0"
    app_env: str = Field(default="development", alias="APP_ENV")
    debug: bool = Field(default=False, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
        alias="CORS_ORIGINS",
    )

    # LLM
    groq_model: str = Field(default="openai/gpt-oss-20b", alias="GROQ_MODEL")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")

    # Embeddings & Text Splitting
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    chunk_size: int = Field(default=1000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=100, alias="CHUNK_OVERLAP")

    # Pinecone
    pinecone_index_name: str = Field(
        default="industry-agentic-rag-kb",
        alias="PINECONE_INDEX_NAME",
    )
    pinecone_namespace: str = Field(
        default="langgraph-agentic-rag",
        alias="PINECONE_NAMESPACE",
    )
    pinecone_cloud: str = Field(default="aws", alias="PINECONE_CLOUD")
    pinecone_region: str = Field(default="us-east-1", alias="PINECONE_REGION")
    pinecone_dimension: int = Field(default=384, alias="PINECONE_DIMENSION")
    retriever_top_k: int = Field(default=4, alias="RETRIEVER_TOP_K")

    # Agentic Workflow
    max_retries: int = Field(default=1, alias="MAX_RETRIES")
    tavily_max_results: int = Field(default=5, alias="TAVILY_MAX_RESULTS")
    default_kb_source_url: str = Field(
        default="https://modelcontextprotocol.io/docs/2026-07-28/getting-started/intro",
        alias="DEFAULT_KB_SOURCE_URL",
    )

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def missing_api_keys(self) -> List[str]:
        missing: List[str] = []
        if not self.groq_api_key:
            missing.append("GROQ_API_KEY")
        if not self.tavily_api_key:
            missing.append("TAVILY_API_KEY")
        if not self.pinecone_api_key:
            missing.append("PINECONE_API_KEY")
        return missing


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
