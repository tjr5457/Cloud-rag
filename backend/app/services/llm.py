from functools import lru_cache
from langchain_groq import ChatGroq

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError


@lru_cache
def get_llm(model: str | None = None, temperature: float | None = None) -> ChatGroq:
    """Return a cached ChatGroq LLM instance configured from settings."""
    settings: Settings = get_settings()
    if not settings.groq_api_key:
        raise ConfigurationError("GROQ_API_KEY is not configured.")

    return ChatGroq(
        api_key=settings.groq_api_key,
        model=model or settings.groq_model,
        temperature=settings.llm_temperature if temperature is None else temperature,
    )
