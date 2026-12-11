import logging
from typing import List, Optional, Tuple

from langchain_tavily import TavilySearch

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError
from app.schemas.chat import SourceCitation

logger = logging.getLogger(__name__)


class WebSearchService:
    """Tavily web search wrapper returning formatted text and structured citations."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._tool: Optional[TavilySearch] = None

    @property
    def tool(self) -> TavilySearch:
        if self._tool is None:
            if not self.settings.tavily_api_key:
                raise ConfigurationError("TAVILY_API_KEY is not configured.")
            self._tool = TavilySearch(
                max_results=self.settings.tavily_max_results,
                topic="general",
                include_answer=True,
                include_raw_content=False,
                tavily_api_key=self.settings.tavily_api_key,
            )
        return self._tool

    def search(self, query: str) -> Tuple[str, List[SourceCitation]]:
        """Run Tavily search and return (formatted_text, citations)."""
        logger.info("Executing Tavily web search for query: %s", query)
        result = self.tool.invoke({"query": query})
        citations: List[SourceCitation] = []

        if isinstance(result, dict):
            answer = result.get("answer", "")
            items = result.get("results", [])
            lines: List[str] = []
            if answer:
                lines.append(f"Tavily answer: {answer}")

            for item in items:
                title = item.get("title", "")
                url = item.get("url", "")
                content = item.get("content", "")
                lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")
                citations.append(
                    SourceCitation(
                        source_type="web_search",
                        title=title or url or "Web Result",
                        url=url or None,
                        snippet=content[:320],
                    )
                )

            web_text = "\n\n".join(lines) if lines else str(result)
            return web_text, citations

        return str(result), citations
