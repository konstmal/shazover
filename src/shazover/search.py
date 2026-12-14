from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from tavily import AsyncTavilyClient

from .config import get_settings

log = logging.getLogger(__name__)

_client: AsyncTavilyClient | None = None


@dataclass
class Hit:
    title: str
    url: str
    content: str


def _client_() -> AsyncTavilyClient:
    global _client
    if _client is None:
        _client = AsyncTavilyClient(api_key=get_settings().tavily_api_key)
    return _client


async def search(query: str, max_results: int = 5) -> list[Hit]:
    """Tavily search with one retry; returns [] on failure (graceful degradation)."""
    for attempt in range(2):
        try:
            r = await _client_().search(query=query, max_results=max_results, search_depth="basic")
            return [Hit(x.get("title", ""), x.get("url", ""), (x.get("content") or "")[:600])
                    for x in r.get("results", [])]
        except Exception as e:
            log.warning("tavily failed (%r, attempt %d): %s", query, attempt + 1, e)
            await asyncio.sleep(1)
    return []


def format_hits(hits: list[Hit]) -> str:
    return "\n".join(f"- {h.title} <{h.url}>: {h.content}" for h in hits) or "(no results)"
