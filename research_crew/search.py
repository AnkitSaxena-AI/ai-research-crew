"""Web-search tool for the Researcher agent.

Backends (selected by `CrewConfig.search_backend`):
  * "duckduckgo" (default) — keyless via the `ddgs` package. Runs with ONLY a Groq key.
  * "tavily"               — LLM-optimized results; needs a free TAVILY_API_KEY.
  * "none"                 — disabled (returns []).

A search callable has the signature: search(query: str, k: int) -> list[dict]
where each dict is {"title", "url", "snippet"}. All backends degrade gracefully
(network error -> empty list) so the crew never crashes on a flaky lookup.
Tests inject their own stub callable; no network is touched offline.
"""
from __future__ import annotations

from typing import Callable, Dict, List

SearchFn = Callable[[str, int], List[Dict[str, str]]]


def make_search(config) -> SearchFn:
    backend = (config.search_backend or "duckduckgo").lower()
    if backend == "none":
        return lambda query, k=3: []
    if backend == "tavily" and config.tavily_api_key:
        return _tavily(config.tavily_api_key)
    return _duckduckgo()


def _duckduckgo() -> SearchFn:
    def search(query: str, k: int = 3) -> List[Dict[str, str]]:
        try:
            try:
                from ddgs import DDGS          # current package name
            except Exception:
                from duckduckgo_search import DDGS  # legacy name
            out: List[Dict[str, str]] = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=k):
                    out.append(
                        {
                            "title": (r.get("title") or "").strip(),
                            "url": (r.get("href") or r.get("url") or "").strip(),
                            "snippet": (r.get("body") or r.get("snippet") or "").strip(),
                        }
                    )
            return out
        except Exception:
            return []  # offline / rate-limited -> degrade quietly

    return search


def _tavily(api_key: str) -> SearchFn:
    def search(query: str, k: int = 3) -> List[Dict[str, str]]:
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=api_key)
            resp = client.search(query=query, max_results=k)
            return [
                {
                    "title": (r.get("title") or "").strip(),
                    "url": (r.get("url") or "").strip(),
                    "snippet": (r.get("content") or "").strip(),
                }
                for r in resp.get("results", [])
            ]
        except Exception:
            return []

    return search
