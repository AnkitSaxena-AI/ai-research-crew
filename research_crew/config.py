"""Configuration for the AI Research Crew.

Three execution paths share this config:
  * provider="groq"|"gemini" with an api_key -> real multi-agent LLM reasoning
  * provider="heuristic" (or no key)         -> no-LLM demo mode (still uses real search)
  * an injected stub LLM (tests)             -> exercises the real LLM code path, offline
"""
from __future__ import annotations

from dataclasses import dataclass
import os

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash"


@dataclass
class CrewConfig:
    # --- LLM ---
    provider: str = "groq"            # "groq" | "gemini" | "heuristic"
    model: str = ""                   # blank -> resolved per provider
    api_key: str = ""
    temperature: float = 0.3
    request_timeout: int = 60

    # --- Search ---
    search_backend: str = "duckduckgo"  # "duckduckgo" | "tavily" | "none"
    tavily_api_key: str = ""

    # --- Crew behaviour ---
    max_subquestions: int = 4
    results_per_query: int = 3
    max_revisions: int = 2            # hard cap on critique -> revise loops

    def resolved_model(self) -> str:
        if self.model:
            return self.model
        return DEFAULT_GEMINI_MODEL if self.provider == "gemini" else DEFAULT_GROQ_MODEL

    def has_llm(self) -> bool:
        """True when a real LLM should be built (a provider + a key)."""
        return self.provider in ("groq", "gemini") and bool(self.api_key)

    @classmethod
    def from_env(cls) -> "CrewConfig":
        provider = (os.getenv("LLM_PROVIDER", "groq") or "groq").lower()
        groq_key = os.getenv("GROQ_API_KEY", "")
        gemini_key = os.getenv("GOOGLE_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
        api_key = groq_key if provider == "groq" else gemini_key
        return cls(
            provider=provider,
            api_key=api_key,
            search_backend=(os.getenv("SEARCH_BACKEND", "duckduckgo") or "duckduckgo").lower(),
            tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
        )
