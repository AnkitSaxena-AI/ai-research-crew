"""LLM factory.

The crew talks to the model through one tiny interface:

    class LLMClient:
        def complete(self, system: str, user: str) -> str: ...

* Real providers (Groq default, Gemini fallback) are wrapped by `LangChainLLM`.
* `make_llm()` returns `None` when there is no key / provider="heuristic" — the
  agents then fall back to a no-LLM heuristic synthesis (demo mode).
* Tests inject their own stub implementing `.complete()`; no key, no network.

Imports of provider SDKs are lazy so neither tests nor demo mode need them installed.
"""
from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

from .config import CrewConfig


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str:  # pragma: no cover - interface
        ...


class LangChainLLM:
    """Adapts any LangChain chat model to the `LLMClient` interface."""

    def __init__(self, model) -> None:
        self._model = model

    def complete(self, system: str, user: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        resp = self._model.invoke(
            [SystemMessage(content=system), HumanMessage(content=user)]
        )
        content = getattr(resp, "content", resp)
        if isinstance(content, list):  # some providers return content parts
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return str(content)


def make_llm(config: CrewConfig) -> Optional[LLMClient]:
    """Build a real LLM, or return None for no-LLM heuristic demo mode."""
    if not config.has_llm():
        return None

    if config.provider == "groq":
        from langchain_groq import ChatGroq

        model = ChatGroq(
            model=config.resolved_model(),
            api_key=config.api_key,
            temperature=config.temperature,
            timeout=config.request_timeout,
        )
    elif config.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=config.resolved_model(),
            google_api_key=config.api_key,
            temperature=config.temperature,
        )
    else:  # pragma: no cover - guarded by has_llm()
        return None

    return LangChainLLM(model)
