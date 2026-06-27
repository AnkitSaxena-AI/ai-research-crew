"""High-level entry point: build + run the crew."""
from __future__ import annotations

from typing import Any, Dict, Iterator, Optional

from .config import CrewConfig
from .graph import build_graph
from .llm import make_llm
from .search import make_search

SAMPLE_TOPICS = [
    "The impact of small modular nuclear reactors on the energy transition",
    "How CRISPR gene editing is changing agriculture",
    "Are AI coding assistants making software engineers more productive?",
    "The economics of reusable rockets and the commercial space race",
    "Microplastics and human health: what the evidence shows",
]

_UNSET = object()


class ResearchCrew:
    """Plan -> research -> analyse -> write -> critique (bounded loop) -> cited brief."""

    def __init__(self, config: Optional[CrewConfig] = None, *, llm: Any = _UNSET, search: Any = None) -> None:
        self.config = config or CrewConfig()
        self.llm = make_llm(self.config) if llm is _UNSET else llm
        self.search = search if search is not None else make_search(self.config)
        self.app = build_graph(self.llm, self.search, self.config)
        self.last_state = {}

    # --- initial state ---------------------------------------------------- #
    def _initial(self, topic: str) -> Dict[str, Any]:
        return {
            "topic": topic.strip(),
            "revision": 0,
            "max_revisions": self.config.max_revisions,
            "results_per_query": self.config.results_per_query,
            "max_subquestions": self.config.max_subquestions,
            "transcript": [],
            "sources": [],
        }

    @property
    def uses_llm(self) -> bool:
        return self.llm is not None

    # --- run -------------------------------------------------------------- #
    def run(self, topic: str) -> Dict[str, Any]:
        """Run the whole crew and return the final state."""
        return self.app.invoke(self._initial(topic), {"recursion_limit": 60})

    def stream(self, topic: str) -> Iterator[Dict[str, Any]]:
        """Yield each new transcript step as the crew works (for a live UI)."""
        seen = 0
        last: Dict[str, Any] = {}
        for snapshot in self.app.stream(self._initial(topic), {"recursion_limit": 60}, stream_mode="values"):
            last = snapshot
            transcript = snapshot.get("transcript", [])
            while seen < len(transcript):
                yield transcript[seen]
                seen += 1
        self.last_state = last
        # `stream(values)` yields the state *after* each node; the loop above
        # surfaces every transcript entry exactly once, in order.
