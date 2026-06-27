"""Offline test suite for the AI Research Crew.

Proves the *real* compiled LangGraph crew works end-to-end with NO API key and NO
network: a deterministic StubLLM stands in for Groq/Gemini and a StubSearch stands
in for DuckDuckGo. The StubLLM deliberately wraps its JSON in prose / code-fences /
trailing commas to exercise the tolerant parser (the GenAI-playbook 'malformed-first'
trick). Run: `pytest -q`.
"""
from __future__ import annotations

import re

from research_crew import CrewConfig, ResearchCrew
from research_crew.parsing import extract_json, parse_str_list


# --------------------------------------------------------------------------- #
#  Stubs
# --------------------------------------------------------------------------- #
class StubLLM:
    """Role-aware fake LLM. `mode` scripts the critic's behaviour."""

    def __init__(self, mode: str = "writing_then_approve") -> None:
        self.mode = mode
        self.calls = {"planner": 0, "researcher": 0, "analyst": 0, "writer": 0, "critic": 0}

    def complete(self, system: str, user: str) -> str:
        s = system.upper()
        if "PLANNER" in s:
            self.calls["planner"] += 1
            # fenced + trailing comma -> must survive tolerant parsing
            return '```json\n["What is X?", "How does X work?", "What are the risks of X?",]\n```'
        if "RESEARCHER" in s:
            self.calls["researcher"] += 1
            return "Research notes: finding A is supported [S1]; finding B is contested [S2]."
        if "ANALYST" in s:
            self.calls["analyst"] += 1
            return "Theme 1 is well supported [S1]. There is tension on point B [S2]. Gap: long-term data."
        if "WRITER" in s:
            self.calls["writer"] += 1
            extra = "\n\n## Risks & Limitations\nCaveats remain [S2]." if self.calls["writer"] > 1 else ""
            return (f"# X: Research Brief\n\n## Executive Summary\nKey point citing [S1].\n\n"
                    f"## Details\nMore detail [S2].{extra}")
        if "CRITIC" in s:
            self.calls["critic"] += 1
            return self._critic()
        return "OK"

    def _critic(self) -> str:
        n = self.calls["critic"]
        if self.mode == "always_revise":
            return '{"verdict":"revise","target":"writing","feedback":"keep improving"}'
        if self.mode == "research_then_approve":
            if n == 1:
                return 'Here: {"verdict":"revise","target":"research","feedback":"need data on Y",}'
            return '{"verdict":"approve","target":"writing","feedback":"solid"}'
        # default: writing_then_approve (malformed-first)
        if n == 1:
            return 'My take: ```json\n{"verdict":"revise","target":"writing","feedback":"tighten summary",}\n```'
        return '{"verdict":"approve","target":"writing","feedback":"good to go"}'


class StubSearch:
    def __init__(self) -> None:
        self.queries = []

    def __call__(self, query: str, k: int = 3):
        self.queries.append(query)
        h = abs(hash(query)) % 1000
        results = [
            {"title": f"Result A — {query[:24]}", "url": f"https://example.com/{h}/a",
             "snippet": f"Evidence A about {query[:40]}."},
            {"title": f"Result B — {query[:24]}", "url": f"https://example.com/{h}/b",
             "snippet": f"Evidence B about {query[:40]}."},
        ]
        return results[:k]


def _cfg(**kw):
    base = dict(max_revisions=2, results_per_query=2, max_subquestions=3)
    base.update(kw)
    return CrewConfig(**base)


def _roles(state):
    return [s["role"] for s in state["transcript"]]


# --------------------------------------------------------------------------- #
#  Parsing
# --------------------------------------------------------------------------- #
def test_extract_json_handles_fences_and_trailing_commas():
    assert extract_json('```json\n{"a":1,}\n```') == {"a": 1}
    assert extract_json('noise {"verdict":"approve"} tail') == {"verdict": "approve"}
    assert extract_json("not json at all") is None


def test_parse_str_list_fallbacks_to_bullets():
    assert parse_str_list('["a?","b?"]') == ["a?", "b?"]
    out = parse_str_list("1. First question here?\n2. Second question here?")
    assert len(out) == 2 and out[0].endswith("?")


# --------------------------------------------------------------------------- #
#  Full crew (LLM path, via stub)
# --------------------------------------------------------------------------- #
def test_crew_runs_all_roles_and_self_corrects():
    llm = StubLLM(mode="writing_then_approve")
    crew = ResearchCrew(_cfg(), llm=llm, search=StubSearch())
    out = crew.run("Test Topic")

    # every role participated, planner first, crew assembles last
    roles = _roles(out)
    for role in ("Planner", "Researcher", "Analyst", "Writer", "Critic"):
        assert role in roles, f"{role} never ran"
    assert roles[0] == "Planner" and roles[-1] == "Crew"

    # critic forced exactly one writing revision, then approved
    assert out["revision"] == 1
    assert llm.calls["writer"] == 2          # original + 1 revision
    assert out["approved"] is True

    # final brief is cited and carries a Sources section
    assert "## Sources" in out["final_brief"]
    assert "[S1]" in out["final_brief"]
    assert out["sources_used"], "no sources attached"


def test_revision_loop_is_bounded_by_max_revisions():
    llm = StubLLM(mode="always_revise")   # critic never satisfied
    crew = ResearchCrew(_cfg(max_revisions=2), llm=llm, search=StubSearch())
    out = crew.run("Endless Topic")
    assert out["revision"] == 2            # capped, did NOT spin forever
    assert out["final_brief"], "crew failed to finalize at the cap"
    assert _roles(out)[-1] == "Crew"


def test_critic_can_route_back_to_researcher():
    llm = StubLLM(mode="research_then_approve")
    search = StubSearch()
    crew = ResearchCrew(_cfg(), llm=llm, search=search)
    out = crew.run("Routing Topic")
    assert llm.calls["researcher"] == 2                       # re-researched on critic feedback
    assert len(out["sources"]) > 4                            # extra evidence gathered across 2 rounds
    assert any(s["query"] == "need data on Y" for s in out["sources"])  # searched the critic's ask


# --------------------------------------------------------------------------- #
#  Heuristic path (NO LLM at all)
# --------------------------------------------------------------------------- #
def test_heuristic_mode_runs_with_no_llm():
    search = StubSearch()
    crew = ResearchCrew(_cfg(), llm=None, search=search)     # demo mode
    assert crew.uses_llm is False
    out = crew.run("No Key Topic")
    roles = _roles(out)
    for role in ("Planner", "Researcher", "Analyst", "Writer", "Critic"):
        assert role in roles
    assert out["revision"] == 1                              # one demo revision
    assert "Risks & Limitations" in out["final_brief"]
    assert re.search(r"\[S\d+\]", out["final_brief"])        # cited
    assert search.queries, "heuristic mode still uses the real search tool"


def test_none_search_backend_returns_empty():
    from research_crew.search import make_search
    s = make_search(CrewConfig(search_backend="none"))
    assert s("anything", 3) == []


def test_zero_sources_is_honest_and_strips_fabricated_citations():
    # search returns nothing (simulates DuckDuckGo blocked on a cloud server)
    crew = ResearchCrew(_cfg(), llm=StubLLM("writing_then_approve"), search=lambda q, k=3: [])
    out = crew.run("Topic With No Sources")
    assert out["grounded"] is False
    assert out["sources_used"] == []
    # the StubLLM writer emits [S1]/[S2]; with no real sources they MUST be stripped
    assert "[S1]" not in out["final_brief"] and "[S2]" not in out["final_brief"]
    assert "Ungrounded" in out["final_brief"]          # honest disclaimer present


def test_grounded_run_keeps_citations_and_sources():
    crew = ResearchCrew(_cfg(), llm=StubLLM("writing_then_approve"), search=StubSearch())
    out = crew.run("Grounded Topic")
    assert out["grounded"] is True
    assert "## Sources" in out["final_brief"] and "[S1]" in out["final_brief"]
