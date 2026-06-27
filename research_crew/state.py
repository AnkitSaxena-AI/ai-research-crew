"""Shared graph state for the crew (a LangGraph TypedDict)."""
from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class CrewState(TypedDict, total=False):
    # input
    topic: str

    # planner
    plan: List[str]                  # researchable sub-questions

    # researcher
    sources: List[Dict[str, str]]    # [{id:"S1", title, url, snippet, query}]
    research_notes: str              # synthesis of the evidence, with [S#] markers

    # analyst
    analysis: str                    # structured findings / themes / tensions / gaps

    # writer
    draft: str                       # markdown brief

    # critic
    critique: Dict[str, Any]         # {verdict, target, feedback}
    revision: int                    # number of completed revise loops
    approved: bool

    # control / output
    max_revisions: int
    results_per_query: int
    max_subquestions: int
    transcript: List[Dict[str, Any]]  # ordered agent-conversation steps
    final_brief: str
    sources_used: List[Dict[str, str]]
    grounded: bool                    # True only if real web sources backed the brief
