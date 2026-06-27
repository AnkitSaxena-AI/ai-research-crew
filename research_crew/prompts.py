"""System prompts + user-message builders for each agent role.

Keeping every prompt in one file makes the crew's "personalities" easy to read,
audit and tune. Each role has a focused job and a strict output contract.

Date-awareness + grounding: `_grounding()` is injected into every reasoning step so the
crew (a) knows today's date and (b) is forced to trust retrieved sources over its own
(possibly stale) training knowledge — instead of describing current events as hypothetical.
"""
from __future__ import annotations

from datetime import date
from typing import Dict, List


def today_str() -> str:
    return date.today().strftime("%B %d, %Y")


def _grounding() -> str:
    return (
        f"It is currently {today_str()}. The search results below describe the present. Do NOT "
        "describe events that have already happened (per the sources or today's date) as "
        "hypothetical, future, or merely 'potential'. Your own training knowledge may be out of "
        "date, so when it conflicts with the sources, TRUST THE SOURCES. Never assert a "
        "time-sensitive fact you cannot support from the sources; if unsure, say so."
    )


# --------------------------------------------------------------------------- #
#  PLANNER  — decomposes the topic into researchable sub-questions
# --------------------------------------------------------------------------- #
PLANNER_SYSTEM = (
    "You are the PLANNER on a research crew. Given a topic, break it into a small "
    "set of specific, non-overlapping sub-questions that together give balanced, "
    "well-rounded coverage (background, current state, evidence/data, competing "
    "views, risks/limitations, outlook). Each sub-question must be self-contained "
    "and answerable from web sources.\n"
    "Return ONLY a JSON array of strings — no prose, no commentary."
)


def planner_user(topic: str, n: int) -> str:
    return (
        f"It is currently {today_str()}. Frame the sub-questions about the CURRENT, actual state "
        "of things (not hypotheticals), including the current year where useful.\n\n"
        f"Topic: {topic}\n\nReturn {n} sub-questions as a JSON array of strings."
    )


# --------------------------------------------------------------------------- #
#  RESEARCHER  — synthesises the retrieved evidence into cited notes
# --------------------------------------------------------------------------- #
RESEARCHER_SYSTEM = (
    "You are the RESEARCHER. You are given a topic, the crew's sub-questions, and "
    "numbered search results [S1], [S2], ... (title, url, snippet). Write concise, "
    "factual research notes that synthesise what the sources say, grouped by "
    "sub-question. Cite every claim with the matching [S#] marker(s). Never invent "
    "facts or sources; if the evidence is thin or missing for a sub-question, say so "
    "explicitly. Do not write the final report — just the evidence notes."
)


def researcher_user(topic: str, plan: List[str], sources: List[Dict[str, str]], feedback: str = "") -> str:
    qs = "\n".join(f"{i+1}. {q}" for i, q in enumerate(plan)) or "(none)"
    src = format_sources(sources)
    extra = f"\n\nThe CRITIC asked for deeper evidence on: {feedback}\n" if feedback else ""
    return (
        f"Topic: {topic}\n\nSub-questions:\n{qs}\n\nSearch results:\n{src}{extra}\n\n"
        f"{_grounding()}\n\nWrite the cited research notes now."
    )


# --------------------------------------------------------------------------- #
#  ANALYST  — turns evidence into structured insight
# --------------------------------------------------------------------------- #
ANALYST_SYSTEM = (
    "You are the ANALYST. From the research notes, produce a structured analysis: "
    "the key themes, the strongest supported findings, points of disagreement or "
    "uncertainty, and any notable gaps in the evidence. Be neutral and precise, "
    "preserve the [S#] citations from the notes, and prioritise insight over summary. "
    "Output clear prose or short bullet groups under brief headers."
)


def analyst_user(topic: str, plan: List[str], research_notes: str) -> str:
    qs = "; ".join(plan) if plan else "(none)"
    return (
        f"Topic: {topic}\nSub-questions: {qs}\n\nResearch notes:\n{research_notes}\n\n"
        f"{_grounding()}\n\nWrite the structured analysis now."
    )


# --------------------------------------------------------------------------- #
#  WRITER  — composes the polished, cited brief
# --------------------------------------------------------------------------- #
WRITER_SYSTEM = (
    "You are the WRITER. Turn the analysis into a polished research brief in Markdown "
    "for an informed but non-expert reader. Structure: an H1 title; a 2-3 sentence "
    "Executive Summary; 3-5 themed sections with H2 headers; and a short Conclusion / "
    "Outlook. Keep every [S#] citation attached to its claim. Be clear, balanced and "
    "specific; do NOT describe current or already-happened events as hypothetical; do NOT "
    "add a Sources list (the app appends it). If the CRITIC gave feedback, address it."
)


def writer_user(topic: str, analysis: str, feedback: str = "") -> str:
    fb = f"\n\nCRITIC feedback to address in this revision:\n{feedback}\n" if feedback else ""
    return (
        f"Topic: {topic}\n\nAnalysis:\n{analysis}{fb}\n\n{_grounding()}\n\n"
        "Write the Markdown brief now."
    )


# --------------------------------------------------------------------------- #
#  CRITIC  — quality gate that routes the loop
# --------------------------------------------------------------------------- #
CRITIC_SYSTEM = (
    "You are the CRITIC, the crew's quality gate. Review the DRAFT brief against the "
    "topic and sub-questions for: coverage of every sub-question, factual support and "
    "correct [S#] citations, balance, and clarity. Decide one of:\n"
    '  - approve: the brief is accurate, well-cited and complete.\n'
    '  - revise:  it needs work. Set "target" to "research" if more/better evidence is '
    "needed, or \"writing\" if the evidence is fine but the prose/structure/citations "
    "need fixing.\n"
    'Return ONLY JSON: {"verdict":"approve"|"revise","target":"research"|"writing",'
    '"feedback":"<specific, actionable notes>"}.'
)


def critic_user(topic: str, plan: List[str], draft: str, revision: int, max_revisions: int) -> str:
    qs = "; ".join(plan) if plan else "(none)"
    budget = (
        f"This is revision {revision} of at most {max_revisions}. "
        "Only ask to revise if it materially improves the brief."
    )
    return (
        f"Topic: {topic}\nSub-questions: {qs}\n{budget}\n\nDRAFT:\n{draft}\n\n"
        "Also set verdict=revise if the draft frames a real, already-happened event as "
        "hypothetical, future, or merely 'potential' when the sources or today's date "
        f"({today_str()}) show it has occurred.\n\n"
        "Return your JSON verdict now."
    )


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def format_sources(sources: List[Dict[str, str]]) -> str:
    if not sources:
        return "(no search results were available)"
    lines = []
    for s in sources:
        lines.append(
            f"[{s.get('id','S?')}] {s.get('title','(untitled)')} — {s.get('url','')}\n"
            f"      {s.get('snippet','')}"
        )
    return "\n".join(lines)
