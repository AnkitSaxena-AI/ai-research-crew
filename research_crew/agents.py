"""Agent node functions for the crew.

Each node is a pure function `f(state, *, llm, search, cfg) -> dict` returning the
state keys it updates. `graph.py` binds llm/search/cfg with functools.partial.

Two execution modes share this code:
  * llm is an LLMClient  -> real (or stubbed) model reasoning
  * llm is None          -> heuristic, no-LLM synthesis (demo mode; still uses search)

The transcript is accumulated explicitly (each node appends and returns the full list)
so we never depend on a reducer and the agent-conversation is always inspectable.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from . import prompts
from .parsing import extract_json, parse_str_list
from .llm import LLMClient
from .search import SearchFn


# --------------------------------------------------------------------------- #
#  small helpers
# --------------------------------------------------------------------------- #
def _step(role: str, title: str, content: str, **meta: Any) -> Dict[str, Any]:
    return {"role": role, "title": title, "content": content, "meta": meta}


def _push(state: Dict[str, Any], step: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(state.get("transcript", [])) + [step]


def _merge_sources(existing: List[Dict[str, str]], results: List[Dict[str, str]], query: str):
    by_url = {s.get("url"): s for s in existing if s.get("url")}
    out = list(existing)
    added: List[Dict[str, str]] = []
    for r in results:
        url = (r.get("url") or "").strip()
        if url and url in by_url:
            continue
        item = {
            "id": f"S{len(out) + 1}",
            "title": r.get("title", ""),
            "url": url,
            "snippet": r.get("snippet", ""),
            "query": query,
        }
        out.append(item)
        added.append(item)
        if url:
            by_url[url] = item
    return out, added


def _is_revision_for(state: Dict[str, Any], target: str) -> bool:
    c = state.get("critique") or {}
    return c.get("verdict") == "revise" and c.get("target") == target


# --------------------------------------------------------------------------- #
#  PLANNER
# --------------------------------------------------------------------------- #
def plan_step(state, *, llm: Optional[LLMClient], search: SearchFn, cfg) -> Dict[str, Any]:
    topic = state["topic"]
    n = int(state.get("max_subquestions", cfg.max_subquestions))
    plan: List[str] = []
    if llm is not None:
        try:
            text = llm.complete(prompts.PLANNER_SYSTEM, prompts.planner_user(topic, n))
            plan = parse_str_list(text, n)
        except Exception:
            plan = []
    if not plan:
        plan = _heuristic_plan(topic, n)
    step = _step("Planner", f"Decomposed the topic into {len(plan)} sub-questions",
                 "\n".join(f"{i+1}. {q}" for i, q in enumerate(plan)))
    return {"plan": plan, "transcript": _push(state, step)}


def _heuristic_plan(topic: str, n: int) -> List[str]:
    base = [
        f"What is {topic} and why does it matter?",
        f"What is the current state of {topic}?",
        f"What does the evidence or data show about {topic}?",
        f"What are the main challenges, risks or criticisms of {topic}?",
        f"What is the future outlook for {topic}?",
    ]
    return base[:max(1, n)]


# --------------------------------------------------------------------------- #
#  RESEARCHER
# --------------------------------------------------------------------------- #
def research_step(state, *, llm: Optional[LLMClient], search: SearchFn, cfg) -> Dict[str, Any]:
    topic = state["topic"]
    plan: List[str] = state.get("plan", [])
    k = int(state.get("results_per_query", cfg.results_per_query))
    revision = int(state.get("revision", 0)) + (1 if _is_revision_for(state, "research") else 0)

    feedback = ""
    if _is_revision_for(state, "research"):
        feedback = (state.get("critique") or {}).get("feedback", "")
        queries = [feedback] if feedback else plan[:1]
    else:
        queries = plan[: cfg.max_subquestions] or [topic]

    sources = list(state.get("sources", []))
    total_added = 0
    for q in queries:
        results = search(q, k) or []
        sources, added = _merge_sources(sources, results, q)
        total_added += len(added)

    if llm is not None:
        try:
            notes = llm.complete(
                prompts.RESEARCHER_SYSTEM,
                prompts.researcher_user(topic, plan, sources, feedback),
            )
        except Exception:
            notes = _heuristic_notes(plan, sources)
    else:
        notes = _heuristic_notes(plan, sources)

    title = (f"Re-researched on critic feedback (+{total_added} sources)"
             if feedback else f"Searched {len(queries)} queries -> {len(sources)} sources")
    step = _step("Researcher", title, notes,
                 queries=queries, n_sources=len(sources), added=total_added)
    return {"sources": sources, "research_notes": notes, "revision": revision,
            "transcript": _push(state, step)}


def _heuristic_notes(plan: List[str], sources: List[Dict[str, str]]) -> str:
    if not sources:
        return ("No web results were retrieved (search offline or rate-limited). "
                "External evidence could not be gathered for this run.")
    lines = ["Evidence synthesised from the retrieved sources:"]
    for s in sources:
        body = s.get("snippet") or s.get("title") or ""
        lines.append(f"- {body} [{s['id']}]")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  ANALYST
# --------------------------------------------------------------------------- #
def analysis_step(state, *, llm: Optional[LLMClient], search: SearchFn, cfg) -> Dict[str, Any]:
    topic = state["topic"]
    plan = state.get("plan", [])
    notes = state.get("research_notes", "")
    if llm is not None:
        try:
            analysis = llm.complete(prompts.ANALYST_SYSTEM, prompts.analyst_user(topic, plan, notes))
        except Exception:
            analysis = _heuristic_analysis(notes)
    else:
        analysis = _heuristic_analysis(notes)
    step = _step("Analyst", "Distilled evidence into structured findings", analysis)
    return {"analysis": analysis, "transcript": _push(state, step)}


def _heuristic_analysis(notes: str) -> str:
    return ("**Key themes**\n" + (notes or "(no evidence)") +
            "\n\n**Caveats**\n- Heuristic (no-LLM) synthesis of retrieved snippets; "
            "add an LLM key for full analytical reasoning.")


# --------------------------------------------------------------------------- #
#  WRITER
# --------------------------------------------------------------------------- #
def write_step(state, *, llm: Optional[LLMClient], search: SearchFn, cfg) -> Dict[str, Any]:
    topic = state["topic"]
    analysis = state.get("analysis", "")
    revision = int(state.get("revision", 0)) + (1 if _is_revision_for(state, "writing") else 0)
    feedback = (state.get("critique") or {}).get("feedback", "") if _is_revision_for(state, "writing") else ""

    if llm is not None:
        try:
            draft = llm.complete(prompts.WRITER_SYSTEM, prompts.writer_user(topic, analysis, feedback))
        except Exception:
            draft = _heuristic_brief(topic, state.get("plan", []), analysis, state.get("sources", []), feedback)
    else:
        draft = _heuristic_brief(topic, state.get("plan", []), analysis, state.get("sources", []), feedback)

    title = f"Revised the brief (rev {revision})" if feedback else "Drafted the research brief"
    step = _step("Writer", title, draft)
    return {"draft": draft, "revision": revision, "transcript": _push(state, step)}


def _heuristic_brief(topic, plan, analysis, sources, feedback="") -> str:
    parts = [f"# {topic}: Research Brief", "",
             "## Executive Summary",
             f"This brief compiles web evidence on **{topic}**, organised around "
             f"{len(plan) or 'several'} guiding questions.", ""]
    plan = plan or [topic]
    for i, q in enumerate(plan):
        parts.append(f"## {q}")
        seg = sources[i::len(plan)][:2] if sources else []
        if seg:
            for s in seg:
                parts.append(f"- {s.get('snippet') or s.get('title')} [{s['id']}]")
        else:
            parts.append("- Evidence not available from the current search results.")
        parts.append("")
    if feedback:
        parts += ["## Risks & Limitations",
                  "- Added per critic feedback: coverage and caveats noted above.", ""]
    parts += ["## Conclusion & Outlook",
              f"The sources above outline the current picture of {topic}. Run with an "
              "LLM key for deeper, fully-reasoned synthesis.", ""]
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
#  CRITIC  (quality gate)
# --------------------------------------------------------------------------- #
def critique_step(state, *, llm: Optional[LLMClient], search: SearchFn, cfg) -> Dict[str, Any]:
    topic = state["topic"]
    plan = state.get("plan", [])
    draft = state.get("draft", "")
    revisions_done = int(state.get("revision", 0))
    max_rev = int(state.get("max_revisions", cfg.max_revisions))

    # Budget exhausted -> accept without spending another LLM call.
    if revisions_done >= max_rev:
        critique = {"verdict": "approve", "target": "writing",
                    "feedback": "Revision budget reached; accepting the current brief."}
        step = _step("Critic", "Approved (revision budget reached)", critique["feedback"])
        return {"critique": critique, "approved": True, "transcript": _push(state, step)}

    if llm is not None:
        critique = _llm_critique(llm, topic, plan, draft, revisions_done, max_rev)
    else:
        critique = _heuristic_critique(revisions_done, max_rev)

    verdict = critique["verdict"]
    title = "Approved the brief" if verdict == "approve" else f"Requested revision ({critique['target']})"
    step = _step("Critic", title, critique["feedback"])
    return {"critique": critique, "approved": verdict == "approve", "transcript": _push(state, step)}


def _llm_critique(llm, topic, plan, draft, revisions_done, max_rev) -> Dict[str, Any]:
    try:
        text = llm.complete(prompts.CRITIC_SYSTEM,
                            prompts.critic_user(topic, plan, draft, revisions_done, max_rev))
        data = extract_json(text)
    except Exception:
        data = None
    if not isinstance(data, dict):
        # Unparseable -> be conservative: one writing pass, else approve.
        if revisions_done < max_rev:
            return {"verdict": "revise", "target": "writing",
                    "feedback": "Critic output was unparseable; tighten structure and verify citations."}
        return {"verdict": "approve", "target": "writing", "feedback": "Accepted."}
    verdict = str(data.get("verdict", "approve")).lower()
    verdict = "revise" if verdict.startswith("rev") else "approve"
    target = str(data.get("target", "writing")).lower()
    target = "research" if target.startswith("res") else "writing"
    feedback = str(data.get("feedback", "")).strip() or "(no feedback given)"
    return {"verdict": verdict, "target": target, "feedback": feedback}


def _heuristic_critique(revisions_done, max_rev) -> Dict[str, Any]:
    # Demonstrate the loop once, then approve.
    if revisions_done == 0 and max_rev > 0:
        return {"verdict": "revise", "target": "writing",
                "feedback": "Add a short 'Risks & Limitations' note and tighten the executive summary."}
    return {"verdict": "approve", "target": "writing", "feedback": "Brief is adequate."}


# --------------------------------------------------------------------------- #
#  ROUTER + FINALIZE
# --------------------------------------------------------------------------- #
def route_after_critic(state, *, cfg) -> str:
    critique = state.get("critique") or {}
    verdict = critique.get("verdict", "approve")
    revisions_done = int(state.get("revision", 0))
    max_rev = int(state.get("max_revisions", cfg.max_revisions))
    if verdict == "approve" or revisions_done >= max_rev:
        return "finalize"
    return "researcher" if critique.get("target") == "research" else "writer"


def _clean_citations(text: str, valid: set) -> str:
    """Drop any [S#] marker not backed by a REAL gathered source, then tidy artifacts.

    Hard guarantee that the crew never displays a fabricated citation: if search
    returned nothing (e.g. DuckDuckGo blocked on a cloud host) or the model over-cited,
    those phantom markers are removed before the brief is shown.
    """
    text = re.sub(r"\[(S\d+)\]", lambda m: m.group(0) if m.group(1) in valid else "", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+,", ",", text)
    text = re.sub(r"(?:,\s*){2,}", ", ", text)
    text = re.sub(r",\s*([.;:)])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def finalize_step(state, *, cfg) -> Dict[str, Any]:
    draft = state.get("draft", "")
    sources = state.get("sources", [])
    valid = {s["id"] for s in sources}
    grounded = bool(valid)

    brief = _clean_citations(draft, valid).rstrip()
    used = [s for s in sources if s["id"] in set(re.findall(r"\[(S\d+)\]", brief))]

    if not grounded:
        brief = (
            "> ⚠️ **Ungrounded answer - no live sources.** Web search returned no "
            "results on this host (DuckDuckGo is commonly blocked on cloud servers such as "
            "Streamlit Cloud). This brief was written from the model's own training knowledge "
            "(cutoff ~late 2023), so it may be outdated or wrong on recent events and is **not "
            "backed by citations**. Switch the sidebar search to **Tavily** (an API that works "
            "from servers) or run locally for grounded, cited results.\n\n" + brief
        )
    elif used:
        lines = ["", "", "## Sources", ""]
        for s in used:
            label = s.get("title") or s.get("url") or s["id"]
            url = s.get("url", "")
            lines.append(f"- [{s['id']}] [{label}]({url})" if url else f"- [{s['id']}] {label}")
        brief = brief + "\n" + "\n".join(lines) + "\n"

    title = ("Final brief assembled - UNGROUNDED (no live sources)" if not grounded
             else f"Final brief assembled - {len(used)} source(s) cited")
    step = _step("Crew", title,
                 f"grounded={grounded}; {len(used)} sources cited; "
                 f"{int(state.get('revision', 0))} revision(s).")
    return {"final_brief": brief, "sources_used": used, "grounded": grounded,
            "transcript": _push(state, step)}
