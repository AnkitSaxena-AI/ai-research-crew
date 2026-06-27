"""AI Research Crew — Streamlit demo.

A multi-agent (Planner -> Researcher -> Analyst -> Critic -> Writer) crew that turns
any topic into a polished, cited research brief, streaming the agents' conversation live.

Key handling (security): the app NEVER puts a configured key into a widget. If a key is
present in Streamlit secrets / env it is used server-side only; otherwise the visitor may
bring their own (BYO) key, or run the keyless Demo mode.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# make the package importable when run as `streamlit run app/app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research_crew import CrewConfig, ResearchCrew, SAMPLE_TOPICS  # noqa: E402

st.set_page_config(page_title="AI Research Crew", page_icon="🧑‍🔬", layout="wide")

ROLE_ICON = {
    "Planner": "🧭", "Researcher": "🔎", "Analyst": "📊",
    "Writer": "✍️", "Critic": "🧐", "Crew": "✅",
}


def _secret(name: str) -> str:
    try:
        if name in st.secrets:               # raises if no secrets file
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, "")


def _key_field(label: str, server_key: str, link: str) -> str:
    """Use the server key silently if present; else offer a BYO password field."""
    if server_key:
        st.caption(f"🔑 Using the app's configured {label} key")
        return server_key
    return st.text_input(
        f"{label} API key (bring your own)", type="password",
        help=f"No server key configured — paste your own free key from {link}. "
             "It stays in your session and is never stored.",
    ).strip()


# --------------------------------------------------------------------------- #
#  Sidebar — configuration
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Configuration")

    provider_label = st.selectbox(
        "LLM provider",
        ["Groq (recommended)", "Google Gemini", "Demo mode (no LLM key)"],
        help="Groq is free and fast (console.groq.com/keys). Demo mode runs the full "
             "agent flow with heuristic synthesis and no key.",
    )

    api_key = ""
    if provider_label.startswith("Groq"):
        provider = "groq"
        api_key = _key_field("Groq", _secret("GROQ_API_KEY"), "console.groq.com/keys")
    elif provider_label.startswith("Google"):
        provider = "gemini"
        api_key = _key_field("Gemini", _secret("GOOGLE_API_KEY") or _secret("GEMINI_API_KEY"),
                             "aistudio.google.com/app/apikey")
    else:
        provider = "heuristic"

    st.divider()
    _tavily_secret = _secret("TAVILY_API_KEY")
    search_label = st.selectbox(
        "Web search", ["DuckDuckGo (keyless)", "Tavily", "Off (no search)"],
        index=1 if _tavily_secret else 0,   # prefer Tavily when a key is configured (e.g. on a server)
        help="DuckDuckGo is keyless but is often blocked on cloud servers (e.g. Streamlit "
             "Cloud), which yields ungrounded answers. Tavily is an API that works from servers.",
    )
    tavily_key = ""
    if search_label.startswith("DuckDuckGo"):
        search_backend = "duckduckgo"
        st.caption("⚠️ On a cloud server DuckDuckGo often returns nothing → ungrounded answers. "
                   "Add a Tavily key and pick Tavily there.")
    elif search_label.startswith("Tavily"):
        search_backend = "tavily"
        tavily_key = _key_field("Tavily", _tavily_secret, "app.tavily.com")
    else:
        search_backend = "none"

    st.divider()
    max_revisions = st.slider("Max critic revisions", 0, 3, 2,
                              help="Upper bound on the critic -> revise loop.")
    results_per_query = st.slider("Results per search", 2, 6, 3)
    max_subquestions = st.slider("Planner sub-questions", 2, 6, 4)

    st.divider()
    st.caption("Crew: Planner → Researcher → Analyst → Writer → Critic (bounded loop).")

config = CrewConfig(
    provider=provider, api_key=api_key,
    search_backend=search_backend, tavily_api_key=tavily_key,
    max_revisions=max_revisions, results_per_query=results_per_query,
    max_subquestions=max_subquestions,
)

# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
st.title("🧑‍🔬 AI Research Crew")
st.markdown(
    "A team of specialised agents — **Planner → Researcher → Analyst → Critic → Writer** — "
    "that collaborate and **critique each other** to turn any topic into a polished, "
    "**cited research brief**. Watch them work in real time below."
)

topic = st.text_input("Research topic", placeholder="e.g. " + SAMPLE_TOPICS[0])
with st.expander("💡 Need a topic? Try one of these"):
    cols = st.columns(2)
    for i, sample in enumerate(SAMPLE_TOPICS):
        if cols[i % 2].button(sample, key=f"s{i}", use_container_width=True):
            st.session_state["topic"] = sample
            topic = sample
topic = st.session_state.get("topic", topic)

run = st.button("🚀 Run the crew", type="primary", disabled=not topic)

needs_key = provider in ("groq", "gemini") and not api_key
if run and needs_key:
    st.warning("No LLM key provided. Either add a key, or switch to **Demo mode (no LLM key)** "
               "in the sidebar to run the full flow keyless.")
    st.stop()

if run and topic:
    try:
        crew = ResearchCrew(config)
    except Exception as exc:  # e.g. provider SDK not installed
        st.error(f"Could not initialise the crew: {exc}")
        st.stop()

    mode = "🟢 Live LLM" if crew.uses_llm else "🟡 Demo mode (heuristic synthesis, no LLM)"
    st.caption(f"{mode} · search: {search_label}")

    st.subheader("🗣️ Agent conversation")
    trace = st.container()
    try:
        with st.spinner("The crew is working…"):
            for step in crew.stream(topic):
                icon = ROLE_ICON.get(step["role"], "•")
                with trace.expander(f"{icon} **{step['role']}** — {step['title']}",
                                    expanded=step["role"] in ("Writer", "Critic")):
                    st.markdown(step["content"])
        final = crew.last_state
    except Exception as exc:
        st.error(f"The crew hit an error while running: {exc}")
        st.info("If this is a network/quota issue, check your key or try again. "
                "LLM endpoints are blocked in some sandboxes — run locally.")
        st.stop()

    brief = final.get("final_brief", "")
    if brief:
        if not final.get("grounded", True):
            st.warning(
                "⚠️ **No live sources were retrieved**, so the brief below is the model's own "
                "(possibly outdated) knowledge — not grounded or cited, and any fabricated "
                "citations have been stripped. DuckDuckGo is often blocked on cloud servers; "
                "switch **Web search → Tavily** (add a free key) for grounded, cited results."
            )
        st.subheader("📄 Research brief")
        st.markdown(brief)
        st.download_button("⬇️ Download brief (Markdown)", brief,
                           file_name="research_brief.md", mime="text/markdown")
        used = final.get("sources_used", [])
        st.caption(f"{len(used)} sources cited · {final.get('revision', 0)} revision(s) · "
                   f"{len(final.get('sources', []))} sources gathered")
    else:
        st.warning("No brief was produced — try a different topic or check the configuration.")

with st.expander("ℹ️ How it works"):
    st.markdown(
        "1. **Planner** decomposes the topic into balanced sub-questions.\n"
        "2. **Researcher** searches the web (DuckDuckGo/Tavily) and writes cited notes.\n"
        "3. **Analyst** distils the evidence into structured findings.\n"
        "4. **Writer** composes a Markdown brief with `[S#]` citations.\n"
        "5. **Critic** reviews it and either **approves** or routes work back to the "
        "Researcher (more evidence) or Writer (better prose) — bounded by *Max critic "
        "revisions*. Finally the crew attaches the cited sources.\n\n"
        "Built with **LangGraph**. Provider-configurable (Groq default, Gemini fallback); "
        "API keys are read server-side only and never committed."
    )
