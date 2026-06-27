# 🧑‍🔬 AI Research Crew

> A multi-agent system that turns **any topic** into a polished, **cited research brief** — by making five specialised AI agents **collaborate and critique each other**, live.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Built%20with-LangGraph-1C3C3C?logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/offline%20tests-7%2F7%20passing-brightgreen)](tests/test_offline.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-online-success?logo=streamlit)](REPLACE_WITH_STREAMLIT_URL)

![AI Research Crew — the agent crew at work](assets/screenshot_app.png)

> Replace the **Live Demo** badge URL above with your Streamlit Cloud link after deploying.

---

## What it does

Most "AI research" demos are a single prompt to a single model. **A real research team isn't
one person** — it's a planner, researchers, an analyst, a critical reviewer, and a writer who
hand work back and forth until it's good. This project models exactly that:

```
Topic ─▶ 🧭 Planner ─▶ 🔎 Researcher ─▶ 📊 Analyst ─▶ ✍️ Writer ─▶ 🧐 Critic ─▶ 📄 Cited brief
                          ▲                              ▲              │
                          └──────── revise: research ────┴── revise ────┘
                                                          (bounded loop)
```

The **Critic** is the heart of it: instead of accepting the first draft, it reviews the brief
and either **approves** it or sends work back — to the *Researcher* for more evidence, or to the
*Writer* for better prose — until the brief is good enough or a revision budget is hit. You watch
the whole conversation stream live, then download the cited Markdown brief.

## 🎬 Demo

Enter a topic and the crew streams each agent's step live, then produces a cited brief. Below: the final research brief with inline `[S#]` citations and an automatically attached Sources list.

![Final cited research brief with sources](assets/screenshot_brief.png)

## ✨ Highlights

- **True multi-agent collaboration** with a **self-critique → revise loop** (not a linear pipeline).
- **Cited, grounded output** — every claim carries an `[S#]` marker tied to a real source; a Sources list is appended automatically.
- **Real web search** — keyless **DuckDuckGo** by default (runs with *only* a Groq key), **Tavily** optional.
- **Runs with no key at all** — *Demo mode* drives the full agent flow with heuristic synthesis.
- **Provider-configurable** — Groq (default) or Gemini, behind a one-method LLM interface.
- **Proven offline** — 7 tests exercise the *real* compiled LangGraph crew with a stubbed LLM + search (no key, no network).
- **Secure by design** — API keys are read **server-side only**, never placed in a widget or committed.

## 🏗️ Architecture

```mermaid
flowchart LR
    START([Topic]) --> P[🧭 Planner<br/>sub-questions]
    P --> R[🔎 Researcher<br/>web search + cited notes]
    R --> A[📊 Analyst<br/>structured findings]
    A --> W[✍️ Writer<br/>Markdown brief]
    W --> C{🧐 Critic<br/>approve?}
    C -- revise: research --> R
    C -- revise: writing --> W
    C -- approve / budget reached --> F[✅ Finalize<br/>attach sources]
    F --> END([Cited brief])
```

Built as a **LangGraph `StateGraph`**. A shared `CrewState` carries the topic, plan, sources,
notes, analysis, draft, critique and an append-only transcript; the conditional edge after the
Critic is what turns a pipeline into a *crew*.

### The crew

| Agent | Role | Output contract |
|---|---|---|
| 🧭 **Planner** | Decompose the topic into balanced, researchable sub-questions | JSON list of questions |
| 🔎 **Researcher** | Search the web per sub-question; synthesise **cited** evidence notes | notes with `[S#]` markers |
| 📊 **Analyst** | Distil evidence into themes, supported findings, tensions and gaps | structured analysis |
| ✍️ **Writer** | Compose a polished Markdown brief for a smart non-expert | titled, cited brief |
| 🧐 **Critic** | Quality-gate: approve, or route back to Researcher/Writer with feedback | JSON verdict + target + feedback |

## 🚀 Quickstart

```bash
git clone https://github.com/AnkitSaxena-AI/ai-research-crew.git
cd ai-research-crew
pip install -r requirements.txt
cp .env.example .env        # paste a free Groq key (console.groq.com/keys) — or skip & use Demo mode
streamlit run app/app.py
```

Full steps (venv, Windows notes, deploy) are in **[STEPS.md](STEPS.md)**.

## ⚙️ Configuration

| Setting | Options | Default |
|---|---|---|
| LLM provider | Groq · Gemini · Demo (no key) | Groq |
| Web search | DuckDuckGo (keyless) · Tavily · Off | DuckDuckGo |
| Max critic revisions | 0–3 | 2 |
| Results per search | 2–6 | 3 |
| Planner sub-questions | 2–6 | 4 |

All settable from the app sidebar, or via env (`LLM_PROVIDER`, `GROQ_API_KEY`, `SEARCH_BACKEND`, `TAVILY_API_KEY`).

> **Current events & deploying:** the LLM has a training cutoff, so the crew relies on **live search** for anything recent. DuckDuckGo is often blocked on cloud hosts (e.g. Streamlit Cloud) → add a free **Tavily** key (`TAVILY_API_KEY` in secrets) and the app uses it automatically. Every agent is given today's date and told to trust sources over its own memory; when **no** live sources are found the app flags the answer as ungrounded and **strips fabricated citations** instead of inventing them.

## 🧪 Offline tests

```bash
pip install -r requirements-dev.txt
pytest -q        # 7 passed
```

The suite runs the **real** compiled graph with a deterministic `StubLLM` (whose JSON is wrapped
in prose / code-fences / trailing commas to prove the tolerant parser) and a `StubSearch` — so it
validates planning, the five-role flow, the **bounded** critique loop, citations and tolerant
parsing **with no API key and no network**.

## 🔐 Security

API keys are **never** put into a Streamlit widget. If a key is configured in Streamlit secrets /
environment it's used **server-side only**; otherwise a visitor may bring their own. `.env` and
`.streamlit/secrets.toml` are git-ignored. See `.env.example`.

## 🧰 Tech stack

**LangGraph · LangChain · langchain-groq** (Groq Llama-3.3) · **DuckDuckGo / Tavily** search ·
**Streamlit** · pytest. Lean runtime deps; optional extras isolated.

## 📁 Project structure

```
ai-research-crew/
├── research_crew/        # the package
│   ├── config.py         # CrewConfig (provider, search, loop caps)
│   ├── state.py          # CrewState (LangGraph TypedDict)
│   ├── llm.py            # LLMClient interface + Groq/Gemini factory (lazy)
│   ├── search.py        # DuckDuckGo / Tavily / none, graceful degradation
│   ├── prompts.py       # one focused system prompt per role
│   ├── parsing.py       # tolerant JSON / list parsers
│   ├── agents.py        # the 5 agent nodes + critic router + finalize
│   ├── graph.py         # LangGraph wiring (the crew)
│   └── pipeline.py      # ResearchCrew: run() / stream()
├── app/app.py           # Streamlit UI (live trace + cited brief)
├── tests/test_offline.py# 7 offline tests (no key, no network)
├── reports/             # technical report (docx + pdf)
└── requirements*.txt · .env.example · STEPS.md · LICENSE
```

## ⚠️ Limitations

Brief quality depends on the live search results and the model. The base LLM has a training cutoff, so **current-events accuracy comes only from live search** — without it (e.g. DuckDuckGo blocked on a cloud host) the app flags the answer as ungrounded and removes fabricated citations rather than guessing confidently. The crew grounds and cites but can't guarantee a source is correct. Demo mode is intentionally shallow (heuristic, non-LLM). The loop is bounded by design, so a very broad topic may finalize before it's exhaustive.

---

*GenAI project #3 of 3 in my applied LLM-agents series — after the **Insight Agent** (autonomous
data analyst) and the **GraphRAG Knowledge Explorer**. Built by **Ankit Saxena** ·
[GitHub](https://github.com/AnkitSaxena-AI) · MIT licensed.*
