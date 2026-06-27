"""Assemble the crew as a compiled LangGraph state machine.

    planner -> researcher -> analyst -> writer -> critic --(approve / budget)--> finalize -> END
                                 ^                    |
                                 |                    +--(revise: research)--> researcher
                                 +--------------------+--(revise: writing) ---> writer

The conditional edge after the CRITIC is what makes this a *crew* rather than a
pipeline: the critic can send work back to the researcher (more evidence) or the
writer (better prose), bounded by `max_revisions`.
"""
from __future__ import annotations

from functools import partial

from langgraph.graph import END, StateGraph

from . import agents
from .state import CrewState


def build_graph(llm, search, config):
    bind = lambda fn: partial(fn, llm=llm, search=search, cfg=config)

    g = StateGraph(CrewState)
    g.add_node("planner", bind(agents.plan_step))
    g.add_node("researcher", bind(agents.research_step))
    g.add_node("analyst", bind(agents.analysis_step))
    g.add_node("writer", bind(agents.write_step))
    g.add_node("critic", bind(agents.critique_step))
    g.add_node("finalize", partial(agents.finalize_step, cfg=config))

    g.set_entry_point("planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "analyst")
    g.add_edge("analyst", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges(
        "critic",
        partial(agents.route_after_critic, cfg=config),
        {"researcher": "researcher", "writer": "writer", "finalize": "finalize"},
    )
    g.add_edge("finalize", END)
    return g.compile()
