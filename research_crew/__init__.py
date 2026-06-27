"""AI Research Crew — a multi-agent (Planner -> Researcher -> Analyst -> Critic -> Writer)
LangGraph system that turns any topic into a polished, cited research brief.

GenAI #3 in Ankit Saxena's portfolio. See README.md.
"""
from .config import CrewConfig
from .pipeline import ResearchCrew, SAMPLE_TOPICS

__all__ = ["CrewConfig", "ResearchCrew", "SAMPLE_TOPICS"]
__version__ = "1.0.0"
