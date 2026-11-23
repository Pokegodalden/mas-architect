"""mas-architect: general multi-agent system planner & scaffolder."""
__version__ = "0.2.0"

from .engine import build_blueprint
from .llm import CallableLLM, get_llm
from .models import Agent, Blueprint, Level, Maturity, ProjectProfile
from .render import render_json, render_markdown, render_mermaid, render_yaml
from .roster import discover
from .scaffold import generate_scaffold

__all__ = [
    "__version__",
    "Agent",
    "Blueprint",
    "CallableLLM",
    "Level",
    "Maturity",
    "ProjectProfile",
    "build_blueprint",
    "discover",
    "generate_scaffold",
    "get_llm",
    "render_json",
    "render_markdown",
    "render_mermaid",
    "render_yaml",
]
