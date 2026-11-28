"""mas-architect: multi-agent system planner, governance linter & lifecycle CLI."""
__version__ = "0.3.0"

from .cost import estimate_cost_details
from .engine import build_blueprint
from .html_report import render_html
from .llm import CallableLLM, get_llm
from .models import Agent, Blueprint, Level, Maturity, ProjectProfile
from .render import render_json, render_markdown, render_mermaid, render_yaml
from .roster import discover
from .scaffold import generate_scaffold
from .schema import load_mas_yaml, render_declarative_yaml
from .skill_installer import SKILL_MARKDOWN, install_skill
from .sync import compute_scaffold_diff, sync_scaffold
from .validate import render_validation_sarif, validate_target

__all__ = [
    "SKILL_MARKDOWN",
    "__version__",
    "Agent",
    "Blueprint",
    "CallableLLM",
    "Level",
    "Maturity",
    "ProjectProfile",
    "build_blueprint",
    "compute_scaffold_diff",
    "discover",
    "estimate_cost_details",
    "generate_scaffold",
    "get_llm",
    "install_skill",
    "load_mas_yaml",
    "render_declarative_yaml",
    "render_html",
    "render_json",
    "render_markdown",
    "render_mermaid",
    "render_validation_sarif",
    "render_yaml",
    "sync_scaffold",
    "validate_target",
]
