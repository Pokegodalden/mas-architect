"""Core data model for mas-architect.

All objects are plain dataclasses so they serialise cleanly to JSON/YAML
(see :func:`to_dict`) and can be overridden from files or by a host agent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any


class Maturity(str, Enum):
    """How developed the incoming project idea is."""

    VAGUE = "vague"            # a sentence or two, no structure
    OUTLINE = "outline"        # some features / goals listed, gaps remain
    SPECIFIED = "specified"    # PRD / URD level: requirements, users, acceptance criteria


class Level(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @property
    def score(self) -> float:
        return {"low": 0.0, "medium": 0.5, "high": 1.0}[self.value]


# Capability taxonomy used for matching agents to roles.
CAPABILITIES = (
    "planning",       # decomposition, orchestration, project management
    "requirements",   # PRD writing, product thinking
    "architecture",   # system design
    "coding",         # writing production code
    "review",         # code review / critique
    "testing",        # writing & running tests, QA
    "research",       # web / docs / codebase research
    "design",         # UI/UX, visual
    "docs",           # technical writing
    "devops",         # CI/CD, infra, deployment
    "security",       # security review, threat modelling
    "data",           # data engineering / analysis / ML
)


@dataclass
class ProjectProfile:
    """Normalised, decision-relevant features of a project.

    Each field records *what* we believe; ``provenance`` records *why*
    (``"heuristic"``, ``"llm"``, ``"user"``, ``"default"``) so the report can
    flag assumptions.
    """

    title: str = "Untitled project"
    summary: str = ""
    maturity: Maturity = Maturity.VAGUE
    project_types: list[str] = field(default_factory=list)   # web_app, api, cli, library, mobile, data_pipeline, ml, game, infra, research
    languages: list[str] = field(default_factory=list)
    components: list[str] = field(default_factory=list)       # major modules / services
    size: Level = Level.MEDIUM                                # overall scope
    parallelizability: Level = Level.MEDIUM                   # how independent the components are
    coupling: Level = Level.MEDIUM                            # inverse-ish of parallelizability: shared state / interdependence
    verifiability: Level = Level.MEDIUM                       # can success be checked automatically (tests, benchmarks)?
    ambiguity: Level = Level.MEDIUM                           # how much is unknown / needs discovery
    risk: Level = Level.MEDIUM                                # cost of a mistake (security, money, PII, compliance)
    exploration: Level = Level.LOW                            # open-ended search / research component
    budget_sensitivity: Level = Level.MEDIUM                  # how much token cost matters
    autonomy_preference: Level = Level.MEDIUM                 # how hands-off the user wants to be
    compliance: list[str] = field(default_factory=list)       # e.g. HIPAA, PCI, GDPR, SOC2
    provenance: dict[str, str] = field(default_factory=dict)

    def set(self, name: str, value: Any, source: str) -> None:
        """Set a field (coercing enums) and record where the value came from."""
        if name not in PROFILE_FIELDS:
            raise ValueError(f"Unknown profile field: {name!r}")
        current = getattr(self, name)
        if isinstance(current, Level):
            if not isinstance(value, (Level, str)):
                raise ValueError(f"Expected Level or str for {name!r}, got {type(value).__name__}")
            value = value if isinstance(value, Level) else Level(value.strip().lower())
        elif isinstance(current, Maturity):
            if not isinstance(value, (Maturity, str)):
                raise ValueError(f"Expected Maturity or str for {name!r}, got {type(value).__name__}")
            value = value if isinstance(value, Maturity) else Maturity(value.strip().lower())
        elif isinstance(current, list):
            if isinstance(value, str):
                items = [v.replace("\x00", "").strip()[:80] for v in value.split(",")]
                value = [v for v in items if v][:50]
            elif isinstance(value, (list, tuple)):
                if any(not isinstance(v, str) for v in value):
                    raise ValueError(f"Expected list of strings for {name!r}")
                items = [v.replace("\x00", "").strip()[:80] for v in value]
                value = [v for v in items if v][:50]
            else:
                raise ValueError(f"Expected list or comma-separated str for {name!r}")
        elif isinstance(current, str):
            if not isinstance(value, str):
                raise ValueError(f"Expected str for {name!r}, got {type(value).__name__}")
            value = value.replace("\x00", "")[:1000]
        setattr(self, name, value)
        self.provenance[name] = source

    def assumed_fields(self) -> list[str]:
        return [k for k, v in self.provenance.items() if v in ("default", "heuristic")]


PROFILE_FIELDS: frozenset[str] = frozenset(
    f.name for f in fields(ProjectProfile) if f.name != "provenance"
)


@dataclass
class Question:
    """A clarifying question tied to a profile field so answers can be applied."""

    id: str
    text: str
    field: str
    options: dict[str, Any]          # option label -> value to set on the profile field
    why: str = ""
    priority: int = 2                # 1 = blocking/critical, 3 = nice to have


@dataclass
class NormalizedSpec:
    """Gap-filled PRD-style spec. ``assumptions`` lists every inferred item."""

    title: str
    problem: str
    target_users: list[str]
    goals: list[str]
    features: list[str]
    non_functional: list[str]
    out_of_scope: list[str]
    acceptance_criteria: list[str]
    assumptions: list[str]
    open_questions: list[Question]


@dataclass
class Agent:
    """An agent available to staff the MAS."""

    name: str
    kind: str = "llm"                  # llm | coding_agent | framework_agent | human
    model: str = ""
    provider: str = ""                 # anthropic | openai | google | local | other
    capabilities: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    strength: Level = Level.MEDIUM     # relative reasoning capability
    cost_tier: Level = Level.MEDIUM    # relative cost (high = expensive)
    can_write: bool = True             # allowed to modify the repo / take side-effecting actions
    max_parallel: int = 1              # how many instances may run concurrently
    notes: str = ""
    source: str = "roster"             # roster | freetext | discovered | default


@dataclass
class ArchitectureScore:
    key: str
    name: str
    score: float
    reasons: list[str] = field(default_factory=list)
    penalties: list[str] = field(default_factory=list)


@dataclass
class Role:
    key: str
    title: str
    responsibilities: list[str]
    required_caps: list[str]
    writes: bool
    count: int = 1
    prefer_strong: bool = False
    prefer_cheap: bool = False
    distinct_from: list[str] = field(default_factory=list)   # role keys whose agent should differ (e.g. reviewer vs coder)


@dataclass
class Assignment:
    role: Role
    agent: Agent | None
    fit: float
    rationale: list[str]
    autonomy: int = 2
    autonomy_label: str = ""
    gates: list[str] = field(default_factory=list)


@dataclass
class FrameworkScore:
    key: str
    name: str
    score: float
    reasons: list[str] = field(default_factory=list)
    penalties: list[str] = field(default_factory=list)
    installed: bool = False


@dataclass
class Edge:
    src: str
    dst: str
    label: str = ""


@dataclass
class Blueprint:
    profile: ProjectProfile
    spec: NormalizedSpec
    roster: list[Agent]
    architectures: list[ArchitectureScore]
    overlays: list[str]                       # secondary patterns layered on top (e.g. generator_verifier)
    assignments: list[Assignment]
    frameworks: list[FrameworkScore]
    edges: list[Edge]
    global_gates: list[str]
    warnings: list[str]
    llm_used: str = "offline"
    cost_profile: dict[str, Any] = field(default_factory=dict)
    critique_notes: list[str] = field(default_factory=list)

    @property
    def architecture(self) -> ArchitectureScore:
        return self.architectures[0]

    @property
    def framework(self) -> FrameworkScore:
        return self.frameworks[0]


def to_dict(obj: Any) -> Any:
    """Recursively convert dataclasses / enums to JSON-friendly structures."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    return obj


__all__ = [n for n in dir() if not n.startswith("_")] + ["asdict"]
