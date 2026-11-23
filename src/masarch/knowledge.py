"""Static knowledge base: architectures, frameworks, autonomy levels, evidence.

This is the encoded version of the MAS architecture research report. Keeping it
as data (not prose) makes the selector explainable and easy to update when the
landscape changes — edit here, not in the scoring code.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ArchitectureInfo:
    key: str
    name: str
    summary: str
    pros: tuple[str, ...]
    cons: tuple[str, ...]
    best_for: str
    primary: bool = True          # can be the backbone of a MAS
    overlay: bool = False         # can be layered on top of another backbone


ARCHITECTURES: dict[str, ArchitectureInfo] = {a.key: a for a in [
    ArchitectureInfo(
        "single_agent", "Single agent + tools",
        "One agent loop with tools; optional read-only helpers.",
        ("Full shared context, so decisions stay consistent", "Cheapest and easiest to debug",
         "Best for sequential, tightly coupled work"),
        ("Context rot on long tasks", "No parallelism", "Weak self-review without a separate critic"),
        "Small or tightly coupled projects; strong single models",
    ),
    ArchitectureInfo(
        "orchestrator_worker", "Orchestrator-Worker (Supervisor)",
        "A lead agent decomposes, delegates to specialised workers, and synthesises results.",
        ("Central checkpoint contains errors (about 4.4x vs 17.2x for independent agents)",
         "Workers get fresh focused contexts", "Easy to add specialists", "Strong on parallel, breadth-first work"),
        ("Orchestrator bottleneck / single point of failure", "Telephone-game information loss",
         "High token cost (around 15x a chat)", "Parallel writers make conflicting implicit decisions"),
        "Medium projects with separable subtasks; research-heavy work",
    ),
    ArchitectureInfo(
        "hierarchical", "Hierarchical (multi-level supervisors)",
        "A tree of managers; each manages a bounded sub-team (e.g. per service).",
        ("Scales to large multi-service projects", "Bounded context per manager", "Isolates failures per subtree"),
        ("Context lost at each level", "Higher latency and cost", "Managers become over-prescriptive"),
        "Large projects with clean module/service boundaries",
    ),
    ArchitectureInfo(
        "sequential_pipeline", "Sequential pipeline / SOP",
        "Assembly line of roles passing structured artifacts (PRD to design to code to QA).",
        ("Predictable, auditable, reproducible", "Structured artifacts curb hallucination cascades",
         "Natural human approval gates between stages"),
        ("Rigid; poor at surprises", "Upstream errors cascade downstream", "Waterfall overhead on small tasks"),
        "Greenfield projects with clear requirements; regulated workflows",
    ),
    ArchitectureInfo(
        "swarm", "Peer-to-peer swarm / handoffs",
        "No central controller; agents hand off to each other directly.",
        ("No bottleneck; adaptive", "Agents self-specialise", "Good for exploratory high-entropy search"),
        ("Hard to debug", "Duplicate work and conflicting PRs", "Same-model agents make correlated mistakes",
         "Emergent bad behaviour under conflicting goals"),
        "Exploration/search (vuln hunting, research). Avoid for shared-repo writing",
    ),
    ArchitectureInfo(
        "blackboard", "Blackboard / shared state",
        "Agents read/write a shared store (plan, task board, decision log).",
        ("Loose coupling", "Single source of truth", "Natural for async, long-running work"),
        ("Stale reads / races", "Needs a controller", "Board gets noisy"),
        "Shared-memory layer under other architectures",
        primary=False, overlay=True,
    ),
    ArchitectureInfo(
        "generator_verifier", "Generator-Verifier (review loop)",
        "A writer produces, a clean-context reviewer critiques, the writer revises.",
        ("Highest-ROI pattern for code (about 2 bugs/PR caught, around 58% severe)",
         "Keeps a single writer", "Clean-context reviewer avoids context rot"),
        ("Can loop for a long time", "Reviewer scope creep", "Monoculture blind spots if same model"),
        "Every code-writing setup",
        primary=False, overlay=True,
    ),
    ArchitectureInfo(
        "ensemble", "Parallel ensemble / best-of-N",
        "N agents attempt the same task; a judge (ideally tests) picks or merges.",
        ("Simple and parallel", "Diversity helps hard problems", "Great when success is automatically verifiable"),
        ("Unverified independent agents amplify errors 17.2x", "N times the tokens", "Debate converges too early"),
        "Hard sub-problems with objective pass/fail checks",
        primary=False, overlay=True,
    ),
    ArchitectureInfo(
        "router", "Router / escalation (smart friend)",
        "A cheap primary handles routine work and consults a stronger model when stuck.",
        ("Frontier quality at lower cost", "Capability-based routing across vendors", "Writes stay single-threaded"),
        ("Weak primary doesn't know when to escalate", "Context transfer is tricky"),
        "Cost-sensitive projects with mixed-strength models",
        primary=False, overlay=True,
    ),
]}


@dataclass(frozen=True)
class FrameworkInfo:
    key: str
    name: str
    languages: tuple[str, ...]
    vendor: str | None                     # provider the framework is tied to / optimised for (None = agnostic)
    patterns: tuple[str, ...]              # architecture keys it supports natively
    durable_state: bool
    human_in_loop: bool
    learning_curve: str                    # low | medium | high
    import_names: tuple[str, ...]          # python modules used for discovery
    scaffold: str                          # "full" (runnable code) | "config" (mas.yaml + README stub)
    notes: str
    docs: str
    pip: str = ""
    extra_tags: tuple[str, ...] = field(default_factory=tuple)


FRAMEWORKS: dict[str, FrameworkInfo] = {f.key: f for f in [
    FrameworkInfo(
        "langgraph", "LangGraph", ("python", "typescript"), None,
        ("single_agent", "orchestrator_worker", "hierarchical", "sequential_pipeline", "swarm",
         "blackboard", "generator_verifier", "ensemble", "router"),
        True, True, "high", ("langgraph",), "full",
        "Explicit graph/state machine with checkpointing and interrupts. Strongest general choice when you need control, persistence and approval gates.",
        "https://langchain-ai.github.io/langgraph/", "langgraph langchain",
    ),
    FrameworkInfo(
        "crewai", "CrewAI", ("python",), None,
        ("orchestrator_worker", "hierarchical", "sequential_pipeline", "generator_verifier"),
        True, True, "low", ("crewai",), "full",
        "Role/goal/backstory crews with sequential or hierarchical processes, plus Flows for state. Fastest path to role-based teams.",
        "https://docs.crewai.com/", "crewai",
    ),
    FrameworkInfo(
        "openai_agents", "OpenAI Agents SDK", ("python", "typescript"), "openai",
        ("single_agent", "orchestrator_worker", "swarm", "generator_verifier", "router"),
        False, True, "low", ("agents",), "full",
        "Lightweight agents with handoffs (swarm) and agents-as-tools (supervisor), guardrails and tracing. Other models via LiteLLM.",
        "https://openai.github.io/openai-agents-python/", "openai-agents",
    ),
    FrameworkInfo(
        "claude_agent_sdk", "Claude Agent SDK", ("python", "typescript"), "anthropic",
        ("single_agent", "orchestrator_worker", "generator_verifier", "router"),
        True, True, "medium", ("claude_agent_sdk",), "config",
        "The Claude Code harness as a library: file/terminal tools, subagents, hooks, permissions. Excellent for coding-heavy agents on Claude.",
        "https://docs.claude.com/en/api/agent-sdk/overview", "claude-agent-sdk",
    ),
    FrameworkInfo(
        "google_adk", "Google Agent Development Kit (ADK)", ("python", "java", "typescript", "go"), "google",
        ("single_agent", "orchestrator_worker", "hierarchical", "sequential_pipeline", "ensemble", "generator_verifier"),
        True, True, "medium", ("google.adk",), "config",
        "Sequential/Parallel/Loop workflow agents plus LLM-driven delegation; Gemini-optimised, other models via LiteLLM; A2A support.",
        "https://google.github.io/adk-docs/", "google-adk",
    ),
    FrameworkInfo(
        "ms_agent_framework", "Microsoft Agent Framework", ("python", "csharp"), None,
        ("orchestrator_worker", "hierarchical", "sequential_pipeline", "swarm", "ensemble", "generator_verifier"),
        True, True, "medium", ("agent_framework",), "config",
        "Successor to AutoGen + Semantic Kernel: graph workflows, group chat/handoff/magentic orchestrations, strong .NET and Azure story.",
        "https://learn.microsoft.com/agent-framework/", "agent-framework",
        ("dotnet", "enterprise"),
    ),
    FrameworkInfo(
        "pydantic_ai", "Pydantic AI", ("python",), None,
        ("single_agent", "orchestrator_worker", "sequential_pipeline", "router"),
        True, True, "low", ("pydantic_ai",), "config",
        "Typed, lightweight agents with delegation and pydantic-graph; ideal embedded inside an existing Python service.",
        "https://ai.pydantic.dev/", "pydantic-ai",
    ),
    FrameworkInfo(
        "mastra", "Mastra", ("typescript",), None,
        ("single_agent", "orchestrator_worker", "sequential_pipeline", "generator_verifier"),
        True, True, "medium", (), "config",
        "TypeScript-native agents + workflows with suspend/resume; natural fit for JS/TS teams.",
        "https://mastra.ai/docs", "",
    ),
    FrameworkInfo(
        "cli_orchestration", "Coding-agent CLI orchestration (skills + subagents + git worktrees)", ("any",), None,
        ("single_agent", "orchestrator_worker", "hierarchical", "generator_verifier", "blackboard", "router"),
        False, True, "low", (), "config",
        "No framework code: drive existing coding agents (Claude Code, Codex, Gemini CLI, Antigravity...) with subagents, Agent Skills, shared plan files and one git worktree per writer.",
        "https://agentskills.io/", "",
    ),
    FrameworkInfo(
        "plain_python", "Plain Python (generated, dependency-free)", ("python",), None,
        ("single_agent", "orchestrator_worker", "hierarchical", "sequential_pipeline", "generator_verifier",
         "blackboard", "router", "ensemble"),
        False, True, "low", (), "full",
        "A small generated runtime with no dependencies. Good for prototyping the topology before committing to a framework.",
        "", "",
    ),
]}


# Autonomy ladder (adapted from levels-of-autonomy literature for agents).
AUTONOMY_LEVELS: dict[int, tuple[str, str]] = {
    0: ("L0 Advise", "Suggests only; a human performs every action."),
    1: ("L1 Approve-each", "Acts, but every side-effecting step needs human approval."),
    2: ("L2 Gated", "Acts freely inside its scope; human approves at milestones (plan, PR merge)."),
    3: ("L3 Supervised-autonomous", "Acts and merges within guardrails; humans review after the fact / on alerts."),
    4: ("L4 Autonomous", "Fully autonomous including deploys; humans only set goals."),
}

AUTONOMY_RO_DESC: dict[int, str] = {
    0: "Advises only when explicitly prompted.",
    1: "Read-only; each query/check is triggered or approved by a human.",
    2: "Read-only; runs freely within scope and hands findings to human/lead at milestones.",
    3: "Read-only; runs automatically on demand without repo writes or merges.",
    4: "Read-only; continuously monitors and files findings automatically.",
}


# Short evidence notes cited in reports (see the MAS architectures research report).
EVIDENCE = {
    "scaling": "Google/DeepMind/MIT 2025 (180 configs): MAS ranged +81% to -70% vs single agent; sequential tasks degraded 39-70%; gains saturate once a single agent exceeds ~45%.",
    "error_amp": "Independent agents amplified errors 17.2x; centralized verification contained it to 4.4x.",
    "review": "Cognition 2026: clean-context reviewer caught ~2 bugs/PR (~58% severe).",
    "single_writer": "Cognition 2026: multi-agent works best when writes stay single-threaded.",
    "swarm": "Anthropic 2026: swarms coordinate poorly on interdependent code; same-model conformity; turf wars under conflicting goals.",
    "tokens": "Anthropic: multi-agent research used ~15x the tokens of chat.",
    "mast": "Berkeley MAST: failures cluster in spec/design, inter-agent misalignment and missing verification.",
}
