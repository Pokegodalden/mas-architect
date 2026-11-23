# mas-architect

A general **Multi-Agent System (MAS) orchestrator & blueprint generator** that takes:
1. A **project idea** of any maturity — from a one-line vague prompt to a directory of PRDs/URDs.
2. Your **available agents** — via a YAML/JSON roster, free-text description, and/or auto-discovery.

And produces:
- **Normalized project spec** (gap-filled PRD with explicit assumptions) + **clarifying questions** tied to decision fields.
- **Recommended MAS architecture** + overlays (e.g. clean-context reviewer, shared blackboard, router) with pros, cons, and runner-up tradeoffs.
- **Mermaid topology diagram**.
- **Agent-to-role assignments**, **autonomy levels (`L0`–`L4`)**, and **human approval gates**.
- **Framework recommendation** (LangGraph, CrewAI, OpenAI Agents SDK, Claude Agent SDK, Google ADK, Microsoft Agent Framework, Pydantic AI, Mastra, Coding-agent CLI orchestration, or Plain Python) with justification.
- **Runnable scaffold / config** (`mas.yaml`, `SPEC.md`, `PLAN.md`, `DECISIONS.md`, `prompts/`, and runnable `main.py` or `AGENTS.md` + `worktrees.sh`).

## Why Python Package + CLI + Agent Skill (`SKILL.md`)?
Research on 2026 developer-tool form factors shows:
- **Python package + CLI** gives deterministic, testable scoring, CI/scriptability, and zero lock-in to any single LLM host.
- **Agent Skill (`skill/mas-architect/SKILL.md`)** follows the Linux Foundation / `agentskills.io` open standard supported by Antigravity, Claude Code, OpenAI Codex, Gemini CLI, and Cursor — letting any coding agent drive the CLI at ~200 tokens per call (vs. 30k–80k tokens for heavy MCP schemas).
- **Web UI** is best kept optional/secondary (or rendered inline via Markdown + Mermaid) because developers want files written directly into their repo.

## Install

```bash
cd mas-architect
pip install -e ".[dev]"
```

Only hard dependency: `pyyaml`. LLM providers (Anthropic, OpenAI, Gemini) are called over standard-library HTTP — no provider SDKs required, and **offline deterministic mode** works with zero API keys.

## Usage

### 1. Plan from a vague idea (offline or auto-LLM)
```bash
mas-architect plan "Build a simple CLI tool in Python to convert markdown notes into flashcards" \
  --agents-text "Claude Sonnet for coding; Gemini Flash for cheap read-only research" \
  --scaffold ./out-flashcards
```

### 2. Plan from a full PRD + YAML roster + auto-discovery
```bash
mas-architect plan examples/prd_fintech.md \
  --agents examples/roster.yaml \
  --discover \
  --scaffold ./out-fintech
```

### 3. Interactive mode (answer clarifying questions & re-plan)
```bash
mas-architect plan "I want to build a collaborative whiteboard app, not sure on stack yet" \
  --agents examples/roster.yaml \
  --interactive
```

### 4. Auto-discover agents & frameworks in your environment
```bash
mas-architect discover
mas-architect discover --yaml > my-roster.yaml
```

### 5. Choose an LLM provider (optional)
```bash
# Default is --provider auto (uses ANTHROPIC_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY if set; else offline)
mas-architect plan examples/prd_fintech.md --provider anthropic --model claude-sonnet-4-5
mas-architect plan examples/prd_fintech.md --provider offline
```

## Python API

```python
from masarch import build_blueprint, generate_scaffold, render_markdown

bp = build_blueprint(
    "examples/prd_fintech.md",
    agents_files=["examples/roster.yaml"],
    do_discover=True,
)
print(render_markdown(bp))
generate_scaffold(bp, "./generated-mas")
```
