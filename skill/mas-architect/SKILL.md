---
name: mas-architect
description: Design a multi-agent system (MAS) blueprint from any project idea (vague prompt to full PRD/URD folder) and a roster of available agents. Outputs architecture rationale, Mermaid topology, agent-to-role assignments, autonomy/approval gates, framework recommendation, normalized PRD, clarifying questions, and a runnable scaffold.
---

# mas-architect Skill

Use this skill when the user wants to plan, design, or scaffold a multi-agent system for developing a software or research project.

## Why CLI + Skill (instead of MCP)
`mas-architect` ships as a lightweight Python package + CLI wrapped by this `SKILL.md`. Calling the CLI uses ~200 tokens instead of tens of thousands of tokens of MCP tool schemas, works identically across Claude Code, Codex, Gemini CLI, Cursor, and Antigravity, and runs fully offline with deterministic scoring.

## Workflow

1. **Gather inputs** from the user's message or workspace:
   - **Idea**: raw text, a single file (`PRD.md`), or a folder of spec docs (`docs/`).
   - **Available agents**: a YAML/JSON roster (`--agents`), free text (`--agents-text`), and/or environment discovery (`--discover`).

2. **Run the planner** (offline deterministic mode works without API keys; `--provider auto` uses any available Anthropic/OpenAI/Gemini key for semantic refinement):
   ```bash
   mas-architect plan <idea-or-path> \
     --agents roster.yaml \
     --discover \
     --repo . \
     --critique \
     --format md \
     --scaffold ./mas-scaffold
   ```
   Or with a free-text roster:
   ```bash
   mas-architect plan "Build a multi-tenant SaaS billing dashboard in TypeScript" \
     --agents-text "Claude Opus for planning & review; Claude Sonnet for coding; Gemini Flash for read-only research" \
     --scaffold ./mas-scaffold
   ```

3. **Handle vague ideas**:
   - Inspect Section 6 (*Clarifying Questions*) of the output.
   - Ask the user the blocking (priority 1) questions, save their answers into an `overrides.yaml` file (or pass `--interactive`), and re-run `mas-architect plan ... --overrides overrides.yaml`.

4. **Review & hand off**:
   - Present the Mermaid diagram, architecture rationale, agent assignments with autonomy gates, and framework justification.
   - Point the user to the generated scaffold directory (`mas.yaml`, `SPEC.md`, `PLAN.md`, `DECISIONS.md`, `prompts/`, and `main.py` or `AGENTS.md` + `worktrees.sh`).
