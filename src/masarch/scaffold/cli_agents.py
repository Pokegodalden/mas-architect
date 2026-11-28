"""Native coding-agent CLI configs (AGENTS.md, CLAUDE.md, GEMINI.md, .claude/agents/*.md, .agents/skills/, worktrees.sh)."""
from __future__ import annotations

from ..models import Blueprint
from .common import CUSTOM_END, CUSTOM_START, _effective_writes, _slug


def _yaml_scalar(s: str) -> str:
    cleaned = " ".join(s.replace("\x00", "").splitlines()).strip()
    escaped = cleaned.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def build_cli_orchestration_map(bp: Blueprint) -> tuple[dict[str, str], set[str]]:
    """Return ``(files_map, executable_paths)`` for native coding-agent CLI orchestration."""
    files: dict[str, str] = {}
    executables: set[str] = set()

    agents_md = [
        f"# AGENTS.md — {bp.spec.title}",
        "",
        "Shared operating rules for coding agents (Claude Code, Codex, Gemini CLI, Antigravity, Cursor) working on this repo:",
        "1. Read `SPEC.md`, `PLAN.md`, and `DECISIONS.md` before starting any task.",
        "2. **Single-writer rule:** Never edit files outside your assigned module/worktree.",
        "3. **Clean-context review:** Run the reviewer agent in a fresh session with ONLY `git diff` + `SPEC.md`.",
        "4. Respect the approval gates below.",
        "",
        "## Roles & Autonomy",
    ]
    writers: list[str] = []
    for a in bp.assignments:
        safe_key = _slug(a.role.key)
        ag = a.agent.name if a.agent else "Unassigned"
        can_write = _effective_writes(a)
        agents_md.append(f"- **{a.role.title}** (`{ag}`, `{a.autonomy_label}`): {'; '.join(a.role.responsibilities)}")
        if can_write:
            writers.append(safe_key)

        # Native Claude Code / subagent markdown definition (.claude/agents/<role>.md)
        tools_str = "Read, Edit, Write, Bash, Grep, Glob" if can_write else "Read, Grep, Glob"
        subagent_lines = [
            "---",
            f"name: {safe_key}",
            f"description: {_yaml_scalar(a.role.title + ' — ' + '; '.join(a.role.responsibilities[:2]))}",
            f"tools: {tools_str}",
            "---",
            "",
            f"# {a.role.title}",
            "",
            f"Assigned model/agent: `{ag}` | Autonomy: `{a.autonomy_label}`",
            "",
            "## Operating Instructions",
            *[f"- {r}" for r in a.role.responsibilities],
            "- Always inspect `SPEC.md`, `PLAN.md`, and `prompts/" + safe_key + ".md` before acting.",
        ]
        if "review" in safe_key:
            subagent_lines.append("- Clean-context rule: evaluate ONLY `git diff` against `SPEC.md`.")
        subagent_lines += ["", "## Approval Gates", *[f"- {g}" for g in a.gates], ""]
        files[f".claude/agents/{safe_key}.md"] = "\n".join(subagent_lines)

    agents_md += [
        "",
        "## Global Gates",
        *[f"- {g}" for g in bp.global_gates],
        "",
        "## Team Conventions",
        CUSTOM_START,
        "<!-- Add repository-specific build/test commands or rules here; preserved across `mas-architect sync` -->",
        CUSTOM_END,
        "",
    ]
    files["AGENTS.md"] = "\n".join(agents_md)

    # Host pointer files so Claude Code and Gemini CLI automatically pick up AGENTS.md + subagents
    files["CLAUDE.md"] = "\n".join([
        f"# CLAUDE.md — {bp.spec.title}",
        "",
        "Follow `@AGENTS.md`, `@SPEC.md`, and `@PLAN.md`.",
        "Role-specific subagents with least-privilege tool allowlists are defined in `.claude/agents/`.",
        "",
    ])
    files["GEMINI.md"] = "\n".join([
        f"# GEMINI.md — {bp.spec.title}",
        "",
        "Follow `AGENTS.md`, `SPEC.md`, and `PLAN.md` for role boundaries, single-writer isolation, and approval gates.",
        "Reusable multi-agent coordination workflow skill: `.agents/skills/mas-workflow/SKILL.md`.",
        "",
    ])

    # Open-standard Agent Skill (.agents/skills/mas-workflow/SKILL.md)
    skill_lines = [
        "---",
        "name: mas-workflow",
        f"description: {_yaml_scalar('Execute and verify tasks under the ' + bp.architecture.name + ' multi-agent topology for ' + bp.spec.title)}",
        "---",
        "",
        f"# MAS Coordination Skill — {bp.spec.title}",
        "",
        "Use this skill whenever coordinating or executing tasks in this repository.",
        "",
        "## Step-by-Step Protocol",
        "1. **Check `PLAN.md`:** Confirm the human approval gate is checked before starting write tasks.",
        "2. **Isolate Writers:** Run `./worktrees.sh` so each writing role works on an isolated `agent/<role>` branch.",
        "3. **Enforce Clean-Context Verification:** Spawn the reviewer in a fresh context with `git diff` + `SPEC.md` (max 2 rounds).",
        "4. **Validate Governance:** Run `mas-architect validate .` before opening or merging pull requests.",
        "",
    ]
    files[".agents/skills/mas-workflow/SKILL.md"] = "\n".join(skill_lines)

    # Hardened idempotent git worktree helper script
    wt_lines = [
        "#!/usr/bin/env bash",
        "# Create one isolated git worktree per writing role to avoid parallel edit conflicts.",
        "set -euo pipefail",
        'BASE_BRANCH="${1:-main}"',
        'if [[ "$BASE_BRANCH" == -* ]] || ! git check-ref-format --branch "$BASE_BRANCH" >/dev/null 2>&1; then',
        '  echo "Error: invalid base branch ref: $BASE_BRANCH" >&2',
        "  exit 1",
        "fi",
    ]
    for w in writers or ["coder"]:
        wt_lines.append(
            f'if [ -d "../wt-{w}" ]; then echo "Worktree ../wt-{w} already exists, skipping."; '
            f'else git worktree add -B "agent/{w}" -- "../wt-{w}" "$BASE_BRANCH"; fi'
        )
    wt_lines.append('echo "Worktrees ready."')
    files["worktrees.sh"] = "\n".join(wt_lines) + "\n"
    executables.add("worktrees.sh")

    return files, executables
