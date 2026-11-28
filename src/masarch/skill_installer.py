"""Install the ``mas-architect`` Agent Skill into popular coding-agent hosts."""
from __future__ import annotations

from pathlib import Path

from .scaffold.common import _safe_write

SKILL_MARKDOWN = """---
name: mas-architect
description: Design, lint, diff, and sync Multi-Agent System (MAS) blueprints and scaffolds from any project idea or brownfield repository. Outputs architecture rationale, Mermaid/HTML topology, role assignments, autonomy/approval gates, concrete token & USD cost estimates, SARIF/MAST validation, and runnable scaffolds.
---

# mas-architect Skill

Use this skill whenever the user wants to:
1. Plan, design, or scaffold a multi-agent system (`plan`).
2. Audit or lint an existing `mas.yaml`, `AGENTS.md`, or `SKILL.md` setup for MAST failure modes, privilege leaks, or repo drift (`validate`).
3. Preview or safely apply updates after editing `mas.yaml` (`diff` / `sync`).

## Invoking the CLI (Installed or Zero-Install Fallback)
Run `mas-architect ...` directly if on `PATH`; otherwise run `uvx --from mas-architect mas-architect ...` or `pipx run mas-architect ...`.

## Day-1 Workflow: Plan & Scaffold

1. **Gather inputs** from the user's prompt and workspace (`PRD.md`, `docs/`, `--repo .`, roster YAML or `--agents-text`).
2. **Generate blueprint & scaffold**:
   ```bash
   mas-architect plan <idea-or-path> \\
     --agents roster.yaml \\
     --discover \\
     --repo . \\
     --critique \\
     --format md \\
     --scaffold ./mas-scaffold
   ```
   *(Pass `--format html -o blueprint.html` when the user wants a rich interactive visual dashboard.)*
3. **Handle vague ideas**: Ask blocking clarifying questions from Section 6, save answers into `overrides.yaml` (or use `--interactive`), and re-run with `--overrides overrides.yaml`.

## Day-2+ Workflow: Validate, Diff & Sync

1. **Validate MAST & privilege invariants** (locally or in CI):
   ```bash
   mas-architect validate ./mas-scaffold --repo .
   mas-architect validate ./mas-scaffold --format sarif -o mas-results.sarif
   ```
2. **Evolve `mas.yaml` safely**:
   - Edit the concise declarative `mas.yaml` (roles, models, autonomy, overlays, framework).
   - Preview changes without touching user-edited files:
     ```bash
     mas-architect diff ./mas-scaffold
     ```
   - Apply updates (preserving `<!-- masarch:custom -->` sections inside `prompts/*.md` and `AGENTS.md`):
     ```bash
     mas-architect sync ./mas-scaffold
     ```
"""

# Target name -> (workspace_rel_dir, global_home_rel_dir)
HOST_SKILL_PATHS: dict[str, tuple[str, str]] = {
    "agents": (".agents/skills", ".agents/skills"),
    "antigravity": (".gemini/skills", ".gemini/skills"),
    "gemini": (".gemini/skills", ".gemini/skills"),
    "claude": (".claude/skills", ".claude/skills"),
    "codex": (".codex/skills", ".codex/skills"),
    "cursor": (".cursor/skills", ".cursor/skills"),
}


def install_skill(
    target: str = "agents",
    *,
    dest_root: str | Path | None = None,
    global_install: bool = False,
) -> list[str]:
    """Install ``SKILL.md`` for ``target`` (or ``all``) and return written file paths."""
    targets = list(HOST_SKILL_PATHS) if target == "all" else [target]
    unknown = [t for t in targets if t not in HOST_SKILL_PATHS]
    if unknown:
        raise ValueError(f"Unknown skill target(s): {', '.join(unknown)}; choose from {', '.join([*HOST_SKILL_PATHS, 'all'])}")

    base = Path.home() if global_install else Path(dest_root or ".").expanduser().resolve()
    written: list[str] = []
    seen_dirs: set[str] = set()

    for t in targets:
        ws_rel, home_rel = HOST_SKILL_PATHS[t]
        rel_dir = home_rel if global_install else ws_rel
        if rel_dir in seen_dirs:
            continue
        seen_dirs.add(rel_dir)
        rel_file = f"{rel_dir}/mas-architect/SKILL.md"
        _safe_write(base, rel_file, SKILL_MARKDOWN)
        written.append(str(base / rel_file))

    return written


__all__ = ["HOST_SKILL_PATHS", "SKILL_MARKDOWN", "install_skill"]
