"""Shared scaffold helpers, safe file writers, custom-region preservation, and Markdown docs."""
from __future__ import annotations

import os
import re
from pathlib import Path

from ..knowledge import ARCHITECTURES, FRAMEWORKS
from ..models import Assignment, Blueprint
from ..render import render_mermaid

CUSTOM_START = "<!-- masarch:custom:start -->"
CUSTOM_END = "<!-- masarch:custom:end -->"
_CUSTOM_RE = re.compile(
    re.escape(CUSTOM_START) + r"(.*?)" + re.escape(CUSTOM_END),
    re.S,
)

_DEFAULT_PROVIDER_MODELS = {
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-4.1-mini",
    "google": "gemini-2.5-flash",
}

SCAFFOLD_GITIGNORE = """__pycache__/
*.py[cod]
.venv/
venv/
.env
.env.*
!.env.example
node_modules/
dist/
.pytest_cache/
"""

SCAFFOLD_DOCKERIGNORE = """.git
.env
.env.*
!.env.example
__pycache__/
*.py[cod]
.venv/
venv/
node_modules/
dist/
.pytest_cache/
"""


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in s.lower()).strip("_") or "node"


def _effective_writes(a: Assignment) -> bool:
    """Only grant write authority when both the role requires writes and an assigned agent allows writes."""
    return bool(a.role.writes and a.agent is not None and a.agent.source != "missing" and a.agent.can_write)


def _safe_header(s: str) -> str:
    """Sanitize a string for safe interpolation inside Python docstrings or single-line comments."""
    cleaned = " ".join(s.splitlines()).strip()
    cleaned = cleaned.replace('"""', "'''").replace("'''", "'").replace("\\", "/")
    return cleaned[:160]


def extract_custom_block(existing_text: str) -> str | None:
    """Extract user-authored content inside ``<!-- masarch:custom:start/end -->``, if non-default."""
    m = _CUSTOM_RE.search(existing_text)
    return m.group(1) if m else None


def merge_custom_block(new_text: str, existing_text: str) -> str:
    """Splice existing ``<!-- masarch:custom -->`` block into ``new_text`` during sync."""
    preserved = extract_custom_block(existing_text)
    if preserved is None or CUSTOM_START not in new_text:
        return new_text
    replacement = f"{CUSTOM_START}{preserved}{CUSTOM_END}"
    return _CUSTOM_RE.sub(lambda _: replacement, new_text, count=1)


def strip_custom_block(text: str) -> str:
    """Normalize away custom-region content when checking whether managed sections drifted."""
    return _CUSTOM_RE.sub(f"{CUSTOM_START}\n{CUSTOM_END}", text)


def _safe_write(root: Path, rel: str, content: str, mode: int = 0o644) -> str:
    """Write ``rel`` strictly inside ``root``, refusing path traversal and symlinks."""
    if root.exists() and root.is_symlink():
        raise ValueError(f"Refusing to write scaffold into symlinked directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve()

    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts or not rel_path.parts:
        raise ValueError(f"Unsafe relative scaffold path: {rel!r}")

    cur = root
    for part in rel_path.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing to traverse symlink inside scaffold directory: {cur}")
        cur.mkdir(exist_ok=True)

    target = cur / rel_path.parts[-1]
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink inside scaffold directory: {target}")
    if not target.parent.resolve().is_relative_to(root_resolved):
        raise ValueError(f"Scaffold path escapes output directory: {target}")

    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target, flags, mode)
    fh_owned = False
    try:
        os.fchmod(fd, mode)
        fh = os.fdopen(fd, "w", encoding="utf-8")
        fh_owned = True
        with fh:
            fh.write(content)
    except BaseException:
        if not fh_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    return str(rel_path)


def _normalize_model_id(agent, framework: str = "langgraph") -> str:
    """Return a valid provider/model slug for live framework execution."""
    if agent is None:
        raw, prov = "", "anthropic"
    else:
        raw = (agent.model or agent.name or "").strip()
        prov = (agent.provider or "").lower()
    if prov not in _DEFAULT_PROVIDER_MODELS:
        low = raw.lower()
        if any(k in low for k in ("claude", "opus", "sonnet", "haiku")):
            prov = "anthropic"
        elif any(k in low for k in ("gpt", "o1", "o3", "o4", "openai", "codex")):
            prov = "openai"
        elif any(k in low for k in ("gemini", "carbon")):
            prov = "google"
        else:
            prov = "anthropic"
    is_valid_slug = bool(raw) and " " not in raw and "(" not in raw and raw.lower() not in (
        "claude-code", "codex", "gemini-cli", "strong-model", "fast-model",
    )
    model_slug = raw if is_valid_slug else _DEFAULT_PROVIDER_MODELS[prov]
    if ":" in model_slug and prov != "local":
        prov_part, model_slug = model_slug.split(":", 1)
        prov = prov_part or prov
    if framework in ("langgraph", "pydantic_ai"):
        return f"{prov}:{model_slug}"
    if framework == "google_adk":
        return model_slug if "gemini" in model_slug.lower() else "gemini-2.5-flash"
    return model_slug


def _roles_brief(bp: Blueprint, framework: str = "pydantic_ai") -> list[dict]:
    return [
        {
            "key": _slug(a.role.key),
            "title": a.role.title,
            "agent": a.agent.name if a.agent else "default",
            "model": _normalize_model_id(a.agent, framework),
            "writes": _effective_writes(a),
            "autonomy": a.autonomy,
            "clean_context": "review" in _slug(a.role.key),
            "instructions": "; ".join(a.role.responsibilities),
        }
        for a in bp.assignments
    ]


def _spec_md(bp: Blueprint) -> str:
    sp = bp.spec
    lines = [f"# {sp.title} — Normalized Spec\n", f"## Problem\n{sp.problem}\n"]
    for heading, items in [
        ("Target Users", sp.target_users),
        ("Goals", sp.goals),
        ("Features", sp.features),
        ("Non-Functional Requirements", sp.non_functional),
        ("Out of Scope", sp.out_of_scope),
        ("Acceptance Criteria", sp.acceptance_criteria),
        ("Assumptions", sp.assumptions),
    ]:
        if items:
            lines.append(f"## {heading}")
            lines += [f"- {i}" for i in items]
            lines.append("")
    return "\n".join(lines)


def _plan_md(bp: Blueprint) -> str:
    lines = [
        f"# PLAN — {bp.spec.title}",
        "",
        "> Shared blackboard owned by the orchestrator. Update this file as tasks move.",
        "",
        "## Approval Gate",
        "- [ ] Human approved architecture, roles and task list below",
        "",
        "## Tasks",
    ]
    for i, feat in enumerate(bp.spec.features[:10], 1):
        lines.append(f"- [ ] **T{i}:** {feat}")
    lines += ["", "## Global Gates"] + [f"- {g}" for g in bp.global_gates] + [""]
    return "\n".join(lines)


def _decisions_md(bp: Blueprint) -> str:
    arch = bp.architecture
    fw = bp.framework
    return "\n".join([
        f"# Architecture Decisions — {bp.spec.title}",
        "",
        f"## ADR-001: MAS Topology — {arch.name}",
        f"- **Score:** {arch.score:.0f}",
        f"- **Overlays:** {', '.join(bp.overlays) or 'none'}",
        "- **Reasons:** " + ("; ".join(arch.reasons) or "—"),
        "",
        f"## ADR-002: Framework — {fw.name}",
        f"- **Score:** {fw.score:.0f}",
        "- **Reasons:** " + ("; ".join(fw.reasons) or "—"),
        "",
    ])


def build_role_prompts_map(bp: Blueprint) -> dict[str, str]:
    """Return ``{rel_path: markdown_content}`` for per-role prompt files."""
    prompts: dict[str, str] = {}
    for a in bp.assignments:
        safe_key = _slug(a.role.key)
        ag = a.agent.name if a.agent else "Unassigned"
        can_write = _effective_writes(a)
        rw = "You MAY modify files on your assigned branch." if can_write else "You are READ-ONLY. Do NOT modify repository files."
        extra = ("\nIMPORTANT: You are a clean-context reviewer. Inspect ONLY the diff and SPEC.md; "
                 "do not rely on the writer's reasoning history.\n") if "review" in safe_key else ""
        content = "\n".join([
            f"# Role: {a.role.title}",
            f"- Assigned agent: `{ag}`",
            f"- Autonomy: `{a.autonomy_label}`",
            f"- Write policy: {rw}",
            extra,
            "## Responsibilities",
            *[f"- {r}" for r in a.role.responsibilities],
            "",
            "## Approval Gates",
            *[f"- {g}" for g in a.gates],
            "",
            "## Shared Context Files",
            "- Read `SPEC.md`, `PLAN.md`, and `DECISIONS.md` before acting.",
            "",
            "## Project-Specific Instructions",
            CUSTOM_START,
            "<!-- Add custom domain rules or tool hints here; preserved across `mas-architect sync` -->",
            CUSTOM_END,
            "",
        ])
        prompts[f"prompts/{safe_key}.md"] = content
    return prompts


def _env_example(bp: Blueprint) -> str:
    providers = {a.provider for a in bp.roster if a.provider}
    lines = ["# Environment variables required by your configured MAS roster", ""]
    if "anthropic" in providers or not providers:
        lines.append("ANTHROPIC_API_KEY=")
    if "openai" in providers:
        lines.append("OPENAI_API_KEY=")
    if "google" in providers:
        lines.append("GEMINI_API_KEY=")
    if "openrouter" in providers:
        lines.append("OPENROUTER_API_KEY=")
    if "local" in providers:
        lines.append("OLLAMA_HOST=http://127.0.0.1:11434")
    lines.append("# Optional override for all roles in live framework runs:")
    lines.append("# MAS_DEFAULT_MODEL=anthropic:claude-sonnet-4-5")
    return "\n".join(lines) + "\n"


def _scaffold_dockerfile(fw_key: str) -> str:
    if fw_key == "mastra":
        return "\n".join([
            "FROM node:22-slim",
            "WORKDIR /app",
            "COPY package.json ./",
            "RUN npm install",
            "COPY --chown=node:node . .",
            "USER node",
            'CMD ["npm", "run", "dry-run"]',
            "",
        ])
    return "\n".join([
        "FROM python:3.12-slim",
        "RUN useradd --create-home --uid 10001 appuser",
        "WORKDIR /app",
        "COPY --chown=appuser:appuser . .",
        "RUN if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi",
        "USER appuser",
        'CMD ["python", "main.py", "--dry-run"]',
        "",
    ])


def _scaffold_readme(bp: Blueprint, has_main_py: bool) -> str:
    fw_key = bp.framework.key
    fw_info = FRAMEWORKS[fw_key]
    readme = [
        f"# {bp.spec.title} — MAS Scaffold",
        "",
        f"- **Architecture:** {ARCHITECTURES[bp.architecture.key].name}",
        f"- **Overlays:** {', '.join(bp.overlays) or 'none'}",
        f"- **Framework:** {fw_info.name}",
        "",
        "## Topology",
        "```mermaid",
        render_mermaid(bp),
        "```",
        "",
        "## Quickstart",
        "1. Copy `.env.example` to `.env` and fill in your API key(s).",
        "2. Review `SPEC.md` and `PLAN.md` (and check off the human approval gate).",
        "3. Inspect declarative config in `mas.yaml` and per-role prompts in `prompts/`.",
    ]
    if fw_info.pip:
        readme.append("4. Install dependencies: `pip install -r requirements.txt`")
    if has_main_py:
        readme.append("5. Dry-run the topology locally: `python main.py --dry-run`")
    elif fw_key == "mastra":
        readme.append("4. Install & dry-run: `npm install && npm run dry-run`")
    elif fw_key == "cli_orchestration":
        readme.append("4. Share `AGENTS.md` / `.claude/agents/` / `.agents/skills/` with your coding agents and run `./worktrees.sh` to isolate writer branches.")
    readme.extend([
        "",
        "## Day-2 Governance Commands",
        "- Validate architecture, privilege invariants & drift: `mas-architect validate .`",
        "- Preview changes after editing `mas.yaml`: `mas-architect diff .`",
        "- Apply updates while preserving custom prompt blocks: `mas-architect sync .`",
    ])
    if fw_info.docs:
        readme.append(f"\nFramework docs: {fw_info.docs}")
    readme.append("")
    return "\n".join(readme)
