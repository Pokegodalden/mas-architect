"""Modular runnable scaffold compiler for all 10 MAS targets."""
from __future__ import annotations

from pathlib import Path

from ..knowledge import FRAMEWORKS
from ..models import Blueprint
from ..render import render_markdown
from ..schema import LOCK_FILENAME, render_declarative_yaml, render_lock_json, sha256_text
from .cli_agents import build_cli_orchestration_map
from .common import (
    CUSTOM_END,
    CUSTOM_START,
    SCAFFOLD_DOCKERIGNORE,
    SCAFFOLD_GITIGNORE,
    _decisions_md,
    _effective_writes,
    _env_example,
    _normalize_model_id,
    _plan_md,
    _roles_brief,
    _safe_header,
    _safe_write,
    _scaffold_dockerfile,
    _scaffold_readme,
    _slug,
    _spec_md,
    build_role_prompts_map,
    extract_custom_block,
    merge_custom_block,
    strip_custom_block,
)
from .sdk_python import (
    _claude_agent_sdk_code,
    _crewai_code,
    _google_adk_code,
    _langgraph_code,
    _ms_agent_framework_code,
    _openai_agents_code,
    _plain_python_code,
    _pydantic_ai_code,
)
from .sdk_ts import build_mastra_files_map


def compile_scaffold_files(
    bp: Blueprint,
    *,
    include_mas_yaml: bool = True,
    include_stateful_docs: bool = True,
) -> tuple[dict[str, str], set[str]]:
    """Compile a ``Blueprint`` in memory into ``(files_map, executable_rel_paths)``.

    Used by ``generate_scaffold``, ``validate`` (drift detection), ``diff``, and ``sync``.
    """
    files: dict[str, str] = {}
    executables: set[str] = set()

    if include_mas_yaml:
        files["mas.yaml"] = render_declarative_yaml(bp)
    files["BLUEPRINT.md"] = render_markdown(bp)
    if include_stateful_docs:
        files["SPEC.md"] = _spec_md(bp)
        files["PLAN.md"] = _plan_md(bp)
    files["DECISIONS.md"] = _decisions_md(bp)
    files[".env.example"] = _env_example(bp)
    files[".gitignore"] = SCAFFOLD_GITIGNORE
    files.update(build_role_prompts_map(bp))

    fw_key = bp.framework.key
    fw_info = FRAMEWORKS[fw_key]

    if fw_key == "langgraph":
        files["main.py"] = _langgraph_code(bp)
        files["requirements.txt"] = "langgraph>=0.3\nlangchain>=0.3\n"
    elif fw_key == "crewai":
        files["main.py"] = _crewai_code(bp)
        files["requirements.txt"] = "crewai>=0.100\n"
    elif fw_key == "openai_agents":
        files["main.py"] = _openai_agents_code(bp)
        files["requirements.txt"] = "openai-agents>=0.1\n"
    elif fw_key == "pydantic_ai":
        files["main.py"] = _pydantic_ai_code(bp)
        files["requirements.txt"] = "pydantic-ai>=0.1\n"
    elif fw_key == "claude_agent_sdk":
        files["main.py"] = _claude_agent_sdk_code(bp)
        files["requirements.txt"] = "claude-agent-sdk>=0.1\n"
    elif fw_key == "google_adk":
        files["main.py"] = _google_adk_code(bp)
        files["requirements.txt"] = "google-adk>=0.1\n"
    elif fw_key == "ms_agent_framework":
        files["main.py"] = _ms_agent_framework_code(bp)
        files["requirements.txt"] = "agent-framework>=1.0\n"
    elif fw_key == "mastra":
        files.update(build_mastra_files_map(bp))
    elif fw_key == "plain_python":
        files["main.py"] = _plain_python_code(bp)
    elif fw_key == "cli_orchestration":
        cli_files, cli_exec = build_cli_orchestration_map(bp)
        files.update(cli_files)
        executables |= cli_exec
    else:
        files["main.py"] = _plain_python_code(bp)
        if fw_info.pip:
            files["requirements.txt"] = "\n".join(fw_info.pip.split()) + "\n"

    if fw_key != "cli_orchestration":
        files[".dockerignore"] = SCAFFOLD_DOCKERIGNORE
        files["Dockerfile"] = _scaffold_dockerfile(fw_key)

    files["README.md"] = _scaffold_readme(bp, has_main_py=("main.py" in files))
    return files, executables


def generate_scaffold(bp: Blueprint, out_dir: str | Path) -> list[str]:
    """Write the full scaffold (including ``mas.yaml`` and ``mas.lock.json``) into ``out_dir``."""
    out = Path(out_dir)
    if out.exists() and out.is_symlink():
        raise ValueError(f"Refusing to write scaffold into symlinked directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    files_map, executables = compile_scaffold_files(bp, include_mas_yaml=True, include_stateful_docs=True)
    written: list[str] = []
    file_hashes: dict[str, str] = {}

    for rel, content in files_map.items():
        mode = 0o755 if rel in executables else 0o644
        written.append(_safe_write(out, rel, content, mode=mode))
        file_hashes[rel] = sha256_text(content)

    lock_text = render_lock_json(bp, file_hashes)
    written.append(_safe_write(out, LOCK_FILENAME, lock_text))
    return written


__all__ = [
    "CUSTOM_END",
    "CUSTOM_START",
    "_claude_agent_sdk_code",
    "_crewai_code",
    "_effective_writes",
    "_google_adk_code",
    "_langgraph_code",
    "_ms_agent_framework_code",
    "_normalize_model_id",
    "_openai_agents_code",
    "_plain_python_code",
    "_pydantic_ai_code",
    "_roles_brief",
    "_safe_header",
    "_safe_write",
    "_slug",
    "compile_scaffold_files",
    "extract_custom_block",
    "generate_scaffold",
    "merge_custom_block",
    "strip_custom_block",
]
