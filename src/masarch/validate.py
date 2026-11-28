"""Static governance, MAST failure-mode, privilege, and drift validator for MAS setups.

Evaluates a ``mas.yaml`` file or scaffold directory across four rule families:
  1. MAST Structural & Termination Rules (MAS001..MAS006)
  2. Privilege & Human-Gate Invariants (MAS007..MAS010)
  3. Scaffold, Prompt & SKILL.md Integrity (MAS011..MAS012)
  4. Live Repository vs. Config Drift (MAS013)

Emits human-readable text, JSON, or SARIF 2.1.0 for GitHub Code Scanning.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .intake import MAX_CONFIG_BYTES, inspect_repo, read_bounded_file, safe_yaml_load
from .models import Blueprint, Level, to_dict
from .scaffold import compile_scaffold_files, strip_custom_block
from .schema import load_mas_yaml


@dataclass
class ValidationFinding:
    rule_id: str
    severity: str       # "error" | "warning" | "note"
    category: str       # "mast" | "privilege" | "integrity" | "repo_drift"
    message: str
    file: str = "mas.yaml"
    remediation: str = ""


RULE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "MAS001": ("Writer-Reviewer Monoculture", "Writer and reviewer roles share the same model/agent, risking correlated blind spots."),
    "MAS002": ("Missing Clean-Context Reviewer", "Multi-role code architecture omits a clean-context reviewer role."),
    "MAS003": ("Unbounded Review/Cycle Loop", "Generator-verifier loop lacks a positive bounded max_review_rounds cap."),
    "MAS004": ("Parallel Writers on Coupled Codebase", "Multiple writing roles are configured despite high project coupling."),
    "MAS005": ("Oversubscribed Agent Concurrency", "Role slot assignments exceed an agent's max_parallel limit."),
    "MAS006": ("Unassigned or Missing Roster Agent", "A role has no assigned agent or references an agent absent from roster."),
    "MAS007": ("Read-Only Agent on Writing Role", "An agent with can_write=false is assigned to a writing role."),
    "MAS008": ("Missing Security Auditor on High-Risk Project", "High-risk or regulated project lacks a dedicated security/compliance reviewer."),
    "MAS009": ("Excessive Writer Autonomy on High-Risk Project", "Writing role exceeds L2 Gated autonomy on a high-risk or regulated project."),
    "MAS010": ("Missing Global Plan or Merge Gate", "Global safety gates omit plan approval or PR merge approval."),
    "MAS011": ("Scaffold / Prompt Drift", "Generated scaffold or role prompt file has drifted from mas.yaml."),
    "MAS012": ("Invalid SKILL.md Frontmatter", "An Agent Skill SKILL.md file has malformed YAML frontmatter or missing name/description."),
    "MAS013": ("Repository vs. Config Drift", "Live --repo languages, components, or compliance markers diverge from mas.yaml."),
}


def _check_skill_files(root_dir: Path) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    if not root_dir.is_dir():
        return findings
    for dirpath, dirs, files in os.walk(root_dir, followlinks=False):
        cur = Path(dirpath)
        dirs[:] = [d for d in dirs if d not in {".git", "node_modules", ".venv", "venv"} and not (cur / d).is_symlink()]
        for fname in files:
            if fname != "SKILL.md":
                continue
            sp = cur / fname
            if sp.is_symlink():
                continue
            rel = str(sp.relative_to(root_dir))
            try:
                txt = read_bounded_file(sp, MAX_CONFIG_BYTES, allow_symlink=False)
            except (OSError, ValueError) as e:
                findings.append(ValidationFinding("MAS012", "error", "integrity", f"Unreadable SKILL.md ({e})", rel))
                continue
            if not txt.startswith("---\n"):
                findings.append(ValidationFinding(
                    "MAS012", "error", "integrity",
                    "SKILL.md is missing leading YAML frontmatter ('---').",
                    rel, "Add YAML frontmatter with 'name' and 'description' keys.",
                ))
                continue
            end_idx = txt.find("\n---", 4)
            if end_idx == -1:
                findings.append(ValidationFinding(
                    "MAS012", "error", "integrity",
                    "SKILL.md has unclosed YAML frontmatter.",
                    rel, "Close frontmatter with '---' on its own line.",
                ))
                continue
            fm_raw = txt[4:end_idx]
            try:
                fm = safe_yaml_load(fm_raw, max_bytes=16_384)
            except Exception as e:
                findings.append(ValidationFinding(
                    "MAS012", "error", "integrity",
                    f"SKILL.md frontmatter failed YAML parse: {e}",
                    rel, "Fix YAML syntax in SKILL.md frontmatter.",
                ))
                continue
            if not isinstance(fm, dict) or not fm.get("name") or not fm.get("description"):
                findings.append(ValidationFinding(
                    "MAS012", "error", "integrity",
                    "SKILL.md frontmatter must define non-empty 'name' and 'description'.",
                    rel, "Provide both 'name' and 'description' in SKILL.md frontmatter.",
                ))
    return findings


def validate_target(
    target: str | Path = ".",
    *,
    repo_path: str | Path | None = None,
    check_drift: bool = True,
) -> tuple[Blueprint, list[ValidationFinding]]:
    """Run all validation rules against ``target`` (``mas.yaml`` or scaffold directory)."""
    p = Path(target).expanduser()
    scaffold_dir = p if p.is_dir() else p.parent
    mas_rel = "mas.yaml" if p.is_dir() else p.name

    bp, raw_mas, _lock = load_mas_yaml(p)
    findings: list[ValidationFinding] = []
    is_code = any(t != "research" for t in bp.profile.project_types) or not bp.profile.project_types
    is_high_risk = bp.profile.risk == Level.HIGH or bool(bp.profile.compliance)

    writers = [a for a in bp.assignments if a.role.writes]
    reviewers = [a for a in bp.assignments if ("review" in a.role.key or "qa" in a.role.key) and not a.role.writes]

    # --- 1. MAST Structural & Termination Rules ---
    for a in bp.assignments:
        if a.agent is None:
            findings.append(ValidationFinding(
                "MAS006", "error" if a.role.writes else "warning", "mast",
                f"Role '{a.role.title}' ({a.role.key}) has no assigned agent.",
                mas_rel, "Assign a qualified agent from 'roster' in mas.yaml.",
            ))
        elif a.agent.source == "missing":
            findings.append(ValidationFinding(
                "MAS006", "error", "mast",
                f"Role '{a.role.title}' references unknown agent '{a.agent.name}' not present in roster.",
                mas_rel, f"Add '{a.agent.name}' to 'roster:' or update role '{a.role.key}'.",
            ))

    writer_agents = {w.agent.name for w in writers if w.agent and w.agent.source != "missing"}
    for rev in reviewers:
        if rev.agent and rev.agent.name in writer_agents:
            findings.append(ValidationFinding(
                "MAS001", "warning", "mast",
                f"Reviewer '{rev.role.title}' uses the same agent ('{rev.agent.name}') as a writer (monoculture risk).",
                mas_rel, "Assign a distinct model/provider to the reviewer or enforce strict clean-context isolation.",
            ))

    if is_code and bp.architecture.key != "swarm" and not reviewers and len(bp.assignments) >= 2:
        findings.append(ValidationFinding(
            "MAS002", "warning", "mast",
            "Code project MAS has no clean-context reviewer role (MAST weak-verification failure mode).",
            mas_rel, "Add 'generator_verifier' to overlays and a read-only reviewer role.",
        ))

    arch_raw = raw_mas.get("architecture", {}) if isinstance(raw_mas.get("architecture"), dict) else {}
    if "generator_verifier" in bp.overlays and "max_review_rounds" in arch_raw:
        try:
            max_rounds = int(arch_raw.get("max_review_rounds", 2))
        except (TypeError, ValueError):
            max_rounds = 0
        if max_rounds <= 0 or max_rounds > 5:
            findings.append(ValidationFinding(
                "MAS003", "error" if max_rounds <= 0 else "warning", "mast",
                f"Review loop max_review_rounds={arch_raw.get('max_review_rounds')!r} is unbounded or excessive (MAST step-repetition / non-termination risk).",
                mas_rel, "Set architecture.max_review_rounds between 1 and 3 (recommended: 2).",
            ))

    code_writers = [w for w in writers if w.role.key != "devops"]
    if bp.profile.coupling == Level.HIGH and len(code_writers) > 1:
        findings.append(ValidationFinding(
            "MAS004", "warning", "mast",
            f"{len(code_writers)} parallel code writers configured on a high-coupling project.",
            mas_rel, "Consolidate to a single writer role or isolate modules cleanly before parallelizing.",
        ))

    usage: dict[str, int] = {}
    roster_by_name = {ag.name: ag for ag in bp.roster}
    for a in bp.assignments:
        if a.agent and a.agent.name in roster_by_name:
            usage[a.agent.name] = usage.get(a.agent.name, 0) + a.role.count
    for ag_name, count in usage.items():
        cap = roster_by_name[ag_name].max_parallel
        if count > cap:
            findings.append(ValidationFinding(
                "MAS005", "warning", "mast",
                f"Agent '{ag_name}' is assigned across {count} role slots but max_parallel={cap}.",
                mas_rel, "Serialize tasks in PLAN.md or increase max_parallel in roster.",
            ))

    # --- 2. Privilege & Gate Invariants ---
    for w in writers:
        if w.agent and w.agent.source != "missing" and not w.agent.can_write:
            findings.append(ValidationFinding(
                "MAS007", "error", "privilege",
                f"Read-only agent '{w.agent.name}' (can_write=false) is assigned to writing role '{w.role.title}'.",
                mas_rel, "Assign an agent with can_write=true or mark the role writes=false.",
            ))
        if is_high_risk and w.autonomy > 2:
            findings.append(ValidationFinding(
                "MAS009", "error", "privilege",
                f"Writing role '{w.role.title}' has autonomy L{w.autonomy} (> L2) on a high-risk/regulated project.",
                mas_rel, "Cap writer autonomy at 1 or 2 so human approval gates remain enforced.",
            ))

    if is_high_risk and is_code:
        has_sec = any("security" in a.role.key for a in bp.assignments)
        if not has_sec:
            findings.append(ValidationFinding(
                "MAS008", "error", "privilege",
                f"High-risk/compliance project ({', '.join(bp.profile.compliance) or 'risk=high'}) lacks a security auditor role.",
                mas_rel, "Add a read-only 'security' or 'security_auditor' role with distinct_from writer roles.",
            ))

    gates_joined = " ".join(bp.global_gates).lower()
    if "plan" not in gates_joined:
        findings.append(ValidationFinding(
            "MAS010", "warning", "privilege",
            "Global gates do not include a human Plan approval gate before code writes.",
            mas_rel, "Add a Plan gate to global_gates in mas.yaml.",
        ))
    if is_high_risk and "merge" not in gates_joined:
        findings.append(ValidationFinding(
            "MAS010", "error", "privilege",
            "High-risk project global_gates omit a human PR merge gate.",
            mas_rel, "Add a Merge gate requiring human PR approval before merging to main.",
        ))

    # --- 3. Scaffold, Prompt & Skill Integrity ---
    if p.is_dir():
        findings.extend(_check_skill_files(scaffold_dir))
        if check_drift:
            expected_files, _ = compile_scaffold_files(bp, include_mas_yaml=False, include_stateful_docs=False)
            # Check critical managed artifacts (prompts, main.py / src/index.ts / AGENTS.md)
            for rel, exp_content in expected_files.items():
                if rel in ("BLUEPRINT.md", "DECISIONS.md", "README.md", ".env.example", ".gitignore", ".dockerignore", "Dockerfile"):
                    continue
                disk_path = scaffold_dir / rel
                if not disk_path.exists():
                    findings.append(ValidationFinding(
                        "MAS011", "warning", "integrity",
                        f"Expected scaffold file '{rel}' is missing for current mas.yaml.",
                        rel, "Run `mas-architect sync` to materialize missing role/framework files.",
                    ))
                    continue
                if disk_path.is_symlink():
                    findings.append(ValidationFinding(
                        "MAS011", "error", "integrity",
                        f"Managed scaffold path '{rel}' is a symlink.",
                        rel, "Replace the symlink with a regular file.",
                    ))
                    continue
                disk_text = read_bounded_file(disk_path, MAX_CONFIG_BYTES * 2, allow_symlink=False)
                if strip_custom_block(disk_text).strip() != strip_custom_block(exp_content).strip():
                    findings.append(ValidationFinding(
                        "MAS011", "warning", "integrity",
                        f"Managed file '{rel}' has drifted from mas.yaml.",
                        rel, "Run `mas-architect diff` to inspect changes or `mas-architect sync` to reconcile.",
                    ))

    # --- 4. Live Repo-vs-Config Drift ---
    if repo_path is not None:
        live = inspect_repo(str(repo_path))
        live_langs = set(live.get("languages", []))
        cfg_langs = set(bp.profile.languages)
        new_langs = sorted(live_langs - cfg_langs)
        if new_langs and cfg_langs:
            findings.append(ValidationFinding(
                "MAS013", "warning", "repo_drift",
                f"Repository contains language(s) not reflected in mas.yaml: {', '.join(new_langs)}.",
                mas_rel, "Update project.languages in mas.yaml or re-run `mas-architect plan --repo .`.",
            ))
        live_comp = set(live.get("compliance", []))
        missing_comp = sorted(live_comp - set(bp.profile.compliance))
        if missing_comp:
            findings.append(ValidationFinding(
                "MAS013", "error", "repo_drift",
                f"Repository docs reference compliance standard(s) missing from mas.yaml: {', '.join(missing_comp)}.",
                mas_rel, "Add the compliance standard(s) to project.compliance in mas.yaml and run `mas-architect sync`.",
            ))
        if live.get("risk") == "high" and bp.profile.risk != Level.HIGH:
            findings.append(ValidationFinding(
                "MAS013", "warning", "repo_drift",
                "Repository manifests indicate high-risk dependencies (e.g. payments/compliance), but mas.yaml has risk != high.",
                mas_rel, "Set project.risk: high in mas.yaml.",
            ))

    return bp, findings


def render_validation_text(bp: Blueprint, findings: list[ValidationFinding]) -> str:
    errors = sum(1 for f in findings if f.severity == "error")
    warns = sum(1 for f in findings if f.severity == "warning")
    status = "PASSED" if errors == 0 and warns == 0 else ("PASSED WITH WARNINGS" if errors == 0 else "FAILED")
    lines = [
        f"MAS Validation [{status}] — {bp.spec.title} ({bp.architecture.name} / {bp.framework.name})",
        f"Summary: {errors} error(s), {warns} warning(s) across {len(bp.assignments)} role(s).",
    ]
    if not findings:
        lines.append("  All MAST, privilege, gate, and scaffold integrity checks passed.")
        return "\n".join(lines)
    lines.append("")
    for f in findings:
        icon = "ERROR" if f.severity == "error" else ("WARN" if f.severity == "warning" else "NOTE")
        lines.append(f"  [{icon}] {f.rule_id} ({f.file}): {f.message}")
        if f.remediation:
            lines.append(f"          Fix: {f.remediation}")
    return "\n".join(lines)


def render_validation_json(bp: Blueprint, findings: list[ValidationFinding]) -> str:
    errors = sum(1 for f in findings if f.severity == "error")
    warns = sum(1 for f in findings if f.severity == "warning")
    payload = {
        "valid": errors == 0,
        "error_count": errors,
        "warning_count": warns,
        "project": bp.spec.title,
        "architecture": bp.architecture.key,
        "framework": bp.framework.key,
        "findings": [to_dict(f) for f in findings],
    }
    return json.dumps(payload, indent=2)


def render_validation_sarif(findings: list[ValidationFinding]) -> str:
    """Render findings as OASIS SARIF 2.1.0 for GitHub Code Scanning upload."""
    rules_used: list[dict[str, Any]] = []
    seen_rules: set[str] = set()
    results: list[dict[str, Any]] = []

    sarif_level = {"error": "error", "warning": "warning", "note": "note"}
    for f in findings:
        if f.rule_id not in seen_rules:
            seen_rules.add(f.rule_id)
            short_desc, full_desc = RULE_DESCRIPTIONS.get(f.rule_id, (f.rule_id, f.message))
            rules_used.append({
                "id": f.rule_id,
                "name": short_desc.replace(" ", ""),
                "shortDescription": {"text": short_desc},
                "fullDescription": {"text": full_desc},
                "help": {"text": f.remediation or full_desc},
            })
        results.append({
            "ruleId": f.rule_id,
            "level": sarif_level.get(f.severity, "warning"),
            "message": {"text": f.message + (f" Remediation: {f.remediation}" if f.remediation else "")},
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": {"uri": f.file},
                    "region": {"startLine": 1},
                }
            }],
        })

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "mas-architect",
                    "version": __version__,
                    "informationUri": "https://github.com/Pokegodalden/mas-architect",
                    "rules": rules_used,
                }
            },
            "results": results,
        }],
    }
    return json.dumps(sarif, indent=2)


__all__ = [
    "RULE_DESCRIPTIONS",
    "ValidationFinding",
    "render_validation_json",
    "render_validation_sarif",
    "render_validation_text",
    "validate_target",
]
