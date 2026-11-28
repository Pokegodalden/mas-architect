"""Declarative ``mas.yaml`` v1 schema and ``mas.lock.json`` lockfile codec.

Separates the concise, human-editable declarative architecture spec (``mas.yaml``)
from computed scorecards, rationale, and SHA-256 managed-file digests
(``mas.lock.json``), while retaining backward-compatible loading of legacy
v0.2 full-Blueprint YAML dumps.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .cost import estimate_cost_details
from .engine import score_architectures, score_frameworks
from .intake import MAX_CONFIG_BYTES, read_bounded_file, safe_yaml_load
from .knowledge import ARCHITECTURES, AUTONOMY_LEVELS, FRAMEWORKS
from .models import (
    Agent,
    ArchitectureScore,
    Assignment,
    Blueprint,
    Edge,
    FrameworkScore,
    NormalizedSpec,
    ProjectProfile,
    Role,
    to_dict,
)

SCHEMA_VERSION = "1.0"
LOCK_FILENAME = "mas.lock.json"


def sha256_text(content: str) -> str:
    """Return hex SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of an on-disk regular file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blueprint_to_declarative_dict(bp: Blueprint) -> dict[str, Any]:
    """Convert a ``Blueprint`` into a clean, ~40-line human-editable mapping."""
    p = bp.profile
    project_block: dict[str, Any] = {
        "title": bp.spec.title or p.title,
        "maturity": p.maturity.value,
        "types": list(p.project_types),
        "languages": list(p.languages),
        "components": list(p.components),
        "size": p.size.value,
        "parallelizability": p.parallelizability.value,
        "coupling": p.coupling.value,
        "verifiability": p.verifiability.value,
        "risk": p.risk.value,
        "exploration": p.exploration.value,
        "budget_sensitivity": p.budget_sensitivity.value,
        "autonomy_preference": p.autonomy_preference.value,
    }
    if p.compliance:
        project_block["compliance"] = list(p.compliance)

    arch_block: dict[str, Any] = {
        "primary": bp.architecture.key,
        "overlays": list(bp.overlays),
        "framework": bp.framework.key,
        "max_review_rounds": 2 if "generator_verifier" in bp.overlays else 0,
    }

    roster_block: list[dict[str, Any]] = []
    for ag in bp.roster:
        entry: dict[str, Any] = {
            "name": ag.name,
            "kind": ag.kind,
        }
        if ag.model:
            entry["model"] = ag.model
        if ag.provider:
            entry["provider"] = ag.provider
        entry["capabilities"] = list(ag.capabilities)
        entry["strength"] = ag.strength.value
        entry["cost_tier"] = ag.cost_tier.value
        entry["can_write"] = ag.can_write
        entry["max_parallel"] = ag.max_parallel
        if ag.tools:
            entry["tools"] = list(ag.tools)
        roster_block.append(entry)

    roles_block: list[dict[str, Any]] = []
    for a in bp.assignments:
        r_entry: dict[str, Any] = {
            "key": a.role.key,
            "title": a.role.title,
            "agent": a.agent.name if a.agent else None,
            "writes": a.role.writes,
            "autonomy": a.autonomy,
        }
        if a.role.count > 1:
            r_entry["count"] = a.role.count
        if a.role.distinct_from:
            r_entry["distinct_from"] = list(a.role.distinct_from)
        if a.role.required_caps:
            r_entry["required_caps"] = list(a.role.required_caps)
        r_entry["responsibilities"] = list(a.role.responsibilities)
        r_entry["gates"] = list(a.gates)
        roles_block.append(r_entry)

    edges_block = [
        {"from": e.src, "to": e.dst, **({"label": e.label} if e.label else {})}
        for e in bp.edges
    ]

    return {
        "version": SCHEMA_VERSION,
        "project": project_block,
        "architecture": arch_block,
        "roster": roster_block,
        "roles": roles_block,
        "edges": edges_block,
        "global_gates": list(bp.global_gates),
    }


def render_declarative_yaml(bp: Blueprint) -> str:
    """Serialize ``bp`` to the concise declarative ``mas.yaml`` v1 format."""
    header = (
        "# mas.yaml — Declarative Multi-Agent System specification (mas-architect v1)\n"
        "# Edit roles, agents, autonomy, or framework here, then run:\n"
        "#   mas-architect validate .   # check MAST & privilege invariants\n"
        "#   mas-architect diff .       # preview scaffold updates\n"
        "#   mas-architect sync .       # apply updates safely\n"
    )
    return header + yaml.safe_dump(blueprint_to_declarative_dict(bp), sort_keys=False)


def build_lock_dict(bp: Blueprint, file_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    """Create the ``mas.lock.json`` payload holding computed scores & SHA-256 digests."""
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": f"mas-architect/{__version__}",
        "llm_used": bp.llm_used,
        "architecture_scores": [to_dict(s) for s in bp.architectures],
        "framework_scores": [to_dict(f) for f in bp.frameworks],
        "assignment_rationale": {
            f"{a.role.key}:{a.agent.name if a.agent else ''}": {"fit": a.fit, "rationale": list(a.rationale)}
            for a in bp.assignments
        },
        "cost_profile": bp.cost_profile,
        "warnings": list(bp.warnings),
        "spec": to_dict(bp.spec),
        "files": dict(sorted((file_hashes or {}).items())),
    }


def render_lock_json(bp: Blueprint, file_hashes: dict[str, str] | None = None) -> str:
    """Serialize ``mas.lock.json`` with deterministic formatting."""
    return json.dumps(build_lock_dict(bp, file_hashes), indent=2) + "\n"


def load_lock_file(scaffold_dir: Path) -> dict[str, Any]:
    """Load ``mas.lock.json`` from ``scaffold_dir`` if present, else empty dict."""
    lock_path = scaffold_dir / LOCK_FILENAME
    if not lock_path.is_file() or lock_path.is_symlink():
        return {}
    try:
        raw = read_bounded_file(lock_path, MAX_CONFIG_BYTES * 4, allow_symlink=False)
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def _parse_spec_from_lock_or_md(
    title: str,
    summary: str,
    lock_data: dict[str, Any],
    spec_md_path: Path | None,
) -> NormalizedSpec:
    from .models import Question
    spec_dict = lock_data.get("spec")
    if isinstance(spec_dict, dict):
        open_qs = [
            Question(
                id=str(q.get("id", "q")),
                text=str(q.get("text", "")),
                field=str(q.get("field", "")),
                options=dict(q.get("options", {})) if isinstance(q.get("options"), dict) else {},
                why=str(q.get("why", "")),
                priority=int(q.get("priority", 2)),
            )
            for q in spec_dict.get("open_questions", [])
            if isinstance(q, dict) and q.get("text")
        ]
        return NormalizedSpec(
            title=str(spec_dict.get("title") or title),
            problem=str(spec_dict.get("problem") or summary),
            target_users=[str(x) for x in spec_dict.get("target_users", []) if x],
            goals=[str(x) for x in spec_dict.get("goals", []) if x],
            features=[str(x) for x in spec_dict.get("features", []) if x],
            non_functional=[str(x) for x in spec_dict.get("non_functional", []) if x],
            out_of_scope=[str(x) for x in spec_dict.get("out_of_scope", []) if x],
            acceptance_criteria=[str(x) for x in spec_dict.get("acceptance_criteria", []) if x],
            assumptions=[str(x) for x in spec_dict.get("assumptions", []) if x],
            open_questions=open_qs,
        )

    features: list[str] = []
    problem = summary
    if spec_md_path and spec_md_path.is_file() and not spec_md_path.is_symlink():
        from .spec import _collect, _sections
        secs = _sections(read_bounded_file(spec_md_path, MAX_CONFIG_BYTES, allow_symlink=False))
        got_prob = _collect(secs, "problem")
        if got_prob:
            problem = " ".join(got_prob[:3])
        features = _collect(secs, "features")

    return NormalizedSpec(
        title=title,
        problem=problem or f"Deliver {title}",
        target_users=["End users", "Developers/operators"],
        goals=[f"Deliver {title}"],
        features=features or [f"Implement {title}"],
        non_functional=["Automated tests in CI"],
        out_of_scope=[],
        acceptance_criteria=["All tests and gates pass"],
        assumptions=[],
        open_questions=[],
    )


def load_mas_yaml(
    path_or_dir: str | Path,
) -> tuple[Blueprint, dict[str, Any], dict[str, Any]]:
    """Load a ``mas.yaml`` (declarative v1 or legacy v0.2 Blueprint dump).

    Returns ``(blueprint, raw_mas_dict, lock_dict)``.
    """
    target = Path(path_or_dir).expanduser()
    if target.is_dir():
        yaml_path = target / "mas.yaml"
        base_dir = target
    else:
        yaml_path = target
        base_dir = target.parent

    if not yaml_path.is_file():
        raise ValueError(f"mas.yaml not found at {yaml_path}")

    raw_text = read_bounded_file(yaml_path, MAX_CONFIG_BYTES * 2, allow_symlink=True)
    data = safe_yaml_load(raw_text, max_bytes=MAX_CONFIG_BYTES * 2)
    if not isinstance(data, dict):
        raise ValueError(f"{yaml_path}: expected a YAML mapping")

    lock_data = load_lock_file(base_dir)

    # Support legacy v0.2 full-Blueprint YAML dumps seamlessly
    if "profile" in data and "assignments" in data and "architectures" in data:
        bp = _load_legacy_blueprint_dict(data)
        return bp, data, lock_data

    proj = data.get("project")
    arch_cfg = data.get("architecture")
    if not isinstance(proj, dict) or not isinstance(arch_cfg, dict):
        raise ValueError(f"{yaml_path}: missing required 'project' or 'architecture' mapping")

    prof = ProjectProfile()
    field_map = {
        "title": proj.get("title", "Untitled project"),
        "summary": proj.get("summary", ""),
        "maturity": proj.get("maturity", "outline"),
        "project_types": proj.get("types", proj.get("project_types", [])),
        "languages": proj.get("languages", []),
        "components": proj.get("components", []),
        "size": proj.get("size", "medium"),
        "parallelizability": proj.get("parallelizability", "medium"),
        "coupling": proj.get("coupling", "medium"),
        "verifiability": proj.get("verifiability", "medium"),
        "risk": proj.get("risk", "medium"),
        "exploration": proj.get("exploration", "low"),
        "budget_sensitivity": proj.get("budget_sensitivity", "medium"),
        "autonomy_preference": proj.get("autonomy_preference", "medium"),
        "compliance": proj.get("compliance", []),
    }
    for k, v in field_map.items():
        if v is not None and v != "":
            prof.set(k, v, "user")

    roster_raw = data.get("roster", [])
    if not isinstance(roster_raw, list):
        raise ValueError(f"{yaml_path}: 'roster' must be a list of agents")
    from .roster import _normalise
    roster: list[Agent] = [_normalise(item, "roster") for item in roster_raw if isinstance(item, dict)]
    by_name = {a.name: a for a in roster}
    by_lower = {a.name.lower(): a for a in roster}

    primary_arch = str(arch_cfg.get("primary") or "orchestrator_worker").strip()
    if primary_arch not in ARCHITECTURES or not ARCHITECTURES[primary_arch].primary:
        raise ValueError(f"{yaml_path}: unknown primary architecture {primary_arch!r}")

    raw_overlays = arch_cfg.get("overlays", [])
    overlays = [str(o) for o in raw_overlays if str(o) in ARCHITECTURES] if isinstance(raw_overlays, list) else []

    fw_key = str(arch_cfg.get("framework") or "langgraph").strip()
    if fw_key not in FRAMEWORKS:
        raise ValueError(f"{yaml_path}: unknown framework {fw_key!r}")

    roles_raw = data.get("roles", [])
    if not isinstance(roles_raw, list) or not roles_raw:
        raise ValueError(f"{yaml_path}: 'roles' must be a non-empty list")

    stored_rat = lock_data.get("assignment_rationale", {})
    if not isinstance(stored_rat, dict):
        stored_rat = {}

    assignments: list[Assignment] = []
    for r_item in roles_raw:
        if not isinstance(r_item, dict):
            continue
        r_key = str(r_item.get("key") or "role").strip()
        r_title = str(r_item.get("title") or r_key).strip()
        writes = bool(r_item.get("writes", False))
        count = max(1, min(32, int(r_item.get("count", 1))))
        distinct = [str(x) for x in r_item.get("distinct_from", []) if x] if isinstance(r_item.get("distinct_from"), list) else []
        req_caps = [str(x) for x in r_item.get("required_caps", []) if x] if isinstance(r_item.get("required_caps"), list) else []
        resps = [str(x) for x in r_item.get("responsibilities", []) if x] if isinstance(r_item.get("responsibilities"), list) else []
        role = Role(
            key=r_key,
            title=r_title,
            responsibilities=resps,
            required_caps=req_caps,
            writes=writes,
            count=count,
            distinct_from=distinct,
        )
        ag_ref = r_item.get("agent")
        ag_obj: Agent | None = None
        if isinstance(ag_ref, str) and ag_ref.strip():
            ag_obj = by_name.get(ag_ref) or by_lower.get(ag_ref.lower())
            if ag_obj is None:
                # Preserve dangling reference name on a synthetic Agent for validation reporting
                ag_obj = Agent(name=ag_ref.strip(), source="missing")
        autonomy_int = max(0, min(4, int(r_item.get("autonomy", 2))))
        autonomy_lbl = AUTONOMY_LEVELS[autonomy_int][0]
        gates = [str(g) for g in r_item.get("gates", []) if g] if isinstance(r_item.get("gates"), list) else []
        rat_key = f"{r_key}:{ag_obj.name if ag_obj else ''}"
        rat_info = stored_rat.get(rat_key, {}) if isinstance(stored_rat.get(rat_key), dict) else {}
        rat_list = [str(x) for x in rat_info.get("rationale", [])] if rat_info.get("rationale") else ["configured in mas.yaml"]
        fit_val = float(rat_info.get("fit", 85.0)) if (ag_obj and ag_obj.source != "missing") else 0.0
        assignments.append(Assignment(
            role=role,
            agent=ag_obj,
            fit=fit_val,
            rationale=rat_list,
            autonomy=autonomy_int,
            autonomy_label=autonomy_lbl,
            gates=gates,
        ))

    edges: list[Edge] = []
    for e_item in data.get("edges", []) if isinstance(data.get("edges"), list) else []:
        if isinstance(e_item, dict):
            src = str(e_item.get("from", e_item.get("src", ""))).strip()
            dst = str(e_item.get("to", e_item.get("dst", ""))).strip()
            lbl = str(e_item.get("label", "")).strip()
            if src and dst:
                edges.append(Edge(src=src, dst=dst, label=lbl))

    global_gates = [str(g) for g in data.get("global_gates", []) if g] if isinstance(data.get("global_gates"), list) else []
    spec = _parse_spec_from_lock_or_md(prof.title, prof.summary, lock_data, base_dir / "SPEC.md")

    # Compute natural architecture & framework scores while pinning the user's chosen primary & framework first
    arch_scores, _, arch_warn = score_architectures(prof, [a for a in roster])
    arch_scores.sort(key=lambda s: (0 if s.key == primary_arch else 1, -s.score))

    lock_fws = lock_data.get("framework_scores")
    installed_fws = {
        str(f["key"]) for f in lock_fws if isinstance(f, dict) and f.get("installed")
    } if isinstance(lock_fws, list) else set()
    fw_scores = score_frameworks(prof, primary_arch, overlays, roster, installed_fws, preferred=None)
    # Only apply the +50 explicit override reason if the user picked a non-top framework
    if fw_scores and fw_scores[0].key != fw_key:
        fw_scores = score_frameworks(prof, primary_arch, overlays, roster, installed_fws, preferred=fw_key)
    fw_scores.sort(key=lambda f: (0 if f.key == fw_key else 1, -f.score))

    valid_assignments = [
        Assignment(
            role=a.role,
            agent=None if (a.agent and a.agent.source == "missing") else a.agent,
            fit=a.fit,
            rationale=a.rationale,
            autonomy=a.autonomy,
            autonomy_label=a.autonomy_label,
            gates=a.gates,
        )
        for a in assignments
    ]
    cost = estimate_cost_details(primary_arch, overlays, valid_assignments, spec)
    lock_warnings = lock_data.get("warnings")
    warnings = list(lock_warnings) if isinstance(lock_warnings, list) else list(arch_warn)

    bp = Blueprint(
        profile=prof,
        spec=spec,
        roster=roster,
        architectures=arch_scores,
        overlays=overlays,
        assignments=assignments,
        frameworks=fw_scores,
        edges=edges,
        global_gates=global_gates,
        warnings=[str(w) for w in warnings],
        llm_used=str(lock_data.get("llm_used", "declarative")),
        cost_profile=cost,
    )
    return bp, data, lock_data


def _load_legacy_blueprint_dict(data: dict[str, Any]) -> Blueprint:
    """Rehydrate a legacy v0.2 ``Blueprint`` dictionary dump."""
    p_raw = data.get("profile", {})
    prof = ProjectProfile()
    for k, v in p_raw.items():
        if k != "provenance" and v is not None and v != "":
            try:
                prof.set(k, v, "user")
            except ValueError:
                pass
    from .roster import _normalise
    roster = [_normalise(a, "roster") for a in data.get("roster", []) if isinstance(a, dict)]
    by_name = {a.name: a for a in roster}

    sp_raw = data.get("spec", {})
    spec = NormalizedSpec(
        title=str(sp_raw.get("title") or prof.title),
        problem=str(sp_raw.get("problem") or prof.summary),
        target_users=[str(x) for x in sp_raw.get("target_users", [])],
        goals=[str(x) for x in sp_raw.get("goals", [])],
        features=[str(x) for x in sp_raw.get("features", [])],
        non_functional=[str(x) for x in sp_raw.get("non_functional", [])],
        out_of_scope=[str(x) for x in sp_raw.get("out_of_scope", [])],
        acceptance_criteria=[str(x) for x in sp_raw.get("acceptance_criteria", [])],
        assumptions=[str(x) for x in sp_raw.get("assumptions", [])],
        open_questions=[],
    )

    arch_scores = [
        ArchitectureScore(
            key=str(s["key"]),
            name=str(s.get("name", s["key"])),
            score=float(s.get("score", 50.0)),
            reasons=[str(x) for x in s.get("reasons", [])],
            penalties=[str(x) for x in s.get("penalties", [])],
        )
        for s in data.get("architectures", [])
        if isinstance(s, dict) and "key" in s
    ]
    fw_scores = [
        FrameworkScore(
            key=str(f["key"]),
            name=str(f.get("name", f["key"])),
            score=float(f.get("score", 40.0)),
            reasons=[str(x) for x in f.get("reasons", [])],
            penalties=[str(x) for x in f.get("penalties", [])],
            installed=bool(f.get("installed", False)),
        )
        for f in data.get("frameworks", [])
        if isinstance(f, dict) and "key" in f
    ]

    assignments: list[Assignment] = []
    for a_raw in data.get("assignments", []):
        if not isinstance(a_raw, dict):
            continue
        r_raw = a_raw.get("role", {})
        role = Role(
            key=str(r_raw.get("key", "role")),
            title=str(r_raw.get("title", "Role")),
            responsibilities=[str(x) for x in r_raw.get("responsibilities", [])],
            required_caps=[str(x) for x in r_raw.get("required_caps", [])],
            writes=bool(r_raw.get("writes", False)),
            count=int(r_raw.get("count", 1)),
            prefer_strong=bool(r_raw.get("prefer_strong", False)),
            prefer_cheap=bool(r_raw.get("prefer_cheap", False)),
            distinct_from=[str(x) for x in r_raw.get("distinct_from", [])],
        )
        ag_dict = a_raw.get("agent")
        ag_obj = None
        if isinstance(ag_dict, dict) and ag_dict.get("name"):
            ag_obj = by_name.get(str(ag_dict["name"])) or _normalise(ag_dict, "roster")
        autonomy_int = max(0, min(4, int(a_raw.get("autonomy", 2))))
        assignments.append(Assignment(
            role=role,
            agent=ag_obj,
            fit=float(a_raw.get("fit", 80.0)),
            rationale=[str(x) for x in a_raw.get("rationale", [])],
            autonomy=autonomy_int,
            autonomy_label=str(a_raw.get("autonomy_label") or AUTONOMY_LEVELS[autonomy_int][0]),
            gates=[str(x) for x in a_raw.get("gates", [])],
        ))

    edges = [
        Edge(src=str(e.get("src", "")), dst=str(e.get("dst", "")), label=str(e.get("label", "")))
        for e in data.get("edges", [])
        if isinstance(e, dict)
    ]
    overlays = [str(o) for o in data.get("overlays", [])]
    arch_key = arch_scores[0].key if arch_scores else "orchestrator_worker"
    cost = data.get("cost_profile") or estimate_cost_details(arch_key, overlays, assignments, spec)

    return Blueprint(
        profile=prof,
        spec=spec,
        roster=roster,
        architectures=arch_scores,
        overlays=overlays,
        assignments=assignments,
        frameworks=fw_scores,
        edges=edges,
        global_gates=[str(g) for g in data.get("global_gates", [])],
        warnings=[str(w) for w in data.get("warnings", [])],
        llm_used=str(data.get("llm_used", "offline")),
        cost_profile=cost,
    )


__all__ = [
    "LOCK_FILENAME",
    "SCHEMA_VERSION",
    "blueprint_to_declarative_dict",
    "build_lock_dict",
    "load_lock_file",
    "load_mas_yaml",
    "render_declarative_yaml",
    "render_lock_json",
    "sha256_file",
    "sha256_text",
]
