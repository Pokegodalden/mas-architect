"""Render a Blueprint as Markdown (with Mermaid diagram), JSON or YAML."""
from __future__ import annotations

import json
import re

import yaml

from .knowledge import ARCHITECTURES, AUTONOMY_LEVELS, AUTONOMY_RO_DESC, EVIDENCE, FRAMEWORKS
from .models import Blueprint, to_dict


def _truncate(text: str, limit: int = 95) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(".,;:")
    return cut + "…"


_MERMAID_RESERVED = {
    "end", "subgraph", "graph", "flowchart", "click",
    "style", "classdef", "linkstyle", "direction", "class", "callback",
}


def _mermaid_id(key: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", key).strip("_") or "node"
    if cleaned[0].isdigit() or cleaned.lower() in _MERMAID_RESERVED:
        return f"role_{cleaned}"
    return cleaned


def _mermaid_escape(text: str) -> str:
    """Sanitize dynamic strings interpolated inside Mermaid double-quoted node or edge labels."""
    cleaned = text.replace("\x00", "").replace("\r", " ").replace("\n", " ")
    cleaned = cleaned.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    cleaned = cleaned.replace('"', "'").replace("`", "'").replace("|", "&#124;")
    return cleaned


def _md_cell(text: str) -> str:
    """Sanitize dynamic strings placed inside Markdown table cells."""
    cleaned = text.replace("\x00", "").replace("\r", " ").replace("\n", " ")
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;").replace("|", "\\|")
    return cleaned


def render_mermaid(bp: Blueprint) -> str:
    """Generate a Mermaid flowchart of the proposed MAS topology."""
    lines = ["flowchart TD"]
    lines.append('    human(["Human (Approvals & Goals)"])')
    if "blackboard" in bp.overlays:
        lines.append('    blackboard[("Shared Blackboard<br/>PLAN.md / tasks / decisions")]')

    for a in bp.assignments:
        nid = _mermaid_id(a.role.key)
        ag_name = _mermaid_escape(a.agent.name if a.agent else "Unassigned")
        role_title = _mermaid_escape(a.role.title)
        count_tag = f" ×{a.role.count}" if a.role.count > 1 else ""
        rw = "RW" if a.role.writes else "RO"
        autonomy_lbl = _mermaid_escape(a.autonomy_label)
        label = f"{role_title}{count_tag}<br/><i>{ag_name}</i> [{rw} | {autonomy_lbl}]"
        lines.append(f'    {nid}["{label}"]')

    for e in bp.edges:
        src, dst = _mermaid_id(e.src), _mermaid_id(e.dst)
        if e.label:
            lbl = _mermaid_escape(e.label)
            lines.append(f'    {src} -->|"{lbl}"| {dst}')
        else:
            lines.append(f"    {src} --> {dst}")

    return "\n".join(lines)


def _md_inline(text: str) -> str:
    """Escape raw HTML tags in dynamic Markdown prose while preserving readable text."""
    return text.replace("\x00", "").replace("<", "&lt;").replace(">", "&gt;")


def _md_code(text: str) -> str:
    """Sanitize dynamic strings placed inside single-backtick Markdown code spans."""
    return _md_inline(text).replace("`", "'").replace("\r", " ").replace("\n", " ")


def render_markdown(bp: Blueprint) -> str:
    p = bp.profile
    arch = bp.architecture
    arch_info = ARCHITECTURES[arch.key]
    fw = bp.framework
    fw_info = FRAMEWORKS[fw.key]
    runner_up = bp.architectures[1] if len(bp.architectures) > 1 else None

    out: list[str] = []
    out.append(f"# MAS Blueprint: {_md_inline(bp.spec.title)}\n")
    out.append(
        f"- **Idea maturity:** `{p.maturity.value}` | **Size:** `{p.size.value}` | "
        f"**Parallelizability:** `{p.parallelizability.value}` | **Risk:** `{p.risk.value}` | "
        f"**Reasoning mode:** `{_md_code(bp.llm_used)}`"
    )
    if p.project_types or p.languages:
        out.append(
            f"- **Types:** {_md_inline(', '.join(p.project_types)) or '—'} | "
            f"**Languages:** {_md_inline(', '.join(p.languages)) or 'unspecified'} | "
            f"**Components:** {_md_inline(', '.join(p.components)) or '—'}"
        )
    if p.compliance:
        out.append(f"- **Compliance:** {_md_inline(', '.join(p.compliance))}")
    out.append("")

    if bp.warnings:
        out.append("## Warnings")
        for w in bp.warnings:
            out.append(f"- ⚠️ {_md_inline(w)}")
        out.append("")

    # 1. Architecture
    out.append(f"## 1. Recommended Architecture: {arch.name} (score {arch.score:.0f})")
    out.append(f"{arch_info.summary}\n")
    if bp.overlays:
        ov_names = [f"**{ARCHITECTURES[o].name}**" for o in bp.overlays]
        out.append(f"**Layered overlays:** {', '.join(ov_names)}\n")

    out.append("**Why this fits:**")
    for r in arch.reasons:
        out.append(f"- ✅ {_md_inline(r)}")
    for pen in arch.penalties:
        out.append(f"- ⚠️ {_md_inline(pen)}")
    out.append("")

    out.append("**Key tradeoffs:**")
    out.append(f"- *Strengths:* {'; '.join(arch_info.pros)}")
    out.append(f"- *Watch-outs:* {'; '.join(arch_info.cons)}")
    if runner_up:
        ru_info = ARCHITECTURES[runner_up.key]
        out.append(f"- *Runner-up:* **{runner_up.name}** (score {runner_up.score:.0f}) — {ru_info.best_for}")
    out.append("")

    out.append("| Architecture | Score | Top reason |")
    out.append("|---|---:|---|")
    for s in bp.architectures:
        top_r = _md_cell(s.reasons[0] if s.reasons else (s.penalties[0] if s.penalties else "—"))
        out.append(f"| {_md_cell(s.name)} | {s.score:.0f} | {top_r} |")
    out.append("")

    # 2. Topology diagram
    out.append("## 2. Proposed MAS Topology\n")
    out.append("```mermaid")
    out.append(render_mermaid(bp))
    out.append("```\n")

    # 3. Roles, assignments & autonomy
    out.append("## 3. Agent Assignments, Autonomy & Approval Gates\n")
    out.append("| Role | Assigned Agent | Access | Autonomy | Approval Gates |")
    out.append("|---|---|---|---|---|")
    for a in bp.assignments:
        ag = _md_cell(a.agent.name) if a.agent else "*Unassigned*"
        rw = "Write" if a.role.writes else "Read-only"
        cnt = f" (×{a.role.count})" if a.role.count > 1 else ""
        gates = _md_cell("; ".join(a.gates))
        out.append(f"| **{_md_cell(a.role.title)}**{cnt} | {ag} | {rw} | `{_md_cell(a.autonomy_label)}` | {gates} |")
    out.append("")

    for a in bp.assignments:
        ag = _md_code(a.agent.name) if a.agent else "Unassigned"
        desc = AUTONOMY_LEVELS[a.autonomy][1] if a.role.writes else AUTONOMY_RO_DESC[a.autonomy]
        out.append(f"### {_md_inline(a.role.title)} → `{ag}` ({_md_inline(a.autonomy_label)})")
        out.append(f"- *Responsibilities:* {_md_inline('; '.join(a.role.responsibilities))}")
        if a.rationale:
            out.append(f"- *Why this agent:* {_md_inline('; '.join(a.rationale))}")
        out.append(f"- *Autonomy meaning:* {desc}")
        out.append("")

    out.append("### Global Safety & Approval Gates")
    for g in bp.global_gates:
        out.append(f"- {_md_inline(g)}")
    out.append("")

    # 4. Framework
    out.append(f"## 4. Recommended Framework: {fw.name} (score {fw.score:.0f})")
    out.append(f"{fw_info.notes}")
    if fw_info.docs:
        out.append(f"- Docs: {fw_info.docs}")
    if fw_info.pip:
        out.append(f"- Install: `pip install {fw_info.pip}`")
    out.append("")
    for r in fw.reasons:
        out.append(f"- ✅ {_md_inline(r)}")
    for pen in fw.penalties:
        out.append(f"- ⚠️ {_md_inline(pen)}")
    out.append("")

    out.append("**Alternatives considered:**\n")
    out.append("| Framework | Score | Installed | Notes |")
    out.append("|---|---:|:---:|---|")
    for f in bp.frameworks[:6]:
        info = FRAMEWORKS[f.key]
        out.append(f"| {f.name} | {f.score:.0f} | {'yes' if f.installed else 'no'} | {_truncate(info.notes)} |")
    out.append("")

    # 4b. Cost & token profile
    if bp.cost_profile:
        out.append("### Cost & Token Profile")
        out.append(f"- **Estimated relative token budget:** `{bp.cost_profile.get('relative_token_multiplier', '—')}`")
        tot_tok = bp.cost_profile.get("estimated_total_tokens")
        usd_rng = bp.cost_profile.get("estimated_milestone_usd_range")
        tasks_n = bp.cost_profile.get("assumed_tasks_per_milestone")
        if tot_tok and usd_rng:
            out.append(
                f"- **Estimated milestone spend ({tasks_n or 5} tasks):** `{usd_rng}` "
                f"(~`{int(tot_tok):,}` total tokens)"
            )
        for tip in bp.cost_profile.get("routing_tips", []):
            out.append(f"- {_md_inline(tip)}")
        out.append("")

    # 4c. Optional LLM Critique
    if bp.critique_notes:
        out.append("### Architect Critique (LLM Review)")
        for note in bp.critique_notes:
            out.append(f"- {_md_inline(note)}")
        out.append("")

    # 5. Normalized spec
    sp = bp.spec
    out.append("## 5. Normalized Project Spec (Gap-Filled PRD)\n")
    out.append(f"**Problem:** {_md_inline(sp.problem)}\n")
    for title, items in [
        ("Target users", sp.target_users),
        ("Goals", sp.goals),
        ("Features", sp.features),
        ("Non-functional requirements", sp.non_functional),
        ("Out of scope", sp.out_of_scope),
        ("Acceptance criteria", sp.acceptance_criteria),
        ("Assumptions made", sp.assumptions),
    ]:
        if items:
            out.append(f"**{title}:**")
            for item in items:
                out.append(f"- {_md_inline(item)}")
            out.append("")

    # 6. Clarifying questions
    if sp.open_questions:
        out.append("## 6. Clarifying Questions")
        out.append("Answering these will tighten the blueprint (run with `--interactive` or pass `--overrides`):\n")
        for i, q in enumerate(sp.open_questions, 1):
            opts = " | ".join(_md_inline(str(k)) for k in q.options.keys()) if q.options else "free-text"
            out.append(f"{i}. **{_md_inline(q.text)}**")
            out.append(f"   - *Options:* {opts}")
            if q.why:
                out.append(f"   - *Why it matters:* {_md_inline(q.why)}")
        out.append("")

    # 7. Evidence notes
    out.append("## 7. Research Basis")
    for k in ("scaling", "error_amp", "single_writer", "review", "mast"):
        out.append(f"- {EVIDENCE[k]}")
    out.append("")

    return "\n".join(out)


def render_json(bp: Blueprint) -> str:
    data = to_dict(bp)
    data["mermaid"] = render_mermaid(bp)
    return json.dumps(data, indent=2)


def render_yaml(bp: Blueprint) -> str:
    data = to_dict(bp)
    data["mermaid"] = render_mermaid(bp)
    return yaml.safe_dump(data, sort_keys=False)
