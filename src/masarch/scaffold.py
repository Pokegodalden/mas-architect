"""Generate a runnable scaffold or starter config for the recommended framework."""
from __future__ import annotations

import os
import pprint
from pathlib import Path

from .knowledge import ARCHITECTURES, FRAMEWORKS
from .models import Assignment, Blueprint
from .render import render_markdown, render_mermaid, render_yaml


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in s.lower()).strip("_") or "node"


def _effective_writes(a: Assignment) -> bool:
    """Only grant write authority when both the role requires writes and an assigned agent allows writes."""
    return bool(a.role.writes and a.agent is not None and a.agent.can_write)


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


def _safe_header(s: str) -> str:
    """Sanitize a string for safe interpolation inside Python docstrings or single-line comments."""
    cleaned = " ".join(s.splitlines()).strip()
    cleaned = cleaned.replace('"""', "'''").replace("'''", "'").replace("\\", "/")
    return cleaned[:160]


_DEFAULT_PROVIDER_MODELS = {
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-4.1-mini",
    "google": "gemini-2.5-flash",
}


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
        elif "gemini" in low:
            prov = "google"
        else:
            prov = "anthropic"
    # If raw is descriptive prose (contains spaces/parens) or a CLI name, map to canonical model slug
    is_valid_slug = bool(raw) and " " not in raw and "(" not in raw and raw.lower() not in (
        "claude-code", "codex", "gemini-cli", "strong-model", "fast-model",
    )
    model_slug = raw if is_valid_slug else _DEFAULT_PROVIDER_MODELS[prov]
    if ":" in model_slug:
        prov_part, model_slug = model_slug.split(":", 1)
        prov = prov_part or prov
    if framework in ("langgraph", "pydantic_ai"):
        return f"{prov}:{model_slug}"
    if framework == "google_adk":
        return model_slug if "gemini" in model_slug.lower() else "gemini-2.5-flash"
    return model_slug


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


def _role_prompts(bp: Blueprint, out_dir: Path) -> list[str]:
    written: list[str] = []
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
        ])
        written.append(_safe_write(out_dir, f"prompts/{safe_key}.md", content))
    return written


def _langgraph_code(bp: Blueprint) -> str:
    roles_data = [
        {
            "key": _slug(a.role.key),
            "title": a.role.title,
            "agent": a.agent.name if a.agent else "default",
            "model": _normalize_model_id(a.agent, "langgraph"),
            "writes": _effective_writes(a),
            "autonomy": a.autonomy,
            "clean_context": "review" in _slug(a.role.key),
            "responsibilities": a.role.responsibilities,
        }
        for a in bp.assignments
    ]
    writer_keys = [r["key"] for r in roles_data if r["writes"]]
    writer_key = writer_keys[0] if writer_keys else None
    reviewer_key = next((r["key"] for r in roles_data if r["clean_context"]), None)
    has_review_loop = bool("generator_verifier" in bp.overlays and writer_key and reviewer_key)
    safe_title = _safe_header(bp.spec.title)

    return f'''"""LangGraph scaffold generated by mas-architect for: {safe_title}
Architecture: {bp.architecture.name} | Overlays: {", ".join(bp.overlays) or "none"}

Run dry-run (no API keys needed):
    python main.py --dry-run "Build the first milestone"
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import TypedDict

ROLES = {pprint.pformat(roles_data, width=100)}
WRITER_KEYS = {writer_keys!r}
WRITER_KEY = {writer_key!r}
REVIEWER_KEY = {reviewer_key!r}
HAS_REVIEW_LOOP = {has_review_loop!r}
MAX_REVIEW_ROUNDS = 2


class MASState(TypedDict):
    goal: str
    plan: str
    diff: str
    diffs: dict[str, str]
    last_writer: str
    review_notes: str
    review_round: int
    review_passed: bool
    log: list[str]


def _prompt(role_key: str) -> str:
    if not re.fullmatch(r"[a-z0-9_]+", role_key):
        return ""
    p = Path(__file__).parent / "prompts" / f"{{role_key}}.md"
    return p.read_text() if p.exists() and not p.is_symlink() else ""


def _is_review_approved(text: str) -> bool:
    """Strictly parse reviewer verdict so 'NOT APPROVED' / 'UNAPPROVED' never pass."""
    upper = text.strip().upper()
    if any(neg in upper for neg in ("NOT APPROVED", "UNAPPROVED", "DISAPPROVED", "CANNOT BE APPROVED", "REJECTED")):
        return False
    first_line = next((ln.strip() for ln in upper.splitlines() if ln.strip()), "")
    return bool(re.match(r"^(?:STATUS\\s*:\\s*|VERDICT\\s*:\\s*)?APPROVED\\b", first_line))


def run_dry(goal: str) -> MASState:
    """Simulate the configured topology (including review loop) locally without calling an LLM."""
    state: MASState = {{
        "goal": goal, "plan": "", "diff": "", "diffs": {{}}, "last_writer": WRITER_KEY or "",
        "review_notes": "", "review_round": 0, "review_passed": False, "log": [],
    }}
    for r in ROLES:
        ctx = "clean-context (diff + SPEC only)" if r["clean_context"] else "shared PLAN.md"
        state["log"].append(f"[{{r['title']}} | {{r['agent']}} | L{{r['autonomy']}} | {{ctx}}] handled: {{goal}}")
        if r["writes"]:
            patch = f"simulated patch by {{r['key']}}"
            state["diffs"][r["key"]] = patch
            state["diff"] = "\\n\\n".join(state["diffs"].values())
            state["last_writer"] = r["key"]
        elif r["clean_context"]:
            state["review_round"] += 1
            state["review_notes"] = f"reviewed {{len(state['diffs']) or 1}} patch(es) (round {{state['review_round']}})"
            state["review_passed"] = True
        else:
            state["plan"] = f"plan drafted by {{r['key']}}"
    return state


def build_graph():
    from langchain.chat_models import init_chat_model
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    graph = StateGraph(MASState)

    def make_node(role: dict):
        def node(state: MASState) -> dict:
            sys_prompt = _prompt(role["key"])
            if role["autonomy"] <= 2 and role["writes"]:
                decision = interrupt({{"role": role["key"], "action": "Approve write step?"}})
                if not decision:
                    return {{"log": state["log"] + [f"Halted at human gate before {{role['key']}}"]}}
            model_id = os.environ.get("MAS_DEFAULT_MODEL") or role["model"]
            llm = init_chat_model(model_id)
            if role["clean_context"]:
                # Clean-context reviewer sees ONLY the aggregated diff + SPEC.md, never writer chat history
                spec = (Path(__file__).parent / "SPEC.md").read_text() if (Path(__file__).parent / "SPEC.md").exists() else ""
                msg = f"SPEC:\\n{{spec[:4000]}}\\n\\nDIFF:\\n{{state['diff']}}\\n\\nRespond on the first line with APPROVED or NOT APPROVED, followed by details."
                resp = str(llm.invoke([("system", sys_prompt), ("human", msg)]).content)
                passed = _is_review_approved(resp)
                return {{
                    "review_notes": resp,
                    "review_round": state["review_round"] + 1,
                    "review_passed": passed,
                    "log": state["log"] + [f"[{{role['title']}}] round {{state['review_round'] + 1}} passed={{passed}}"],
                }}
            msg = f"Goal: {{state['goal']}}\\nPlan: {{state['plan']}}\\nReview notes: {{state['review_notes']}}"
            resp = str(llm.invoke([("system", sys_prompt), ("human", msg)]).content)
            updates: dict = {{"log": state["log"] + [f"[{{role['title']}} ({{role['agent']}})] executed"]}}
            if role["writes"]:
                merged = dict(state.get("diffs") or {{}})
                merged[role["key"]] = resp
                updates["diffs"] = merged
                updates["diff"] = "\\n\\n".join(f"--- {{k}} ---\\n{{v}}" for k, v in merged.items())
                updates["last_writer"] = role["key"]
            else:
                updates["plan"] = resp
            return updates
        return node

    for r in ROLES:
        graph.add_node(r["key"], make_node(r))

    if HAS_REVIEW_LOOP:
        def review_escalation_node(state: MASState) -> dict:
            override = interrupt({{
                "role": REVIEWER_KEY,
                "action": "Max review rounds exhausted without approval; approve manual override?",
                "notes": state["review_notes"],
            }})
            status = "approved by human override" if override else "halted (review failed)"
            return {{
                "review_passed": bool(override),
                "log": state["log"] + [f"[review_escalation] {{status}}"],
            }}

        graph.add_node("review_escalation", review_escalation_node)

    keys = [r["key"] for r in ROLES]
    if keys:
        graph.add_edge(START, keys[0])
        for a, b in zip(keys, keys[1:]):
            if HAS_REVIEW_LOOP and a == REVIEWER_KEY:
                nxt = b
                route_map = {{w: w for w in WRITER_KEYS}}
                route_map[nxt] = nxt
                route_map["review_escalation"] = "review_escalation"
                graph.add_conditional_edges(
                    REVIEWER_KEY,
                    lambda s, _n=nxt: (
                        _n if s["review_passed"]
                        else ("review_escalation" if s["review_round"] >= MAX_REVIEW_ROUNDS else (s.get("last_writer") or WRITER_KEY))
                    ),
                    route_map,
                )
                graph.add_conditional_edges(
                    "review_escalation",
                    lambda s, _n=nxt: _n if s["review_passed"] else END,
                    {{nxt: nxt, END: END}},
                )
            else:
                graph.add_edge(a, b)
        if HAS_REVIEW_LOOP and keys[-1] == REVIEWER_KEY:
            route_map = {{w: w for w in WRITER_KEYS}}
            route_map[END] = END
            route_map["review_escalation"] = "review_escalation"
            graph.add_conditional_edges(
                REVIEWER_KEY,
                lambda s: (
                    END if s["review_passed"]
                    else ("review_escalation" if s["review_round"] >= MAX_REVIEW_ROUNDS else (s.get("last_writer") or WRITER_KEY))
                ),
                route_map,
            )
            graph.add_edge("review_escalation", END)
        else:
            graph.add_edge(keys[-1], END)

    return graph.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Deliver milestone 1 from PLAN.md")
    ap.add_argument("--dry-run", action="store_true", help="Simulate topology without LLM calls")
    args = ap.parse_args()
    if args.dry_run:
        res = run_dry(args.goal)
        for line in res["log"]:
            print(line)
    else:
        app = build_graph()
        out = app.invoke(
            {{"goal": args.goal, "plan": "", "diff": "", "diffs": {{}}, "last_writer": WRITER_KEY or "",
              "review_notes": "", "review_round": 0, "review_passed": False, "log": []}},
            config={{"configurable": {{"thread_id": "run-1"}}}},
        )
        for line in out.get("log", []):
            print(line)
'''


def _crewai_code(bp: Blueprint) -> str:
    process = "hierarchical" if bp.architecture.key in ("orchestrator_worker", "hierarchical") else "sequential"
    roles_data = [
        {
            "key": _slug(a.role.key),
            "title": a.role.title,
            "agent": a.agent.name if a.agent else "default",
            "model": _normalize_model_id(a.agent, "crewai"),
            "goal": "; ".join(a.role.responsibilities),
            "human_input": a.autonomy <= 2 and _effective_writes(a),
            "writes": _effective_writes(a),
        }
        for a in bp.assignments
    ]
    safe_title = _safe_header(bp.spec.title)
    return f'''"""CrewAI scaffold generated by mas-architect for: {safe_title}
Architecture: {bp.architecture.name} (CrewAI process={process})

Run dry-run (no API keys needed):
    python main.py --dry-run
"""
from __future__ import annotations

import argparse
import os

PROCESS = "{process}"
ROLES = {pprint.pformat(roles_data, width=100)}


def build_crew():
    from crewai import Agent, Crew, Process, Task

    worker_roles = [r for r in ROLES if not (PROCESS == "hierarchical" and r["key"] == "orchestrator")]
    manager_role = next((r for r in ROLES if r["key"] == "orchestrator"), ROLES[0])

    agents = {{}}
    tasks = []
    for r in worker_roles:
        ag = Agent(
            role=r["title"],
            goal=r["goal"],
            backstory=f"Assigned model/agent: {{r['agent']}}. Read SPEC.md and PLAN.md.",
            llm=os.environ.get("MAS_DEFAULT_MODEL") or r["model"],
            allow_delegation=False,
            verbose=True,
        )
        agents[r["key"]] = ag
        tasks.append(Task(
            description=f"Carry out {{r['title']}} responsibilities: {{r['goal']}}",
            expected_output=f"Verified output for {{r['key']}}",
            agent=ag,
            human_input=r["human_input"],
        ))

    if PROCESS == "hierarchical":
        manager_llm = os.environ.get("MAS_DEFAULT_MODEL") or manager_role["model"]
        return Crew(
            agents=list(agents.values()),
            tasks=tasks,
            process=Process.hierarchical,
            manager_llm=manager_llm,
            verbose=True,
        )
    return Crew(agents=list(agents.values()), tasks=tasks, process=Process.sequential, verbose=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print(f"CrewAI dry-run (process={{PROCESS}}):")
        for r in ROLES:
            print(f"  - {{r['title']}} -> {{r['agent']}} (model={{r['model']}}, human_input={{r['human_input']}})")
    else:
        print(build_crew().kickoff())
'''


def _openai_agents_code(bp: Blueprint) -> str:
    use_handoffs = bp.architecture.key == "swarm"
    roles_data = [
        {
            "key": _slug(a.role.key),
            "title": a.role.title,
            "agent": a.agent.name if a.agent else "default",
            "model": _normalize_model_id(a.agent, "openai_agents"),
            "instructions": "; ".join(a.role.responsibilities),
            "writes": _effective_writes(a),
        }
        for a in bp.assignments
    ]
    safe_title = _safe_header(bp.spec.title)
    return f'''"""OpenAI Agents SDK scaffold generated by mas-architect for: {safe_title}
Architecture: {bp.architecture.name} (mode={"handoffs" if use_handoffs else "agents-as-tools"})

Run dry-run (no API keys needed):
    python main.py --dry-run "Build milestone 1"
"""
from __future__ import annotations

import argparse
import asyncio

USE_HANDOFFS = {use_handoffs!r}
ROLES = {pprint.pformat(roles_data, width=100)}


async def run_live(goal: str) -> str:
    from agents import Agent, Runner

    built = {{
        r["key"]: Agent(name=r["title"], instructions=r["instructions"])
        for r in ROLES
    }}
    entry_key = ROLES[0]["key"]
    others = [built[r["key"]] for r in ROLES[1:]]
    if USE_HANDOFFS:
        built[entry_key].handoffs = others
    else:
        built[entry_key].tools = [
            ag.as_tool(tool_name=f"call_{{k}}", tool_description=ag.instructions[:120])
            for k, ag in built.items() if k != entry_key
        ]
    result = await Runner.run(built[entry_key], goal)
    return str(result.final_output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Deliver milestone 1 from PLAN.md")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print(f"OpenAI Agents SDK dry-run (handoffs={{USE_HANDOFFS}}):")
        for r in ROLES:
            print(f"  - {{r['title']}} ({{r['agent']}}): {{r['instructions']}}")
    else:
        print(asyncio.run(run_live(args.goal)))
'''


def _plain_python_code(bp: Blueprint) -> str:
    roles_data = [
        {
            "key": _slug(a.role.key),
            "title": a.role.title,
            "agent": a.agent.name if a.agent else "default",
            "writes": _effective_writes(a),
            "autonomy": a.autonomy,
            "clean_context": "review" in _slug(a.role.key),
            "responsibilities": a.role.responsibilities,
        }
        for a in bp.assignments
    ]
    safe_title = _safe_header(bp.spec.title)
    return f'''"""Dependency-free Python MAS runner generated by mas-architect for: {safe_title}
Architecture: {bp.architecture.name} | Overlays: {", ".join(bp.overlays) or "none"}

Run:
    python main.py --dry-run "Build milestone 1"
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROLES = {pprint.pformat(roles_data, width=100)}
_ALLOWED_FILES = {{"SPEC.md", "PLAN.md", "DECISIONS.md"}}


def load_file(name: str) -> str:
    if name not in _ALLOWED_FILES:
        return ""
    p = Path(__file__).parent / name
    return p.read_text() if p.exists() and not p.is_symlink() else ""


def run(goal: str, dry_run: bool = True) -> list[str]:
    trace: list[str] = []
    spec = load_file("SPEC.md")
    plan = load_file("PLAN.md")
    diff = ""
    for role in ROLES:
        if role["autonomy"] <= 2 and role["writes"] and not dry_run:
            ans = input(f"[GATE] Approve {{role['title']}} ({{role['agent']}}) to write? [y/N]: ")
            if ans.strip().lower() != "y":
                trace.append(f"Skipped {{role['key']}} (human declined gate)")
                continue
        context = f"SPEC ({{len(spec)}} chars) + DIFF" if role["clean_context"] else f"SPEC + PLAN ({{len(plan)}} chars)"
        trace.append(f"[{{role['title']}} | {{role['agent']}} | L{{role['autonomy']}}] ran with {{context}}")
        if role["writes"]:
            diff = f"patch produced by {{role['key']}} for: {{goal}}"
    return trace


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Deliver milestone 1")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true", default=True)
    ap.add_argument("--live", dest="dry_run", action="store_false", help="Prompt interactively at human approval gates")
    args = ap.parse_args()
    for line in run(args.goal, dry_run=args.dry_run):
        print(line)
'''


def _cli_orchestration_files(bp: Blueprint, out_dir: Path) -> list[str]:
    written: list[str] = []
    agents_md = [
        f"# AGENTS.md — {bp.spec.title}",
        "",
        "Shared operating rules for coding agents working on this repo:",
        "1. Read `SPEC.md`, `PLAN.md`, and `DECISIONS.md` before starting any task.",
        "2. **Single-writer rule:** Never edit files outside your assigned module/worktree.",
        "3. **Clean-context review:** Run the reviewer agent in a fresh session with ONLY `git diff` + `SPEC.md`.",
        "4. Respect the approval gates below.",
        "",
        "## Roles & Autonomy",
    ]
    writers = []
    for a in bp.assignments:
        ag = a.agent.name if a.agent else "Unassigned"
        agents_md.append(f"- **{a.role.title}** (`{ag}`, `{a.autonomy_label}`): {'; '.join(a.role.responsibilities)}")
        if _effective_writes(a):
            writers.append(_slug(a.role.key))
    agents_md += ["", "## Global Gates"] + [f"- {g}" for g in bp.global_gates] + [""]
    written.append(_safe_write(out_dir, "AGENTS.md", "\n".join(agents_md)))

    # Idempotent helper script for isolated git worktrees per writer role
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
    written.append(_safe_write(out_dir, "worktrees.sh", "\n".join(wt_lines) + "\n", mode=0o755))
    return written


def _roles_brief(bp: Blueprint, framework: str = "pydantic_ai") -> list[dict]:
    return [
        {
            "key": _slug(a.role.key),
            "title": a.role.title,
            "agent": a.agent.name if a.agent else "default",
            "model": _normalize_model_id(a.agent, framework),
            "writes": _effective_writes(a),
            "autonomy": a.autonomy,
            "instructions": "; ".join(a.role.responsibilities),
        }
        for a in bp.assignments
    ]


def _pydantic_ai_code(bp: Blueprint) -> str:
    roles_data = _roles_brief(bp, "pydantic_ai")
    safe_title = _safe_header(bp.spec.title)
    return f'''"""Pydantic AI scaffold generated by mas-architect for: {safe_title}
Architecture: {bp.architecture.name}

Run dry-run (no API keys needed):
    python main.py --dry-run "Build milestone 1"
"""
from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path

ROLES = {pprint.pformat(roles_data, width=100)}


def _prompt(key: str) -> str:
    if not re.fullmatch(r"[a-z0-9_]+", key):
        return ""
    p = Path(__file__).parent / "prompts" / f"{{key}}.md"
    return p.read_text() if p.exists() and not p.is_symlink() else ""


async def run_live(goal: str) -> str:
    from pydantic_ai import Agent

    lead_cfg = ROLES[0]
    lead = Agent(lead_cfg["model"], system_prompt=_prompt(lead_cfg["key"]) or lead_cfg["instructions"])
    for sub in ROLES[1:]:
        sub_agent = Agent(sub["model"], system_prompt=_prompt(sub["key"]) or sub["instructions"])

        @lead.tool_plain(name=f"delegate_{{sub['key']}}")
        async def _delegate(task: str, _ag=sub_agent) -> str:
            res = await _ag.run(task)
            return str(res.output)

    result = await lead.run(goal)
    return str(result.output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Deliver milestone 1 from PLAN.md")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print("Pydantic AI dry-run:")
        for r in ROLES:
            print(f"  - {{r['title']}} ({{r['model']}}, L{{r['autonomy']}})")
    else:
        print(asyncio.run(run_live(args.goal)))
'''


def _claude_agent_sdk_code(bp: Blueprint) -> str:
    roles_data = _roles_brief(bp, "claude_agent_sdk")
    safe_title = _safe_header(bp.spec.title)
    return f'''"""Claude Agent SDK scaffold generated by mas-architect for: {safe_title}
Architecture: {bp.architecture.name}

Run dry-run (no API keys needed):
    python main.py --dry-run "Build milestone 1"
"""
from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path

ROLES = {pprint.pformat(roles_data, width=100)}


def _prompt(key: str) -> str:
    if not re.fullmatch(r"[a-z0-9_]+", key):
        return ""
    p = Path(__file__).parent / "prompts" / f"{{key}}.md"
    return p.read_text() if p.exists() and not p.is_symlink() else ""


async def run_live(goal: str) -> None:
    from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions, query

    subagents = {{
        r["key"]: AgentDefinition(
            description=r["title"],
            prompt=_prompt(r["key"]) or r["instructions"],
            tools=["Read", "Grep", "Glob"] if not r["writes"] else ["Read", "Edit", "Write", "Bash", "Grep", "Glob"],
        )
        for r in ROLES[1:]
    }}
    lead_tools = (
        ["Read", "Grep", "Glob", "Task"]
        if not ROLES[0]["writes"]
        else ["Read", "Edit", "Write", "Bash", "Grep", "Glob", "Task"]
    )
    opts = ClaudeAgentOptions(
        system_prompt=_prompt(ROLES[0]["key"]) or ROLES[0]["instructions"],
        allowed_tools=lead_tools,
        agents=subagents,
        permission_mode="default",
    )
    async for msg in query(prompt=goal, options=opts):
        print(msg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Deliver milestone 1 from PLAN.md")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print("Claude Agent SDK dry-run:")
        for r in ROLES:
            print(f"  - {{r['title']}} (writes={{r['writes']}}, L{{r['autonomy']}})")
    else:
        asyncio.run(run_live(args.goal))
'''


def _google_adk_code(bp: Blueprint) -> str:
    roles_data = _roles_brief(bp, "google_adk")
    safe_title = _safe_header(bp.spec.title)
    return f'''"""Google ADK scaffold generated by mas-architect for: {safe_title}
Architecture: {bp.architecture.name}

Run dry-run (no API keys needed):
    python main.py --dry-run
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROLES = {pprint.pformat(roles_data, width=100)}


def _prompt(key: str) -> str:
    if not re.fullmatch(r"[a-z0-9_]+", key):
        return ""
    p = Path(__file__).parent / "prompts" / f"{{key}}.md"
    return p.read_text() if p.exists() and not p.is_symlink() else ""


def build_root_agent():
    from google.adk.agents import LlmAgent, SequentialAgent

    sub_agents = [
        LlmAgent(
            name=r["key"],
            model=r["model"],
            instruction=_prompt(r["key"]) or r["instructions"],
        )
        for r in ROLES
    ]
    return SequentialAgent(name="mas_root", sub_agents=sub_agents)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print("Google ADK dry-run:")
        for r in ROLES:
            print(f"  - {{r['title']}} ({{r['model']}}, L{{r['autonomy']}})")
    else:
        root = build_root_agent()
        print(f"Built ADK root agent: {{root.name}} with {{len(ROLES)}} sub-agents. Run via `adk run`.")
'''


def _ms_agent_framework_code(bp: Blueprint) -> str:
    roles_data = _roles_brief(bp, "ms_agent_framework")
    safe_title = _safe_header(bp.spec.title)
    return f'''"""Microsoft Agent Framework scaffold generated by mas-architect for: {safe_title}
Architecture: {bp.architecture.name}

Run dry-run (no API keys needed):
    python main.py --dry-run
"""
from __future__ import annotations

import argparse

ROLES = {pprint.pformat(roles_data, width=100)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        print("Microsoft Agent Framework dry-run:")
        for r in ROLES:
            print(f"  - {{r['title']}} ({{r['agent']}}, L{{r['autonomy']}})")
        return
    # Install: pip install agent-framework
    import agent_framework  # noqa: F401
    print(f"Microsoft Agent Framework ready with {{len(ROLES)}} configured roles (see prompts/ and mas.yaml).")


if __name__ == "__main__":
    main()
'''


def _mastra_files(bp: Blueprint, out_dir: Path) -> list[str]:
    import json
    roles_data = _roles_brief(bp, "mastra")
    safe_title = _safe_header(bp.spec.title)
    pkg = {
        "name": _slug(bp.spec.title) + "-mas",
        "version": "0.1.0",
        "type": "module",
        "scripts": {"start": "tsx src/index.ts", "dry-run": "tsx src/index.ts --dry-run"},
        "dependencies": {"@mastra/core": "^0.10.0"},
        "devDependencies": {"tsx": "^4.19.0", "typescript": "^5.7.0"},
    }
    ts = f'''// Mastra TypeScript scaffold generated by mas-architect for: {safe_title}
// Run dry-run: npm run dry-run
const ROLES = {json.dumps(roles_data, indent=2)};

if (process.argv.includes("--dry-run")) {{
  console.log("Mastra dry-run:");
  for (const r of ROLES) {{
    console.log(`  - ${{r.title}} (${{r.agent}}, L${{r.autonomy}})`);
  }}
  process.exit(0);
}}

// Live wiring: import {{ Agent, Mastra }} from "@mastra/core";
// Instantiate each role from ROLES using prompts/<key>.md as instructions.
console.log(`Configured ${{ROLES.length}} Mastra agents. See mas.yaml and prompts/.`);
'''
    written = [
        _safe_write(out_dir, "package.json", json.dumps(pkg, indent=2) + "\n"),
        _safe_write(out_dir, "src/index.ts", ts),
    ]
    return written


def _env_example(bp: Blueprint) -> str:
    providers = {a.provider for a in bp.roster if a.provider}
    lines = ["# Environment variables required by your configured MAS roster", ""]
    if "anthropic" in providers or not providers:
        lines.append("ANTHROPIC_API_KEY=")
    if "openai" in providers:
        lines.append("OPENAI_API_KEY=")
    if "google" in providers:
        lines.append("GEMINI_API_KEY=")
    lines.append("# Optional override for all roles in live framework runs:")
    lines.append("# MAS_DEFAULT_MODEL=anthropic:claude-sonnet-4-5")
    return "\n".join(lines) + "\n"


_SCAFFOLD_GITIGNORE = """__pycache__/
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

_SCAFFOLD_DOCKERIGNORE = """.git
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


def generate_scaffold(bp: Blueprint, out_dir: str | Path) -> list[str]:
    """Write the full scaffold for ``bp.framework`` into ``out_dir``.

    Returns the list of generated relative file paths.
    """
    out = Path(out_dir)
    if out.exists() and out.is_symlink():
        raise ValueError(f"Refusing to write scaffold into symlinked directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def save(rel: str, content: str) -> None:
        written.append(_safe_write(out, rel, content))

    save("mas.yaml", render_yaml(bp))
    save("BLUEPRINT.md", render_markdown(bp))
    save("SPEC.md", _spec_md(bp))
    save("PLAN.md", _plan_md(bp))
    save("DECISIONS.md", _decisions_md(bp))
    save(".env.example", _env_example(bp))
    save(".gitignore", _SCAFFOLD_GITIGNORE)
    written += _role_prompts(bp, out)

    fw_key = bp.framework.key
    fw_info = FRAMEWORKS[fw_key]

    if fw_key == "langgraph":
        save("main.py", _langgraph_code(bp))
        save("requirements.txt", "langgraph>=0.3\nlangchain>=0.3\n")
    elif fw_key == "crewai":
        save("main.py", _crewai_code(bp))
        save("requirements.txt", "crewai>=0.100\n")
    elif fw_key == "openai_agents":
        save("main.py", _openai_agents_code(bp))
        save("requirements.txt", "openai-agents>=0.1\n")
    elif fw_key == "pydantic_ai":
        save("main.py", _pydantic_ai_code(bp))
        save("requirements.txt", "pydantic-ai>=0.1\n")
    elif fw_key == "claude_agent_sdk":
        save("main.py", _claude_agent_sdk_code(bp))
        save("requirements.txt", "claude-agent-sdk>=0.1\n")
    elif fw_key == "google_adk":
        save("main.py", _google_adk_code(bp))
        save("requirements.txt", "google-adk>=0.1\n")
    elif fw_key == "ms_agent_framework":
        save("main.py", _ms_agent_framework_code(bp))
        save("requirements.txt", "agent-framework>=1.0\n")
    elif fw_key == "mastra":
        written += _mastra_files(bp, out)
    elif fw_key == "plain_python":
        save("main.py", _plain_python_code(bp))
    elif fw_key == "cli_orchestration":
        written += _cli_orchestration_files(bp, out)
    else:
        save("main.py", _plain_python_code(bp))
        if fw_info.pip:
            save("requirements.txt", "\n".join(fw_info.pip.split()) + "\n")

    if fw_key != "cli_orchestration":
        save(".dockerignore", _SCAFFOLD_DOCKERIGNORE)
        save("Dockerfile", _scaffold_dockerfile(fw_key))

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
        "3. Inspect per-role system prompts in `prompts/` and machine config in `mas.yaml`.",
    ]
    if fw_info.pip:
        readme.append("4. Install dependencies: `pip install -r requirements.txt`")
    if (out / "main.py").exists():
        readme.append("5. Dry-run the topology locally: `python main.py --dry-run`")
    elif fw_key == "mastra":
        readme.append("4. Install & dry-run: `npm install && npm run dry-run`")
    elif fw_key == "cli_orchestration":
        readme.append("4. Share `AGENTS.md` with your coding agents and run `./worktrees.sh` to isolate writer branches.")
    if fw_info.docs:
        readme.append(f"\nFramework docs: {fw_info.docs}")
    readme.append("")
    save("README.md", "\n".join(readme))

    return written
