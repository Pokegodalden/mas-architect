"""Tests for mas-architect."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from masarch import (
    CallableLLM,
    Level,
    Maturity,
    build_blueprint,
    generate_scaffold,
    render_json,
    render_markdown,
    render_mermaid,
    render_yaml,
)
from masarch.cli import main as cli_main
from masarch.intake import detect_maturity, heuristic_profile, read_idea
from masarch.roster import build_roster, parse_freetext
from masarch.spec import answer_to_override

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_maturity_detection_vague_vs_prd():
    vague, _ = detect_maturity("Build a simple todo app for my personal use.")
    assert vague == Maturity.VAGUE

    prd_text = (EXAMPLES / "prd_fintech.md").read_text()
    spec_m, _ = detect_maturity(prd_text)
    assert spec_m == Maturity.SPECIFIED


def test_read_idea_directory(tmp_path: Path):
    (tmp_path / "prd.md").write_text("# PRD: Sample\n## Problem\nSlow reports.")
    (tmp_path / "urd.md").write_text("## Target Users\n- Analysts")
    combined = read_idea(str(tmp_path))
    assert "prd.md" in combined and "urd.md" in combined
    assert "Analysts" in combined


def test_small_mvp_prefers_single_agent():
    bp = build_blueprint(
        "Build a tiny Python CLI prototype script to rename photos on a weekend. Low budget, personal project.",
        agents_text="Claude Sonnet for coding and planning",
    )
    assert bp.profile.size == Level.LOW
    assert bp.architecture.key == "single_agent"
    assert bp.spec.open_questions  # vague idea still produces clarifying questions


def test_large_fintech_prd_high_risk_and_gates():
    bp = build_blueprint(
        str(EXAMPLES / "prd_fintech.md"),
        agents_files=[str(EXAMPLES / "roster.yaml")],
    )
    assert bp.profile.maturity == Maturity.SPECIFIED
    assert bp.profile.risk == Level.HIGH
    assert "PCI-DSS" in bp.profile.compliance
    assert bp.architecture.key in ("orchestrator_worker", "hierarchical", "sequential_pipeline")
    assert "generator_verifier" in bp.overlays
    assert "blackboard" in bp.overlays

    # Security role must be present and writers capped at L2 or below for high-risk
    role_keys = {a.role.key for a in bp.assignments}
    assert any("security" in k for k in role_keys)
    for a in bp.assignments:
        if a.role.writes:
            assert a.autonomy <= 2

    # Reviewer should avoid being the exact same agent as writer when alternatives exist
    writers = {a.agent.name for a in bp.assignments if a.role.writes and a.agent}
    reviewers = [a for a in bp.assignments if "review" in a.role.key and a.agent]
    assert reviewers
    assert any(r.agent.name not in writers for r in reviewers)


def test_research_only_allows_swarm_or_orchestrator():
    bp = build_blueprint(
        "Open-ended research project to investigate, survey and compare 50 open-source vector databases and find vulnerabilities.",
        agents_text="Gemini Flash (4 parallel) for research; Claude Opus for review and docs",
    )
    assert "research" in bp.profile.project_types
    assert bp.architecture.key in ("swarm", "orchestrator_worker")


def test_freetext_roster_parsing():
    agents = parse_freetext(
        "Claude Opus: planning, review (expensive)\n"
        "Gemini Flash for research, read-only, 4 parallel, cheap\n"
    )
    assert len(agents) == 2
    assert agents[0].provider == "anthropic"
    assert agents[0].cost_tier == Level.HIGH
    assert agents[1].can_write is False
    assert agents[1].max_parallel == 4
    assert agents[1].cost_tier == Level.LOW


def test_coding_agent_roster_prefers_cli_orchestration():
    bp = build_blueprint(
        "Build a full-stack TypeScript web app with auth, dashboard, API and database.",
        agents_text="Claude Code for coding and review; Codex CLI for testing and research",
    )
    assert bp.framework.key == "cli_orchestration"


def test_llm_callable_refinement_and_spec():
    calls = []

    def fake_llm(system: str, user: str):
        calls.append(system)
        if "analyse software project ideas" in system.lower():
            return {
                "title": "InvoiceBot",
                "size": "high",
                "parallelizability": "high",
                "coupling": "low",
                "risk": "high",
                "languages": ["python", "typescript"],
                "components": ["frontend", "backend_api", "database", "payments", "auth", "infra_deploy"],
                "evidence": {"size": "multi-service"},
            }
        return {
            "title": "InvoiceBot",
            "problem": "Manual invoicing is slow.",
            "target_users": ["SMBs"],
            "goals": ["Automate invoicing"],
            "features": ["Invoice CRUD", "Stripe checkout"],
            "non_functional": ["SOC2"],
            "out_of_scope": ["Payroll"],
            "acceptance_criteria": ["All tests pass"],
            "assumptions": ["US-only initially"],
            "extra_questions": ["Do you need multi-currency?"],
        }

    bp = build_blueprint(
        "Some kind of invoicing platform",
        agents_files=[str(EXAMPLES / "roster.yaml")],
        llm=CallableLLM(fake_llm, name="fake:test"),
    )
    assert bp.llm_used == "fake:test"
    assert bp.spec.title == "InvoiceBot"
    assert len(calls) == 2
    assert bp.architecture.key in ("hierarchical", "orchestrator_worker")


def test_render_formats():
    bp = build_blueprint(str(EXAMPLES / "prd_fintech.md"), agents_files=[str(EXAMPLES / "roster.yaml")])
    md = render_markdown(bp)
    assert "```mermaid" in md
    assert "Recommended Architecture" in md
    assert "Recommended Framework" in md
    assert "Normalized Project Spec" in md

    mermaid = render_mermaid(bp)
    assert mermaid.startswith("flowchart TD")

    j = json.loads(render_json(bp))
    assert j["profile"]["title"]
    assert "mermaid" in j

    y = yaml.safe_load(render_yaml(bp))
    assert y["architectures"][0]["key"] == bp.architecture.key


@pytest.mark.parametrize("fw", [
    "langgraph", "crewai", "openai_agents", "pydantic_ai",
    "claude_agent_sdk", "google_adk", "ms_agent_framework",
    "mastra", "plain_python", "cli_orchestration",
])
def test_scaffold_generation_and_syntax(tmp_path: Path, fw: str):
    bp = build_blueprint(
        str(EXAMPLES / "prd_fintech.md"),
        agents_files=[str(EXAMPLES / "roster.yaml")],
        preferred_framework=fw,
    )
    out = tmp_path / fw
    files = generate_scaffold(bp, out)
    assert "mas.yaml" in files
    assert "SPEC.md" in files
    assert "PLAN.md" in files
    assert "README.md" in files

    main_py = out / "main.py"
    if main_py.exists():
        # Verify valid Python syntax
        ast.parse(main_py.read_text())
        # Verify --dry-run executes cleanly with zero external deps
        proc = subprocess.run([sys.executable, str(main_py), "--dry-run"], capture_output=True, text=True, check=True)
        assert proc.stdout.strip()
        if fw == "langgraph":
            assert "add_conditional_edges" in main_py.read_text()
    elif fw == "mastra":
        assert (out / "package.json").exists()
        assert (out / "src" / "index.ts").exists()
    else:
        assert (out / "AGENTS.md").exists()
        assert (out / "worktrees.sh").exists()


def test_out_of_scope_not_detected_as_components():
    bp = build_blueprint(
        str(EXAMPLES / "prd_fintech.md"),
        agents_files=[str(EXAMPLES / "roster.yaml")],
    )
    assert "mobile" not in bp.profile.project_types
    assert "mobile_app" not in bp.profile.components
    assert "data_pipeline" not in bp.profile.components
    # High-risk mixed-API roster should pick LangGraph over cli_orchestration
    assert bp.framework.key == "langgraph"
    assert bp.cost_profile["relative_token_multiplier"]


def test_reviewer_capability_floor_and_single_agent_gate_wording():
    bp = build_blueprint(
        "Build a simple CLI tool in Python to convert markdown notes into flashcards",
        agents_text="Claude Sonnet for coding; Gemini Flash for cheap read-only research",
    )
    reviewer = next(a for a in bp.assignments if a.role.key == "reviewer")
    # Gemini Flash lacks both review and coding, so Claude Sonnet should be chosen (clean context)
    assert reviewer.agent is not None
    assert reviewer.agent.name == "Claude Sonnet"
    assert all("orchestrator" not in g.lower() for g in reviewer.gates)
    md = render_markdown(bp)
    assert "Acts and merges within guardrails" not in md


def test_brownfield_repo_inspection(tmp_path: Path):
    (tmp_path / "apps" / "web").mkdir(parents=True)
    (tmp_path / "apps" / "api").mkdir(parents=True)
    (tmp_path / "apps" / "worker").mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / "apps" / "web" / "app.tsx").write_text("export const x = 1;\n")
    (tmp_path / "apps" / "api" / "main.py").write_text("print('hi')\n")
    (tmp_path / "tsconfig.json").write_text("{}\n")

    bp = build_blueprint("Add billing export feature", repo_path=str(tmp_path))
    assert "typescript" in bp.profile.languages
    assert "python" in bp.profile.languages
    assert bp.profile.verifiability == Level.HIGH
    assert bp.profile.parallelizability == Level.HIGH
    assert bp.profile.provenance["languages"] == "repo"


def test_llm_critique_pass():
    def fake_llm(system: str, user: str):
        if "analyse software project ideas" in system.lower():
            return {"title": "Demo", "size": "medium", "risk": "medium"}
        if "senior product manager" in system.lower():
            return {"title": "Demo", "problem": "P", "target_users": ["U"], "goals": ["G"], "features": ["F"]}
        return {"critique": ["Watch out for schema migrations between services.", "Cap reviewer retries at 2."]}

    bp = build_blueprint(
        "Build a medium SaaS API",
        agents_files=[str(EXAMPLES / "roster.yaml")],
        critique=True,
        llm=CallableLLM(fake_llm, name="fake:critique"),
    )
    assert len(bp.critique_notes) == 2
    assert "Architect Critique" in render_markdown(bp)


def test_answer_to_override_and_cli_end_to_end(tmp_path: Path, capsys):
    bp = build_blueprint("A rough idea for a chat app")
    q = next(q for q in bp.spec.open_questions if q.options)
    ov = answer_to_override(q, "1")
    assert q.field in ov

    out_md = tmp_path / "bp.md"
    scaf = tmp_path / "scaf"
    rc = cli_main([
        "plan", str(EXAMPLES / "prd_fintech.md"),
        "--agents", str(EXAMPLES / "roster.yaml"),
        "--provider", "offline",
        "--out", str(out_md),
        "--scaffold", str(scaf),
    ])
    assert rc == 0
    assert out_md.exists()
    assert (scaf / "mas.yaml").exists()

    # discover subcommand
    rc2 = cli_main(["discover"])
    assert rc2 == 0
    assert "Discovered" in capsys.readouterr().out


def test_docstring_and_mermaid_injection_hardening(tmp_path: Path):
    malicious_idea = '# Evil """ + __import__("os").system("echo PWNED") + """ Title\nBuild a web app'
    bp = build_blueprint(
        malicious_idea,
        agents_text='agent-"<script>": coding, review',
        preferred_framework="langgraph",
    )
    m = render_mermaid(bp)
    assert "<script>" not in m
    assert "&lt;script&gt;" in m

    scaf = tmp_path / "sec_scaf"
    generate_scaffold(bp, scaf)
    code = (scaf / "main.py").read_text()
    # Must parse as valid Python and keep the injection inside the sanitized docstring
    tree = ast.parse(code)
    assert isinstance(tree.body[0], ast.Expr)
    assert "__import__" not in code.splitlines()[0] or '""" + __import__' not in code


def test_crewai_hierarchical_separates_manager_and_devops_files(tmp_path: Path):
    bp = build_blueprint(
        str(EXAMPLES / "prd_fintech.md"),
        agents_files=[str(EXAMPLES / "roster.yaml")],
        preferred_framework="crewai",
    )
    scaf = tmp_path / "crew_scaf"
    files = generate_scaffold(bp, scaf)
    assert ".env.example" in files
    assert ".gitignore" in files
    assert "Dockerfile" in files
    env_ex = (scaf / ".env.example").read_text()
    assert "ANTHROPIC_API_KEY=" in env_ex
    assert "OPENAI_API_KEY=" in env_ex
    assert "GEMINI_API_KEY=" in env_ex

    crew_code = (scaf / "main.py").read_text()
    assert "manager_llm=" in crew_code
    assert 'r["key"] == "orchestrator"' in crew_code


def test_cli_strict_mode_and_version(tmp_path: Path, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(["--version"])
    assert exc.value.code == 0
    assert "mas-architect" in capsys.readouterr().out

    # Without --agents, a default placeholder roster warning is emitted -> --strict must return 1
    rc_fail = cli_main(["plan", "Build a small app", "--provider", "offline", "--strict", "--out", str(tmp_path / "fail.md")])
    assert rc_fail == 1

    # Oversubscribed max_parallel (1 parallel instance across multi-role project) -> --strict returns 1
    rc_over = cli_main([
        "plan", str(EXAMPLES / "prd_fintech.md"),
        "--agents-text", "Claude Opus (1 parallel): planning, coding, review, testing, security, research",
        "--provider", "offline",
        "--strict",
        "--out", str(tmp_path / "over.md"),
    ])
    assert rc_over == 1

    # With a valid roster that covers all required capabilities and parallel slots -> --strict returns 0
    rc_ok = cli_main([
        "plan", str(EXAMPLES / "prd_fintech.md"),
        "--agents", str(EXAMPLES / "roster.yaml"),
        "--provider", "offline",
        "--strict",
        "--out", str(tmp_path / "strict.md"),
    ])
    assert rc_ok == 0
