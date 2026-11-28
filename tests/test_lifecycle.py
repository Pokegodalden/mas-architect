"""Tests for v0.3.0 MAS lifecycle features: schema, validate/SARIF, diff/sync, HTML, skills, local LLMs, and deep scaffolds."""
from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import yaml

from masarch import (
    build_blueprint,
    compute_scaffold_diff,
    generate_scaffold,
    install_skill,
    load_mas_yaml,
    render_html,
    validate_target,
)
from masarch.cli import main as cli_main
from masarch.intake import inspect_repo
from masarch.llm import OllamaLLM, OpenAICompatLLM

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_declarative_mas_yaml_and_lockfile_roundtrip(tmp_path: Path):
    bp = build_blueprint(
        str(EXAMPLES / "prd_fintech.md"),
        agents_files=[str(EXAMPLES / "roster.yaml")],
    )
    scaf = tmp_path / "fintech_mas"
    files = generate_scaffold(bp, scaf)
    assert "mas.yaml" in files
    assert "mas.lock.json" in files

    # Declarative mas.yaml is compact and human-editable
    raw_yaml = (scaf / "mas.yaml").read_text()
    parsed = yaml.safe_load(raw_yaml)
    assert parsed["version"] == "1.0"
    assert "project" in parsed and "architecture" in parsed and "roles" in parsed
    assert "architectures" not in parsed  # noisy score arrays live in mas.lock.json

    lock = json.loads((scaf / "mas.lock.json").read_text())
    assert lock["schema_version"] == "1.0"
    assert "main.py" in lock["files"]

    bp_loaded, _, _ = load_mas_yaml(scaf)
    assert bp_loaded.architecture.key == bp.architecture.key
    assert bp_loaded.framework.key == bp.framework.key
    assert len(bp_loaded.assignments) == len(bp.assignments)


def test_validate_clean_vs_mast_privilege_and_sarif_output(tmp_path: Path):
    bp = build_blueprint(
        str(EXAMPLES / "prd_fintech.md"),
        agents_files=[str(EXAMPLES / "roster.yaml")],
    )
    scaf = tmp_path / "val_mas"
    generate_scaffold(bp, scaf)

    # Freshly generated fintech scaffold passes cleanly with 0 errors and 0 warnings
    _, clean_findings = validate_target(scaf)
    assert clean_findings == []
    assert cli_main(["validate", str(scaf), "--strict"]) == 0

    # Introduce violations in mas.yaml:
    # 1. Assign read-only agent (gemini-flash) to a writing role (MAS007)
    # 2. Escalate writer autonomy to L4 on PCI-DSS project (MAS009)
    # 3. Set max_review_rounds: 0 (MAS003)
    # 4. Break SKILL.md frontmatter (MAS012)
    mas_data = yaml.safe_load((scaf / "mas.yaml").read_text())
    mas_data["architecture"]["max_review_rounds"] = 0
    for role in mas_data["roles"]:
        if role["writes"]:
            role["agent"] = "gemini-flash"
            role["autonomy"] = 4
            break
    (scaf / "mas.yaml").write_text(yaml.safe_dump(mas_data, sort_keys=False))

    bad_skill = scaf / ".agents" / "skills" / "bad" / "SKILL.md"
    bad_skill.parent.mkdir(parents=True)
    bad_skill.write_text("# Missing frontmatter\n")

    sarif_path = tmp_path / "out.sarif"
    rc = cli_main(["validate", str(scaf), "--format", "sarif", "-o", str(sarif_path)])
    assert rc == 1
    sarif = json.loads(sarif_path.read_text())
    assert sarif["version"] == "2.1.0"
    rule_ids = {r["ruleId"] for r in sarif["runs"][0]["results"]}
    assert {"MAS003", "MAS007", "MAS009", "MAS011", "MAS012"} <= rule_ids


def test_diff_and_sync_preserve_custom_blocks_and_protect_user_edits(tmp_path: Path):
    bp = build_blueprint(
        str(EXAMPLES / "prd_fintech.md"),
        agents_files=[str(EXAMPLES / "roster.yaml")],
    )
    scaf = tmp_path / "sync_mas"
    generate_scaffold(bp, scaf)

    # Initially zero diff
    entries0, _, _ = compute_scaffold_diff(scaf)
    assert all(e.action == "unchanged" for e in entries0)

    # 1. User adds custom domain rules inside <!-- masarch:custom --> in prompts/orchestrator.md
    orch_prompt = scaf / "prompts" / "orchestrator.md"
    txt = orch_prompt.read_text().replace(
        "<!-- Add custom domain rules or tool hints here; preserved across `mas-architect sync` -->",
        "Always enforce double-entry ledger invariants in PostgreSQL.",
    )
    orch_prompt.write_text(txt)

    # 2. User also hand-edits main.py directly
    main_py = scaf / "main.py"
    main_py.write_text(main_py.read_text() + "\n# USER_HAND_EDIT\n")

    # 3. User updates mas.yaml: switch framework from langgraph to crewai and orchestrator autonomy
    mas_data = yaml.safe_load((scaf / "mas.yaml").read_text())
    mas_data["roles"][0]["responsibilities"].append("Publish milestone burn-down")
    (scaf / "mas.yaml").write_text(yaml.safe_dump(mas_data, sort_keys=False))

    # Sync without --force updates prompts/orchestrator.md (preserving custom block!)
    # AND refuses to overwrite hand-edited main.py!
    rc_conflict = cli_main(["sync", str(scaf)])
    assert rc_conflict == 1
    updated_prompt = orch_prompt.read_text()
    assert "Publish milestone burn-down" in updated_prompt
    assert "Always enforce double-entry ledger invariants in PostgreSQL." in updated_prompt
    assert "# USER_HAND_EDIT" in main_py.read_text()

    # Sync WITH --force reconciles main.py cleanly
    rc_forced = cli_main(["sync", str(scaf), "--force"])
    assert rc_forced == 0
    assert "# USER_HAND_EDIT" not in main_py.read_text()
    assert cli_main(["diff", str(scaf), "--exit-code"]) == 0


def test_cli_orchestration_compiles_native_subagents_skills_and_host_docs(tmp_path: Path):
    bp = build_blueprint(
        "Build a modular TypeScript SaaS app with frontend, backend API, auth, and Postgres database.",
        agents_text="Claude Code for coding and planning; Gemini CLI for read-only review and research",
    )
    scaf = tmp_path / "cli_native"
    files = generate_scaffold(bp, scaf)
    assert "AGENTS.md" in files
    assert "CLAUDE.md" in files
    assert "GEMINI.md" in files
    assert ".agents/skills/mas-workflow/SKILL.md" in files
    assert any(f.startswith(".claude/agents/") for f in files)

    # Read-only reviewer subagent must NOT receive Edit/Write/Bash tools
    rev_files = [scaf / f for f in files if f.startswith(".claude/agents/") and "review" in f]
    assert rev_files
    rev_txt = rev_files[0].read_text()
    assert "tools: Read, Grep, Glob" in rev_txt
    assert "Bash" not in rev_txt

    # Validate passes including SKILL.md frontmatter check
    _, findings = validate_target(scaf)
    assert not [f for f in findings if f.severity == "error"]


def test_interactive_html_export_and_cost_breakdown(tmp_path: Path):
    bp = build_blueprint(
        str(EXAMPLES / "prd_fintech.md"),
        agents_files=[str(EXAMPLES / "roster.yaml")],
    )
    assert bp.cost_profile["estimated_total_tokens"] > 10_000
    assert "$" in bp.cost_profile["estimated_milestone_usd_range"]

    html_doc = render_html(bp)
    assert "<!DOCTYPE html>" in html_doc
    assert "<svg" in html_doc
    assert "Interactive MAS Topology" in html_doc
    assert "Per-Role Token &amp; Cost Breakdown" in html_doc

    # Verify </script> XSS escaping inside embedded JSON
    bp_xss = build_blueprint("Small CLI", agents_text="Evil</script><script>alert(1)//: coding, review")
    safe_html = render_html(bp_xss)
    assert "</script><script>" not in safe_html

    out_html = tmp_path / "report.html"
    assert cli_main(["plan", "Build a Go microservice", "--provider", "offline", "--format", "html", "-o", str(out_html)]) == 0
    assert out_html.exists()


def test_deep_brownfield_manifest_and_repo_drift_detection(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "packages" / "web").mkdir(parents=True)
    (repo / "packages" / "api").mkdir(parents=True)
    (repo / "pnpm-workspace.yaml").write_text("packages:\n  - 'packages/*'\n")
    (repo / "package.json").write_text(json.dumps({
        "name": "monorepo",
        "workspaces": ["packages/*"],
        "dependencies": {"next": "15.0.0", "stripe": "17.0.0", "next-auth": "5.0.0", "prisma": "6.0.0"},
    }))
    (repo / "SECURITY.md").write_text("All payment flows adhere to PCI-DSS and SOC2 controls.\n")
    (repo / "packages" / "web" / "index.ts").write_text("export const ok = true;\n")

    sig = inspect_repo(str(repo))
    assert "payments" in sig["components"]
    assert "auth" in sig["components"]
    assert "database" in sig["components"]
    assert "PCI-DSS" in sig["compliance"]
    assert sig["risk"] == "high"
    assert sig["parallelizability"] == "high"

    # Repo-vs-config drift check flags missing compliance & risk mismatch
    low_bp = build_blueprint("Simple internal tool", agents_files=[str(EXAMPLES / "roster.yaml")])
    scaf = tmp_path / "low_scaf"
    generate_scaffold(low_bp, scaf)
    _, drift_findings = validate_target(scaf, repo_path=repo)
    assert any(f.rule_id == "MAS013" for f in drift_findings)


def test_ollama_and_openai_compat_local_providers_and_skill_installer(tmp_path: Path, monkeypatch):
    class LocalLLMServer(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            body = {
                "choices": [{
                    "message": {
                        "content": json.dumps({"title": "LocalRustCLI", "size": "low", "languages": ["rust"]})
                    }
                }]
            }
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), LocalLLMServer)
    threading.Thread(target=srv.handle_request, daemon=True).start()
    threading.Thread(target=srv.handle_request, daemon=True).start()
    try:
        ollama = OllamaLLM(model="qwen3:8b", base_url=f"http://127.0.0.1:{srv.server_port}")
        res1 = ollama.complete_json("sys", "usr")
        assert res1["title"] == "LocalRustCLI"

        compat = OpenAICompatLLM(model="local-model", base_url=f"http://127.0.0.1:{srv.server_port}/v1")
        res2 = compat.complete_json("sys", "usr")
        assert res2["languages"] == ["rust"]
    finally:
        srv.server_close()

    # Skill installer writes valid SKILL.md across all agent hosts
    installed_paths = install_skill("all", dest_root=tmp_path)
    assert len(installed_paths) >= 5
    for p in installed_paths:
        assert Path(p).is_file()
        assert "mas-architect validate" in Path(p).read_text()
