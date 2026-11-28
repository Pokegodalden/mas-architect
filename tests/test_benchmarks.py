"""Golden calibration & benchmark suite across 15 real-world project archetypes.

Locks in architecture, overlay, autonomy, and framework scoring calibration so
heuristic or scoring tweaks never silently regress recommendations.
"""
from __future__ import annotations

import pytest

from masarch import Level, build_blueprint

MIXED_ROSTER = (
    "Claude Opus: planning, architecture, review, security, coding, requirements (expensive, 3 parallel); "
    "Claude Sonnet: coding, testing, docs, devops, design (3 parallel); "
    "GPT-5-mini: review, testing, research (cheap, read-only, 6 parallel); "
    "Gemini Flash: research, docs, data (cheap, read-only, 8 parallel)"
)

ARCHETYPES = [
    # (id, idea, roster_text, expected_archs, expected_max_writer_autonomy, expected_overlay_or_none)
    (
        "01_weekend_cli",
        "Build a tiny weekend Python CLI script to batch-resize JPEGs. Personal hobby project, low budget.",
        "Claude Sonnet for coding and review",
        {"single_agent"},
        3,
        None,
    ),
    (
        "02_tight_compiler",
        "Implement a single-binary recursive-descent bytecode compiler and solver in Rust with tightly shared AST state.",
        MIXED_ROSTER,
        {"single_agent", "orchestrator_worker"},
        2,
        "generator_verifier",
    ),
    (
        "03_hipaa_telehealth",
        "# PRD: CareBridge HIPAA Telehealth Portal\n## Problem\nClinics need HIPAA-compliant patient records (PHI), video scheduling, RBAC auth, audit logs, Postgres database, React frontend, Python FastAPI backend, and Kubernetes CI/CD.\n## Target Users\n- Doctors\n- Patients\n## Goals\n- Zero PHI leaks\n## Functional Requirements\n- Patient intake\n- E-prescriptions\n- Audit trail\n## Acceptance Criteria\n- Passes HIPAA & SOC2 security audit and integration test suite.",
        MIXED_ROSTER,
        {"hierarchical", "orchestrator_worker", "sequential_pipeline"},
        2,
        "generator_verifier",
    ),
    (
        "04_pci_payments_api",
        "Build a PCI-DSS cardholder tokenization and Stripe webhook ledger microservice in Go with OpenAPI contract tests.",
        MIXED_ROSTER,
        {"orchestrator_worker", "sequential_pipeline", "single_agent"},
        2,
        "generator_verifier",
    ),
    (
        "05_security_vuln_survey",
        "Open-ended research project to survey, compare, and investigate 60 open-source MCP servers for security vulnerabilities.",
        "Gemini Flash (6 parallel, cheap, read-only) for research; Claude Opus for planning, review and docs",
        {"swarm", "orchestrator_worker"},
        3,
        "blackboard",
    ),
    (
        "06_enterprise_microservices",
        "Build a large multi-tenant enterprise e-commerce marketplace platform at scale with separate microservices for frontend, backend API, auth, payments, search, notifications, analytics, admin panel, and Kubernetes deployment.",
        MIXED_ROSTER,
        {"hierarchical", "orchestrator_worker"},
        2,
        "generator_verifier",
    ),
    (
        "07_typescript_mastra_saas",
        "Build a medium-sized modular TypeScript web dashboard with auth, backend API, search, and Postgres database.",
        "GPT-5 for planning, architecture, review; GPT-5-mini for coding, testing, research (4 parallel)",
        {"orchestrator_worker", "hierarchical"},
        2,
        "generator_verifier",
    ),
    (
        "08_dotnet_enterprise_workflow",
        "Build a modular C# ASP.NET enterprise document-processing API with auth, database, search, and notifications.",
        MIXED_ROSTER,
        {"orchestrator_worker", "hierarchical", "sequential_pipeline"},
        2,
        "generator_verifier",
    ),
    (
        "09_coding_agents_only",
        "Build a full-stack React and Python FastAPI task tracker with auth, realtime websockets, and Docker.",
        "Claude Code for coding, planning, testing (3 parallel); OpenAI Codex CLI for review and research (3 parallel)",
        {"orchestrator_worker", "hierarchical"},
        2,
        "generator_verifier",
    ),
    (
        "10_ml_rag_pipeline",
        "Build a Python RAG & LLM evaluation pipeline with Airflow data ingestion, embeddings warehouse, classifier benchmarks, and REST API.",
        MIXED_ROSTER,
        {"orchestrator_worker", "hierarchical"},
        2,
        "generator_verifier",
    ),
    (
        "11_solo_agent_sequential",
        "Build a small personal markdown static blog generator script in Python.",
        "Claude Sonnet (1 parallel) for coding",
        {"single_agent"},
        2,
        None,
    ),
    (
        "12_regulated_gdpr_pipeline",
        "# PRD: EuroConsent GDPR Data Subject Request Pipeline\n## Problem\nAutomate GDPR personal data deletion across services.\n## Target Users\n- DPOs\n## Goals\n- 100% auditability\n## Functional Requirements\n- Auth & SSO\n- Backend API\n- Database schema\n- Notifications\n## Non-Functional Requirements\n- Strict GDPR & SOC2 compliance\n## Acceptance Criteria\n- Deterministic verification tests pass.",
        MIXED_ROSTER,
        {"sequential_pipeline", "orchestrator_worker"},
        2,
        "generator_verifier",
    ),
    (
        "13_mobile_cross_platform",
        "Build a Flutter / Dart iOS and Android fitness app with backend API, auth, push notifications, and analytics.",
        MIXED_ROSTER,
        {"orchestrator_worker", "hierarchical"},
        2,
        "generator_verifier",
    ),
    (
        "14_overnight_low_risk_sandbox",
        "Run unattended overnight in a personal sandbox to build a modular toy Python plugin collection with unit tests.",
        MIXED_ROSTER,
        {"orchestrator_worker", "single_agent"},
        3,
        "generator_verifier",
    ),
    (
        "15_human_in_loop_crypto_wallet",
        "Build a production crypto wallet signing service in Rust. Review everything step by step with me, human in the loop.",
        MIXED_ROSTER,
        {"single_agent", "orchestrator_worker", "sequential_pipeline"},
        1,
        "generator_verifier",
    ),
]


@pytest.mark.parametrize(
    "case_id,idea,roster_txt,expected_archs,max_writer_auto,expected_overlay",
    ARCHETYPES,
    ids=[a[0] for a in ARCHETYPES],
)
def test_golden_archetype_calibration(
    case_id: str,
    idea: str,
    roster_txt: str,
    expected_archs: set[str],
    max_writer_auto: int,
    expected_overlay: str | None,
):
    bp = build_blueprint(idea, agents_text=roster_txt)
    assert bp.architecture.key in expected_archs, f"{case_id}: got {bp.architecture.key}"
    if expected_overlay:
        assert expected_overlay in bp.overlays, f"{case_id}: missing overlay {expected_overlay}"
    for a in bp.assignments:
        if a.role.writes:
            assert a.autonomy <= max_writer_auto, f"{case_id}: writer {a.role.key} got L{a.autonomy} > L{max_writer_auto}"

    # Specific framework affinity assertions
    if case_id == "08_dotnet_enterprise_workflow":
        assert bp.framework.key in ("ms_agent_framework", "langgraph")
    elif case_id == "09_coding_agents_only":
        assert bp.framework.key == "cli_orchestration"
    elif case_id == "03_hipaa_telehealth":
        assert bp.profile.risk == Level.HIGH
        assert "HIPAA" in bp.profile.compliance
        assert any("security" in a.role.key for a in bp.assignments)
