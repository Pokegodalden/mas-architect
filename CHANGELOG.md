# Changelog

All notable changes to `mas-architect` are documented in this file.

## [0.3.0] - 2026-11-27

### Added
- **MAS Lifecycle & Governance CLI:** Added `validate` (alias `doctor`), `diff`, `sync`, and `install-skill` subcommands turning `mas-architect` into a Day-1 + Day-2 governance control plane ("Terraform + ESLint for MAS").
- **Declarative `mas.yaml` v1 + `mas.lock.json`:** Split the ~40-line human-editable `mas.yaml` specification from computed scores and SHA-256 managed-file digests in `mas.lock.json` (retaining backward compatibility with v0.2 YAML dumps).
- **MAST, Privilege & Drift Validator (`MAS001`–`MAS013`):** Static checks for writer/reviewer monoculture, missing clean-context reviewers, unbounded loops, read-only privilege leaks, high-risk autonomy caps, `SKILL.md` frontmatter validity, scaffold drift, and live `--repo` drift, with `text`, `json`, and **SARIF 2.1.0** (`--format sarif`) output.
- **Safe Declarative Sync (`mas-architect diff` / `sync`):** Hash-tracked updates with `<!-- masarch:custom:start/end -->` preservation in `prompts/*.md` and `AGENTS.md`, refusing to clobber user-modified code unless `--force` is passed.
- **Deep Runnable Scaffolds & Native Coding-Agent Configs:** Upgraded all 10 framework targets (`google_adk` Coordinator/Parallel/Loop/Sequential mapping, `pydantic_ai` typed `MASDeps` + review loop, `ms_agent_framework`, TypeScript `mastra` `Agent` + `Mastra` wiring, `openai_agents` review loop) and native coding-agent CLI compilation (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.claude/agents/*.md`, `.agents/skills/mas-workflow/SKILL.md`, `worktrees.sh`).
- **Interactive HTML Blueprint Export (`--format html`):** Self-contained, zero-CDN dark/light visual dashboard with clickable SVG topology, role inspector, score bars, and token/USD cost table.
- **Concrete Token & USD Cost Modeling (`cost.py`):** Per-role input/output token and milestone USD range estimation across a curated 2026 model pricing catalog.
- **Deep Brownfield & Local/OpenRouter Providers:** Manifest dependency parsing (`pyproject.toml`, `package.json`, `go.mod`, `Cargo.toml`, workspaces) and `ollama`, `openrouter`, and `openai_compat` (`MASARCH_BASE_URL`) LLM providers.
- **GitHub Action & Supply Chain:** Added root `action.yml`, MIT `LICENSE`, `SECURITY.md`, and OIDC PyPI release workflow with Sigstore attestations.

## [0.2.1] - 2026-11-24

### Security
- Replaced `importlib.util.find_spec` with static `importlib.metadata` discovery and restricted `PATH` probing to absolute directories.
- Blocked HTTP redirects on authenticated LLM calls, enforced HTTPS for remote endpoints, validated model slugs, and redacted secret tokens from error logs.
- Added monotonic LLM safety floors preventing indirect prompt injection from downgrading `risk=high`, wiping `compliance`, or escalating `autonomy_preference`.
- Enforced `can_write: false` as a hard privilege boundary, fixed LangGraph `"NOT APPROVED"` substring bypass and fail-open review loops, ordered `devops` writers before review/security gates, and hardened scaffold `O_NOFOLLOW` writes, `.dockerignore`, and non-root `Dockerfile`s.

## [0.2.0] - 2026-11-23

- Initial public release of `mas-architect` CLI, deterministic scoring engine, 10 framework targets, and `SKILL.md`.
