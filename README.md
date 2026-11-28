# mas-architect

The **framework-agnostic Multi-Agent System (MAS) planner, governance validator & scaffold compiler** ("Terraform + ESLint for Multi-Agent Systems").

Give `mas-architect`:
1. A **project idea** of any maturity — from a one-line prompt to a directory of PRDs/URDs + an existing brownfield `--repo`.
2. Your **available agents** — via a YAML/JSON roster, free-text description, and/or environment auto-discovery.

And it manages the entire Day-1 → Day-2+ lifecycle:
- **`plan`**: Normalized gap-filled PRD + clarifying questions, scored MAS topology + overlays, Mermaid & **self-contained interactive HTML** (`--format html`) diagrams, concrete **per-role token & USD milestone cost estimates**, and a runnable scaffold with a concise declarative **`mas.yaml`** + **`mas.lock.json`**.
- **`validate` (`doctor`)**: Static governance & CI linter checking **Berkeley MAST failure modes**, writer/reviewer monoculture, privilege boundaries (`can_write: false`), high-risk autonomy caps, `SKILL.md` frontmatter, scaffold drift, and live `--repo` drift — outputting terminal text, JSON, or **SARIF 2.1.0** for GitHub Code Scanning.
- **`diff` & `sync`**: Hash-safe Day-2 reconciliation when `mas.yaml` changes, preserving team-authored `<!-- masarch:custom -->` sections inside `prompts/*.md` and `AGENTS.md` while refusing to clobber user-edited code without `--force`.
- **10 Full Targets**: Runnable topology-aware code for **LangGraph**, **CrewAI**, **OpenAI Agents SDK**, **Claude Agent SDK**, **Google ADK**, **Microsoft Agent Framework**, **Pydantic AI**, **Mastra (TypeScript)**, **Plain Python**, plus native **Coding-Agent CLI configs** (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.claude/agents/*.md`, `.agents/skills/mas-workflow/SKILL.md`, `worktrees.sh`).

## Install

```bash
pip install -e ".[dev]"
# Install the Agent Skill into Antigravity / Claude Code / Codex / Gemini CLI / Cursor:
mas-architect install-skill --target all --global
```

Only hard dependency: `pyyaml`. Works **100% offline** in deterministic mode, or with `anthropic`, `openai`, `gemini`, `openrouter`, `ollama` (local), or any OpenAI-compatible gateway (`MASARCH_BASE_URL`).

## Usage

### 1. Day-1: Plan & Generate a Scaffold + Interactive HTML Report
```bash
mas-architect plan examples/prd_fintech.md \
  --agents examples/roster.yaml \
  --discover \
  --scaffold ./mas-fintech \
  --format html -o ./mas-fintech/blueprint.html
```

### 2. Day-2: Edit `mas.yaml`, Preview Diffs & Sync Safely
```bash
# Edit ./mas-fintech/mas.yaml (e.g., swap a model, add an overlay, or adjust autonomy)
mas-architect diff ./mas-fintech
mas-architect sync ./mas-fintech
```

### 3. Audit & Gate in CI (Text, JSON, or SARIF 2.1.0)
```bash
mas-architect validate ./mas-fintech --repo . --strict
mas-architect validate ./mas-fintech --format sarif -o mas-architect.sarif
```

Or use the bundled GitHub Action directly in `.github/workflows/mas-lint.yml`:
```yaml
- uses: Pokegodalden/mas-architect@v0.3.0
  with:
    target: ./mas-fintech
    repo: .
    strict: "true"
    upload_sarif: "true"
```

### 4. Local & Open-Weight Models (Ollama / vLLM / OpenRouter)
```bash
mas-architect plan "Build a Rust log parser CLI" --provider ollama --model qwen3:8b
mas-architect plan examples/prd_fintech.md --provider openrouter --model deepseek/deepseek-r1
```

## Python API

```python
from masarch import build_blueprint, generate_scaffold, render_html, sync_scaffold, validate_target

bp = build_blueprint("examples/prd_fintech.md", agents_files=["examples/roster.yaml"])
generate_scaffold(bp, "./generated-mas")
_, findings = validate_target("./generated-mas")
html_dashboard = render_html(bp)
```

## License

MIT — see [LICENSE](LICENSE) and [SECURITY.md](SECURITY.md).
