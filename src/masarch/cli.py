"""Command-line interface for mas-architect (plan, validate, diff, sync, discover, init-roster, install-skill)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .engine import build_blueprint
from .html_report import render_html
from .intake import MAX_IDEA_BYTES, load_overrides
from .knowledge import FRAMEWORKS
from .llm import PROVIDERS, LLMError, get_llm
from .render import render_json, render_markdown, render_yaml
from .roster import discover, roster_to_yaml
from .scaffold import generate_scaffold
from .skill_installer import HOST_SKILL_PATHS, install_skill
from .spec import answer_to_override
from .sync import compute_scaffold_diff, render_diff_text, sync_scaffold
from .validate import (
    render_validation_json,
    render_validation_sarif,
    render_validation_text,
    validate_target,
)

STARTER_ROSTER = """# Available agents for your project.
# capabilities: planning, requirements, architecture, coding, review, testing,
#               research, design, docs, devops, security, data
agents:
  - name: claude-opus
    kind: llm
    model: claude-opus-4-5
    provider: anthropic
    capabilities: [planning, architecture, review, security, coding]
    strength: high
    cost_tier: high
    can_write: true
    max_parallel: 2

  - name: claude-sonnet
    kind: coding_agent
    model: claude-sonnet-4-5
    provider: anthropic
    capabilities: [coding, testing, docs, devops, research]
    strength: high
    cost_tier: medium
    can_write: true
    max_parallel: 3

  - name: gemini-flash
    kind: llm
    model: gemini-2.5-flash
    provider: google
    capabilities: [research, testing, docs]
    strength: medium
    cost_tier: low
    can_write: false
    max_parallel: 6
"""


def _write_cli_output(out_arg: str | None, rendered: str, label: str = "output") -> int:
    if not out_arg:
        print(rendered)
        return 0
    out_path = Path(out_arg)
    if out_path.is_symlink():
        print(f"Error: refusing to overwrite symlink: {out_path}", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(f"Wrote {label} to {out_arg}", file=sys.stderr)
    return 0


def _interactive_answers(bp) -> dict:
    """Prompt the user in the terminal for any unanswered clarifying questions."""
    overrides: dict = {}
    qs = [q for q in bp.spec.open_questions if q.field and q.options]
    if not qs:
        return overrides
    print("\n--- Clarifying questions (press Enter to keep default) ---", file=sys.stderr)
    for q in qs:
        labels = list(q.options)
        print(f"\n{q.text}", file=sys.stderr)
        if q.why:
            print(f"  ({q.why})", file=sys.stderr)
        for i, lbl in enumerate(labels, 1):
            print(f"  {i}. {lbl}", file=sys.stderr)
        try:
            ans = input("Choice [number or Enter to skip]: ").strip()
        except EOFError:
            break
        if ans:
            try:
                overrides.update(answer_to_override(q, ans))
            except ValueError as e:
                print(f"  Skipping: {e}", file=sys.stderr)
    return overrides


def _cmd_plan(args: argparse.Namespace) -> int:
    try:
        llm = get_llm(args.provider, args.model)
        overrides = load_overrides(args.overrides)
        idea_src = sys.stdin.read(MAX_IDEA_BYTES) if args.idea == "-" else args.idea
        bp = build_blueprint(
            idea_src,
            agents_files=args.agents,
            agents_text=args.agents_text,
            do_discover=args.discover,
            repo_path=args.repo,
            overrides=overrides,
            preferred_framework=args.framework,
            critique=args.critique,
            llm=llm,
        )
    except (LLMError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    if args.interactive and bp.spec.open_questions:
        new_ov = _interactive_answers(bp)
        if new_ov:
            overrides.update(new_ov)
            bp = build_blueprint(
                idea_src,
                agents_files=args.agents,
                agents_text=args.agents_text,
                do_discover=args.discover,
                repo_path=args.repo,
                overrides=overrides,
                preferred_framework=args.framework,
                critique=args.critique,
                llm=llm,
            )

    if args.format == "json":
        rendered = render_json(bp)
    elif args.format == "yaml":
        rendered = render_yaml(bp)
    elif args.format == "html":
        rendered = render_html(bp)
    else:
        rendered = render_markdown(bp)

    rc = _write_cli_output(args.out, rendered, label="blueprint")
    if rc != 0:
        return rc

    if args.scaffold:
        try:
            files = generate_scaffold(bp, args.scaffold)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        print(f"Generated {len(files)} scaffold files in {args.scaffold}/:", file=sys.stderr)
        for f in files:
            print(f"  - {f}", file=sys.stderr)

    if getattr(args, "strict", False) and bp.warnings:
        print(f"Strict mode failed with {len(bp.warnings)} warning(s):", file=sys.stderr)
        for w in bp.warnings:
            print(f"  - {w}", file=sys.stderr)
        return 1

    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        bp, findings = validate_target(
            args.target,
            repo_path=args.repo,
            check_drift=not args.no_drift,
        )
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    if args.format == "json":
        rendered = render_validation_json(bp, findings)
    elif args.format == "sarif":
        rendered = render_validation_sarif(findings)
    else:
        rendered = render_validation_text(bp, findings)

    rc = _write_cli_output(args.out, rendered, label="validation report")
    if rc != 0:
        return rc

    errors = sum(1 for f in findings if f.severity == "error")
    warns = sum(1 for f in findings if f.severity == "warning")
    if errors > 0 or (args.strict and warns > 0):
        return 1
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    try:
        entries, _, _ = compute_scaffold_diff(args.target)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    print(render_diff_text(entries))
    has_changes = any(e.action != "unchanged" for e in entries)
    if args.exit_code and has_changes:
        return 1
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    try:
        report = sync_scaffold(args.target, force=args.force, dry_run=args.dry_run)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    prefix = "[dry-run] Would write" if args.dry_run else "Synced"
    if report.written:
        print(f"{prefix} {len(report.written)} file(s) in {args.target}:", file=sys.stderr)
        for rel in report.written:
            print(f"  - {rel}", file=sys.stderr)
    elif not report.skipped_conflicts:
        print("Scaffold is already up to date with mas.yaml.", file=sys.stderr)

    if report.skipped_conflicts:
        print(
            f"Skipped {len(report.skipped_conflicts)} locally modified file(s) (run `mas-architect diff` or pass `--force`):",
            file=sys.stderr,
        )
        for rel in report.skipped_conflicts:
            print(f"  ! {rel}", file=sys.stderr)
        return 1
    return 0


def _cmd_discover(args: argparse.Namespace) -> int:
    agents, installed = discover()
    if args.yaml:
        print(roster_to_yaml(agents))
        return 0
    print(f"Discovered {len(agents)} agent(s):")
    for a in agents:
        print(f"  - {a.name} [{a.kind}, {a.provider}, strength={a.strength.value}, cost={a.cost_tier.value}] ({a.notes})")
    if not agents:
        print("  (none found on PATH or via API key env vars)")
    print(f"\nInstalled MAS frameworks ({len(installed)}):")
    for fw in sorted(installed):
        print(f"  - {FRAMEWORKS[fw].name} ({fw})")
    if not installed:
        print("  (none installed in this Python environment)")
    return 0


def _cmd_init_roster(args: argparse.Namespace) -> int:
    target = Path(args.out)
    if target.is_symlink():
        print(f"Refusing to overwrite symlink {target}", file=sys.stderr)
        return 2
    if target.exists() and not args.force:
        print(f"Refusing to overwrite existing {target} (pass --force)", file=sys.stderr)
        return 1
    target.write_text(STARTER_ROSTER, encoding="utf-8")
    print(f"Wrote starter roster to {target}")
    return 0


def _cmd_install_skill(args: argparse.Namespace) -> int:
    try:
        written = install_skill(args.target, dest_root=args.dest, global_install=args.global_install)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    for p in written:
        print(f"Installed mas-architect SKILL.md -> {p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mas-architect",
        description="Design, validate, diff, and sync Multi-Agent System blueprints and scaffolds.",
    )
    p.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    provider_choices = ["auto", "offline", *sorted(PROVIDERS)]

    pl = sub.add_parser("plan", help="Analyse an idea + agent roster and output a MAS blueprint")
    pl.add_argument("idea", help="Project idea text, path to a file/folder of PRD/URD docs, or '-' for stdin")
    pl.add_argument("-a", "--agents", action="append", help="Path to a YAML/JSON agent roster (repeatable)")
    pl.add_argument("--agents-text", help="Free-text description of available agents (or path to a text file)")
    pl.add_argument("--discover", action="store_true", help="Auto-discover coding-agent CLIs, API keys and installed frameworks")
    pl.add_argument("--repo", help="Existing repository directory to inspect for languages, manifests, tests and CI")
    pl.add_argument("--provider", default="auto", choices=provider_choices,
                    help="LLM provider for semantic refinement (default: auto, falls back to offline)")
    pl.add_argument("--model", help="Override the provider's default model")
    pl.add_argument("--critique", action="store_true", help="Run a second LLM pass to critique the generated blueprint")
    pl.add_argument("--overrides", help="YAML/JSON file with explicit ProjectProfile field overrides")
    pl.add_argument("--framework", choices=sorted(FRAMEWORKS), help="Force a specific framework")
    pl.add_argument("-f", "--format", default="md", choices=["md", "json", "yaml", "html"], help="Output format (default: md)")
    pl.add_argument("-o", "--out", help="Write rendered blueprint to this file instead of stdout")
    pl.add_argument("--scaffold", help="Directory in which to generate a runnable scaffold/config")
    pl.add_argument("-i", "--interactive", action="store_true", help="Answer clarifying questions interactively and re-plan")
    pl.add_argument("--strict", action="store_true", help="Exit with code 1 if any blueprint warnings are present (CI gate)")
    pl.set_defaults(func=_cmd_plan)

    va = sub.add_parser("validate", aliases=["doctor"], help="Audit mas.yaml, prompts & SKILL.md for MAST, privilege & drift issues")
    va.add_argument("target", nargs="?", default=".", help="Path to mas.yaml or scaffold directory (default: .)")
    va.add_argument("--repo", help="Live repository path to check for repo-vs-config drift")
    va.add_argument("--no-drift", action="store_true", help="Skip scaffold file drift checks (validate mas.yaml only)")
    va.add_argument("-f", "--format", default="text", choices=["text", "json", "sarif"], help="Report format (default: text)")
    va.add_argument("-o", "--out", help="Write validation report to this file instead of stdout")
    va.add_argument("--strict", action="store_true", help="Treat warnings as non-zero exit failures")
    va.set_defaults(func=_cmd_validate)

    df = sub.add_parser("diff", help="Show unified diffs between on-disk scaffold files and mas.yaml")
    df.add_argument("target", nargs="?", default=".", help="Scaffold directory containing mas.yaml (default: .)")
    df.add_argument("--exit-code", action="store_true", help="Exit with code 1 when diffs are present")
    df.set_defaults(func=_cmd_diff)

    sy = sub.add_parser("sync", help="Reconcile scaffold & prompt files with mas.yaml while preserving custom blocks")
    sy.add_argument("target", nargs="?", default=".", help="Scaffold directory containing mas.yaml (default: .)")
    sy.add_argument("--force", action="store_true", help="Overwrite files modified outside custom blocks")
    sy.add_argument("--dry-run", action="store_true", help="Preview files that would be updated without writing")
    sy.set_defaults(func=_cmd_sync)

    di = sub.add_parser("discover", help="Inspect available coding agents, API keys and installed frameworks")
    di.add_argument("--yaml", action="store_true", help="Emit discovered agents as a reusable YAML roster")
    di.set_defaults(func=_cmd_discover)

    ir = sub.add_parser("init-roster", help="Write a starter roster.yaml")
    ir.add_argument("-o", "--out", default="roster.yaml")
    ir.add_argument("--force", action="store_true")
    ir.set_defaults(func=_cmd_init_roster)

    sk = sub.add_parser("install-skill", help="Install the mas-architect SKILL.md into coding-agent hosts")
    sk.add_argument("--target", default="agents", choices=[*sorted(HOST_SKILL_PATHS), "all"],
                    help="Agent host target (default: agents -> .agents/skills/)")
    sk.add_argument("--dest", default=".", help="Workspace root directory (ignored when --global is set)")
    sk.add_argument("--global", dest="global_install", action="store_true", help="Install into user home directory (~/.claude/skills, ~/.gemini/skills, etc.)")
    sk.set_defaults(func=_cmd_install_skill)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
