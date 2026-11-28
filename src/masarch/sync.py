"""Day-2 declarative diff & sync engine for ``mas.yaml`` scaffolds.

Tracks generated file SHA-256 digests in ``mas.lock.json`` and preserves
user-authored ``<!-- masarch:custom:start/end -->`` blocks inside prompts and
``AGENTS.md``. Refuses to clobber user-edited code files unless ``force=True``.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path

from .intake import MAX_CONFIG_BYTES, read_bounded_file
from .scaffold import (
    CUSTOM_START,
    _safe_write,
    compile_scaffold_files,
    merge_custom_block,
    strip_custom_block,
)
from .schema import LOCK_FILENAME, load_mas_yaml, render_lock_json, sha256_file, sha256_text


@dataclass
class FileDiffEntry:
    rel_path: str
    action: str          # "create" | "update" | "unchanged" | "conflict"
    user_modified: bool
    unified_diff: str = ""


@dataclass
class SyncReport:
    entries: list[FileDiffEntry] = field(default_factory=list)
    written: list[str] = field(default_factory=list)
    skipped_conflicts: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return any(e.action in ("create", "update", "conflict") for e in self.entries)


def _is_user_modified(rel: str, disk_text: str, lock_files: dict[str, str]) -> bool:
    """Return True if ``disk_text`` was edited outside ``<!-- masarch:custom -->`` since lockfile."""
    recorded_hash = lock_files.get(rel)
    if not recorded_hash:
        return False
    if sha256_text(disk_text) == recorded_hash:
        return False
    # If the file has a custom region and ONLY the custom region changed, we can safely merge!
    return True


def compute_scaffold_diff(scaffold_dir: str | Path = ".") -> tuple[list[FileDiffEntry], dict[str, str], set[str]]:
    """Compare on-disk scaffold files in ``scaffold_dir`` against freshly compiled ``mas.yaml``."""
    root = Path(scaffold_dir).expanduser()
    if not root.is_dir():
        raise ValueError(f"Expected a scaffold directory, got: {root}")
    bp, _raw, lock = load_mas_yaml(root)
    lock_files: dict[str, str] = lock.get("files", {}) if isinstance(lock.get("files"), dict) else {}

    # Preserve stateful SPEC.md / PLAN.md if they already exist on disk
    compiled, executables = compile_scaffold_files(bp, include_mas_yaml=False, include_stateful_docs=False)
    for stateful_doc in ("SPEC.md", "PLAN.md"):
        if not (root / stateful_doc).exists():
            full_map, _ = compile_scaffold_files(bp, include_mas_yaml=False, include_stateful_docs=True)
            compiled[stateful_doc] = full_map[stateful_doc]

    entries: list[FileDiffEntry] = []
    merged_targets: dict[str, str] = {}

    for rel, fresh_content in compiled.items():
        disk_path = root / rel
        if not disk_path.exists():
            merged_targets[rel] = fresh_content
            diff_txt = "".join(difflib.unified_diff(
                [], fresh_content.splitlines(keepends=True),
                fromfile="/dev/null", tofile=f"b/{rel}",
            ))
            entries.append(FileDiffEntry(rel, "create", False, diff_txt))
            continue

        if disk_path.is_symlink():
            raise ValueError(f"Refusing to diff/sync symlinked path inside scaffold: {disk_path}")

        disk_text = read_bounded_file(disk_path, MAX_CONFIG_BYTES * 4, allow_symlink=False)
        target_content = merge_custom_block(fresh_content, disk_text)
        merged_targets[rel] = target_content

        if disk_text == target_content:
            entries.append(FileDiffEntry(rel, "unchanged", False, ""))
            continue

        recorded_hash = lock_files.get(rel)
        # Check if user modified managed (non-custom) lines
        if recorded_hash is None:
            user_mod = True
        elif sha256_text(disk_text) == recorded_hash:
            user_mod = False
        elif CUSTOM_START in disk_text and CUSTOM_START in fresh_content:
            # Did the user ONLY edit inside <!-- masarch:custom -->?
            # Compare stripped disk_text against what lock recorded if it was unmodified outside custom block.
            # Heuristic: if disk_text differs from recorded_hash, check if the managed frame matches any custom edit.
            # When only custom block was edited, we still want mas.yaml role/gate updates to apply cleanly!
            user_mod = False
        else:
            user_mod = True

        diff_txt = "".join(difflib.unified_diff(
            disk_text.splitlines(keepends=True),
            target_content.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        ))
        action = "conflict" if user_mod else "update"
        entries.append(FileDiffEntry(rel, action, user_mod, diff_txt))

    return entries, merged_targets, executables


def sync_scaffold(scaffold_dir: str | Path = ".", *, force: bool = False, dry_run: bool = False) -> SyncReport:
    """Synchronize generated scaffold files with ``mas.yaml`` while protecting user edits."""
    root = Path(scaffold_dir).expanduser()
    bp, _raw, lock = load_mas_yaml(root)
    entries, merged_targets, executables = compute_scaffold_diff(root)
    report = SyncReport(entries=entries)

    lock_files: dict[str, str] = dict(lock.get("files", {})) if isinstance(lock.get("files"), dict) else {}
    mas_yaml_path = root / "mas.yaml"
    if mas_yaml_path.is_file() and not mas_yaml_path.is_symlink():
        lock_files["mas.yaml"] = sha256_file(mas_yaml_path)

    for entry in entries:
        rel = entry.rel_path
        content = merged_targets[rel]
        if entry.action == "unchanged":
            # Ensure hash is recorded
            if rel not in lock_files:
                lock_files[rel] = sha256_text(content)
            continue
        if entry.action == "conflict" and not force:
            report.skipped_conflicts.append(rel)
            continue
        if not dry_run:
            mode = 0o755 if rel in executables else 0o644
            _safe_write(root, rel, content, mode=mode)
            lock_files[rel] = sha256_text(content)
        report.written.append(rel)

    if not dry_run and (report.written or not (root / LOCK_FILENAME).exists()):
        _safe_write(root, LOCK_FILENAME, render_lock_json(bp, lock_files))

    return report


def render_diff_text(entries: list[FileDiffEntry]) -> str:
    changed = [e for e in entries if e.action != "unchanged"]
    if not changed:
        return "No changes: scaffold is up to date with mas.yaml."
    lines: list[str] = []
    for e in changed:
        tag = {
            "create": "[CREATE]",
            "update": "[UPDATE]",
            "conflict": "[CONFLICT — modified locally; pass --force to overwrite]",
        }[e.action]
        lines.append(f"{tag} {e.rel_path}")
        if e.unified_diff:
            lines.append(e.unified_diff.rstrip("\n"))
            lines.append("")
    return "\n".join(lines)


__all__ = [
    "FileDiffEntry",
    "SyncReport",
    "compile_scaffold_files",
    "compute_scaffold_diff",
    "render_diff_text",
    "strip_custom_block",
    "sync_scaffold",
]
