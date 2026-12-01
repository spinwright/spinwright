from __future__ import annotations

import subprocess
from dataclasses import dataclass
from collections.abc import Iterable
from pathlib import Path

from spinwright.tools.edit import WorkspaceEscapeError, _resolve_within


@dataclass(frozen=True)
class RevertResult:
    reverted_paths: list[str]


def _git(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


# Suffixes of untracked files that may belong to a patch. Anything else the
# agent leaves behind (profiler dumps, build artifacts, scratch output from
# run_python) is not swept into the gated diff.
_NEW_FILE_SUFFIXES = frozenset({".py", ".pyi", ".pyx", ".pxd"})


def git_untracked(repo_dir: Path) -> set[str]:
    """Return repo-relative paths of untracked, non-ignored source files
    (see ``_NEW_FILE_SUFFIXES``), excluding anything under ``__pycache__``."""
    raw = _git(repo_dir, "ls-files", "--others", "--exclude-standard", "-z")
    out: set[str] = set()
    for rel in raw.split("\0"):
        if not rel:
            continue
        parts = Path(rel).parts
        if "__pycache__" in parts or Path(rel).suffix not in _NEW_FILE_SUFFIXES:
            continue
        out.add(rel)
    return out


def git_diff(repo_dir: Path, new_paths: Iterable[str] = ()) -> str:
    """Return the working-tree diff against HEAD (uncommitted changes).

    Untracked files are invisible to ``git diff``; any repo-relative paths in
    ``new_paths`` are first marked intent-to-add (``git add -N``) so they
    appear in the diff as new files.
    """
    new_paths = list(new_paths)
    if new_paths:
        _git(repo_dir, "add", "-N", "--", *new_paths)
    return _git(repo_dir, "diff", "HEAD")


def git_forget_new(repo_dir: Path, new_paths: Iterable[str]) -> None:
    """Drop intent-to-add index entries for ``new_paths`` (e.g. a new file the
    agent created and later deleted), leaving the working tree alone."""
    for rel in new_paths:
        _git(repo_dir, "rm", "--cached", "-q", "--ignore-unmatch", "--", rel)


def git_apply(repo_dir: Path, diff_text: str) -> bool:
    """Apply a unified diff (as produced by ``git_diff``) to the working tree
    via ``git apply`` reading from stdin. Returns True on success, False if the
    patch doesn't apply cleanly. Used to reconstruct a reverted optimization
    attempt so it can be committed and published for review."""
    if not diff_text.strip():
        return False
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "apply", "--whitespace=nowarn"],
        input=diff_text,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def git_revert_path(workspace_root: Path, repo_dir: Path, path: str) -> RevertResult:
    """Restore one path to HEAD via ``git checkout HEAD -- <rel_path>``.

    ``path`` may be absolute or relative; it's resolved against the workspace
    root and must remain inside it (same containment rules as edit_file). The
    path is then re-rooted against ``repo_dir`` for the git command since git
    needs paths relative to the repo.
    """
    abs_path = _resolve_within(workspace_root, path)
    try:
        rel = abs_path.relative_to(repo_dir.resolve())
    except ValueError:
        raise WorkspaceEscapeError(
            f"path {path!r} is inside the workspace but not under the repo dir "
            f"{repo_dir} — git cannot revert it"
        )
    _git(repo_dir, "checkout", "HEAD", "--", str(rel))
    return RevertResult(reverted_paths=[str(abs_path)])


def git_revert_all(repo_dir: Path, new_paths: Iterable[str] = ()) -> RevertResult:
    """Restore every tracked file in the repo to HEAD. Untracked files are
    left in place (so a newly-created extraction won't be deleted), except
    the repo-relative ``new_paths``, which are unstaged and deleted (these are
    files created by a rejected patch; see ``git_diff``)."""
    new_paths = list(new_paths)
    # List files that differ from HEAD so we can report what was reverted.
    raw = _git(repo_dir, "diff", "--name-only", "HEAD")
    changed = [line for line in raw.splitlines() if line]
    if changed:
        _git(repo_dir, "checkout", "HEAD", "--", ".")
    git_forget_new(repo_dir, new_paths)
    for rel in new_paths:
        (repo_dir / rel).unlink(missing_ok=True)
    reverted = dict.fromkeys([*changed, *new_paths])
    return RevertResult(
        reverted_paths=[str((repo_dir / p).resolve()) for p in reverted]
    )
