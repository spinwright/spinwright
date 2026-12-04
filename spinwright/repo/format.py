"""Run the target repo's own formatter after patches are integrated.

Patches and harnesses written by the worker may not match the project's
style (import order, line wrapping, lint rules). After the loop, the
regression check and any ``--always-publish`` review commit, ``spinwright
run`` can run a configured shell command (e.g. ``ruff format``, or
``ruff check --fix --exit-zero && nox -s format``) in the workspace repo
with the workspace venv first on ``PATH``, so project tools (nox, ruff, ...)
installed by ``prep`` resolve.

Only the files spinwright's commits touched (patches and the extraction
harness, i.e. everything since the unchanged code) are kept: if the repo
isn't fully formatted already, changes the formatter makes elsewhere are
reverted so the PR stays limited to spinwright's work. The result is
one extra commit. Formatting never blocks publishing: on failure any
partial changes are reverted and the reason is reported.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from spinwright.repo import workspace as workspace_mod
from spinwright.repo.workspace import Workspace

DEFAULT_TIMEOUT_SECONDS = 600.0


@dataclass
class FormatResult:
    command: str
    ran: bool = False
    commit_sha: str | None = None
    formatted_paths: list[str] = field(default_factory=list)
    # Paths outside spinwright's changes that the formatter touched (reverted).
    reverted_paths: list[str] = field(default_factory=list)
    error: str | None = None


def _git(repo_dir: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout


def _changed_tracked(repo_dir: Path) -> list[str]:
    return [p for p in _git(repo_dir, "diff", "--name-only").splitlines() if p]


def _run(
    ws: Workspace, command: str, timeout_seconds: float
) -> tuple[subprocess.CompletedProcess | None, str | None]:
    """Run the shell ``command`` in the workspace repo with the workspace venv
    first on PATH. Returns (process, None) or (None, error)."""
    env = dict(os.environ)
    env["PATH"] = f"{ws.venv_dir / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["VIRTUAL_ENV"] = str(ws.venv_dir)
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=ws.repo_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{command!r} could not run: {e}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        return proc, f"{command!r} exited {proc.returncode}: {tail}"
    return proc, None


def format_working_tree(
    ws: Workspace,
    command: str,
    paths: list[str],
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> FormatResult:
    """Format an uncommitted candidate in place, before it is measured, so
    the gate, verify() and the review all see the formatted code (lint
    "fixes" can change behavior: ruff's PLC1802 turns ``if len(a):`` into
    ``if a:``, which raises for NumPy arrays). Only changes to ``paths``
    (repo-relative; the candidate's changed files) are kept; other files the
    command touches are restored to HEAD. On failure the candidate files are
    restored to their pre-format contents. Nothing is committed."""
    result = FormatResult(command=command)
    repo = ws.repo_dir
    if not paths:
        result.error = "no changed files; nothing to format"
        return result
    saved = {p: (repo / p).read_bytes() for p in paths if (repo / p).is_file()}
    proc, error = _run(ws, command, timeout_seconds)
    result.ran = proc is not None
    outside = [p for p in _changed_tracked(repo) if p not in saved]
    if outside:
        _git(repo, "checkout", "--", *outside)
        result.reverted_paths = outside
    if error is not None:
        for p, data in saved.items():
            (repo / p).write_bytes(data)
        result.error = error
        return result
    result.formatted_paths = [
        p for p, data in saved.items() if (repo / p).read_bytes() != data
    ]
    return result


def run_format(
    ws: Workspace,
    command: str,
    *,
    since: str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> FormatResult:
    """Run the shell ``command`` in ``ws.repo_dir`` and commit the
    formatting of files changed between ``since`` and HEAD (spinwright's
    commits). A shell runs it so steps can be chained with ``&&``."""
    result = FormatResult(command=command)
    repo = ws.repo_dir
    ours = {
        p for p in _git(repo, "diff", "--name-only", since, "HEAD").splitlines() if p
    }
    if not ours:
        result.error = "no files changed by this run; nothing to format"
        return result
    if _changed_tracked(repo):
        result.error = "working tree not clean before formatting; skipped"
        return result

    proc, error = _run(ws, command, timeout_seconds)
    if proc is None:
        _git(repo, "checkout", "--", ".")
        result.error = error
        return result
    result.ran = True
    changed = _changed_tracked(repo)
    if error is not None:
        if changed:
            _git(repo, "checkout", "--", *changed)
        result.error = error
        return result

    keep = [p for p in changed if p in ours]
    result.reverted_paths = [p for p in changed if p not in ours]
    if result.reverted_paths:
        _git(repo, "checkout", "--", *result.reverted_paths)
    if keep:
        result.commit_sha = workspace_mod.commit(
            ws, [repo / p for p in keep], f"spinwright: format ({command})"
        )
        result.formatted_paths = keep
    return result


def drop_commit(ws: Workspace, sha: str) -> None:
    """Undo the format commit ``sha`` if it is still HEAD (it was just made)."""
    if _git(ws.repo_dir, "rev-parse", "HEAD").strip() == sha:
        _git(ws.repo_dir, "reset", "--hard", "HEAD~1")


LINT_MAX_CHARS = 4_000


@dataclass
class LintResult:
    command: str
    ok: bool = True  # exit 0: no findings
    output: str = ""  # findings (truncated) when not ok
    error: str | None = None  # the command couldn't run (treated as a skip)


def lint_command_for(command: str, paths: list[str]) -> str:
    """Substitute the quoted ``paths`` for ``{files}`` in ``command``, or
    append them."""
    files = " ".join(shlex.quote(p) for p in paths)
    if "{files}" in command:
        return command.replace("{files}", files)
    return f"{command} {files}"


def run_lint(
    ws: Workspace,
    command: str,
    paths: list[str],
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> LintResult:
    """Run a check-only linter on ``paths`` (repo-relative). A non-zero exit
    means findings, returned in ``output``; a command that can't run (or
    exits 126/127: not executable / not found) is an ``error``. The tree is
    left untouched: any file the command modified is restored."""
    result = LintResult(command=command)
    paths = [p for p in paths if (ws.repo_dir / p).exists()]
    if not paths:
        return result
    before = set(_changed_tracked(ws.repo_dir))
    saved = {p: (ws.repo_dir / p).read_bytes() for p in paths}
    proc, error = _run(ws, lint_command_for(command, paths), timeout_seconds)
    # Check-only by contract; undo anything a misconfigured command changed.
    for p, data in saved.items():
        if (ws.repo_dir / p).read_bytes() != data:
            (ws.repo_dir / p).write_bytes(data)
    stray = [p for p in _changed_tracked(ws.repo_dir) if p not in before]
    if stray:
        _git(ws.repo_dir, "checkout", "--", *stray)
    if proc is None or proc.returncode in (126, 127):
        result.error = error
        return result
    if proc.returncode != 0:
        result.ok = False
        out = ((proc.stdout or "") + (proc.stderr or "")).strip()
        result.output = (
            out
            if len(out) <= LINT_MAX_CHARS
            else out[:LINT_MAX_CHARS] + "\n... (truncated)"
        )
    return result


def lint_fix_task(output: str, paths: list[str]) -> str:
    """Worker instructions for fixing ``lint_command`` findings."""
    return "\n".join(
        [
            "The repository's linter reports these problems in "
            + ", ".join(f"`{p}`" for p in paths)
            + ":",
            "```",
            output.strip(),
            "```",
            "Fix them without changing behavior. Don't add `noqa` comments "
            "unless a finding can't be fixed otherwise. Mind NumPy arrays: "
            "write `if len(a) > 0:` rather than `if a:` (an array's truth "
            "value raises). Then run `sanity_check` once and end your turn "
            "with a one-sentence summary.",
        ]
    )
