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

    venv_bin = ws.venv_dir / "bin"
    env = dict(os.environ)
    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"
    env["VIRTUAL_ENV"] = str(ws.venv_dir)
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        _git(repo, "checkout", "--", ".")
        result.error = f"{command!r} could not run: {e}"
        return result
    result.ran = True
    changed = _changed_tracked(repo)
    if proc.returncode != 0:
        if changed:
            _git(repo, "checkout", "--", *changed)
        tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        result.error = f"{command!r} exited {proc.returncode}: {tail}"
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
