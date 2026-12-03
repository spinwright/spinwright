"""The post-integration formatter step (``spinwright run --format-command``)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from spinwright.repo import format as format_mod
from spinwright.repo.workspace import Workspace

# A stand-in for `nox -s format`: rewrites `x=1` → `x = 1` in every .py file.
_FMT = f"""#!{sys.executable}
import pathlib, sys
for p in pathlib.Path(".").rglob("*.py"):
    t = p.read_text()
    if "x=1" in t:
        p.write_text(t.replace("x=1", "x = 1"))
sys.exit(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
"""


def _git(repo: Path, *args: str, email: str = "dev@example.com") -> str:
    return subprocess.run(
        ["git", "-c", f"user.email={email}", "-c", "user.name=n", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _ws(tmp_path: Path) -> Workspace:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_text("x=1\n")
    (repo / "pkg" / "b.py").write_text("x=1\n")  # unformatted, not ours
    _git(repo, "init", "-b", "main")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")
    base = _git(repo, "rev-parse", "HEAD")
    # spinwright's accepted patch touches a.py only
    (repo / "pkg" / "a.py").write_text("x=1\ny=2\n")
    _git(repo, "commit", "-am", "patch", email="spinwright@localhost")
    venv = tmp_path / ".venv"
    (venv / "bin").mkdir(parents=True)
    fmt = venv / "bin" / "myfmt"  # only resolvable via the venv on PATH
    fmt.write_text(textwrap.dedent(_FMT).lstrip())
    fmt.chmod(0o755)
    return Workspace(
        root=tmp_path,
        repo_dir=repo,
        venv_dir=venv,
        branch="main",
        base_sha=base,
        keep=True,
    )


def test_formats_only_spinwright_files_and_commits(tmp_path: Path):
    ws = _ws(tmp_path)
    r = format_mod.run_format(ws, "myfmt", since=ws.base_sha)
    assert r.ran and r.error is None
    assert r.formatted_paths == ["pkg/a.py"]
    assert r.reverted_paths == ["pkg/b.py"]
    assert (ws.repo_dir / "pkg" / "a.py").read_text() == "x = 1\ny=2\n"
    assert (ws.repo_dir / "pkg" / "b.py").read_text() == "x=1\n"  # untouched
    assert _git(ws.repo_dir, "status", "--porcelain") == ""
    log = _git(ws.repo_dir, "log", "-1", "--format=%s %ae")
    assert log == "spinwright: format (myfmt) spinwright@localhost"


def test_failure_reverts_and_reports(tmp_path: Path):
    ws = _ws(tmp_path)
    head = _git(ws.repo_dir, "rev-parse", "HEAD")
    r = format_mod.run_format(ws, "myfmt 3", since=ws.base_sha)
    assert r.commit_sha is None and "exited 3" in r.error
    assert _git(ws.repo_dir, "status", "--porcelain") == ""
    assert _git(ws.repo_dir, "rev-parse", "HEAD") == head


def test_missing_command_and_nothing_to_format(tmp_path: Path):
    ws = _ws(tmp_path)
    r = format_mod.run_format(ws, "no-such-formatter-xyz", since=ws.base_sha)
    assert r.commit_sha is None and "exited 127" in r.error  # shell: not found
    head = _git(ws.repo_dir, "rev-parse", "HEAD")
    r = format_mod.run_format(ws, "myfmt", since=head)
    assert "nothing to format" in r.error


def test_chained_commands_run_through_a_shell(tmp_path: Path):
    """e.g. 'ruff check --fix --exit-zero && nox -s format'."""
    ws = _ws(tmp_path)
    r = format_mod.run_format(ws, "myfmt && myfmt", since=ws.base_sha)
    assert r.error is None and r.formatted_paths == ["pkg/a.py"]
    r = format_mod.run_format(ws, "myfmt 2 && myfmt", since=ws.base_sha)
    assert "exited 2" in r.error  # the chain stops at the failing step


def test_run_cli_accepts_format_command():
    from spinwright.cli import build_parser

    args = build_parser().parse_args(
        ["run", "ws", "--extraction", "x", "--format-command", "nox -s format"]
    )
    assert args.format_command == "nox -s format"
