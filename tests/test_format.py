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


def _dirty_candidate(tmp_path: Path) -> Workspace:
    """A workspace with an uncommitted candidate edit to pkg/a.py."""
    ws = _ws(tmp_path)
    (ws.repo_dir / "pkg" / "a.py").write_text("x=1\ny=3\n")
    return ws


def test_format_working_tree_formats_the_candidate_in_place(tmp_path: Path):
    ws = _dirty_candidate(tmp_path)
    head = _git(ws.repo_dir, "rev-parse", "HEAD")
    r = format_mod.format_working_tree(ws, "myfmt", ["pkg/a.py"])
    assert r.error is None and r.formatted_paths == ["pkg/a.py"]
    assert r.reverted_paths == ["pkg/b.py"]  # not part of the candidate
    assert (ws.repo_dir / "pkg" / "a.py").read_text() == "x = 1\ny=3\n"
    assert (ws.repo_dir / "pkg" / "b.py").read_text() == "x=1\n"
    assert _git(ws.repo_dir, "rev-parse", "HEAD") == head  # nothing committed


def test_format_working_tree_failure_restores_the_candidate(tmp_path: Path):
    ws = _dirty_candidate(tmp_path)
    r = format_mod.format_working_tree(ws, "myfmt 4", ["pkg/a.py"])
    assert "exited 4" in r.error and not r.formatted_paths
    assert (ws.repo_dir / "pkg" / "a.py").read_text() == "x=1\ny=3\n"
    assert (ws.repo_dir / "pkg" / "b.py").read_text() == "x=1\n"


def test_drop_commit_undoes_only_the_head_format_commit(tmp_path: Path):
    ws = _ws(tmp_path)
    r = format_mod.run_format(ws, "myfmt", since=ws.base_sha)
    before = _git(ws.repo_dir, "rev-parse", "HEAD~1")
    format_mod.drop_commit(ws, "0" * 40)  # not HEAD: no-op
    assert _git(ws.repo_dir, "rev-parse", "HEAD") == r.commit_sha
    format_mod.drop_commit(ws, r.commit_sha)
    assert _git(ws.repo_dir, "rev-parse", "HEAD") == before
    assert (ws.repo_dir / "pkg" / "a.py").read_text() == "x=1\ny=2\n"


# A stand-in check-only linter: reports `x=1` (no spaces) in the given files.
_LINT = f"""#!{sys.executable}
import sys
bad = [p for p in sys.argv[1:] if "x=1" in open(p).read()]
for p in bad:
    print(f"{{p}}:1:2: E225 missing whitespace around operator")
sys.exit(1 if bad else 0)
"""


def _with_linter(ws: Workspace, body: str = _LINT) -> None:
    lint = ws.venv_dir / "bin" / "mylint"
    lint.write_text(textwrap.dedent(body).lstrip())
    lint.chmod(0o755)


def test_run_lint_reports_findings_for_the_given_files(tmp_path: Path):
    ws = _ws(tmp_path)
    _with_linter(ws)
    r = format_mod.run_lint(ws, "mylint", ["pkg/a.py"])
    assert not r.ok and r.error is None
    assert r.output == "pkg/a.py:1:2: E225 missing whitespace around operator"
    (ws.repo_dir / "pkg" / "a.py").write_text("x = 1\n")
    assert format_mod.run_lint(ws, "mylint", ["pkg/a.py"]).ok
    # {files} placement, and missing paths are skipped
    assert format_mod.lint_command_for("lint {files} --x", ["a b.py"]) == (
        "lint 'a b.py' --x"
    )
    assert format_mod.run_lint(ws, "mylint", ["gone.py"]).ok


def test_run_lint_missing_command_is_an_error_not_findings(tmp_path: Path):
    ws = _ws(tmp_path)
    r = format_mod.run_lint(ws, "no-such-linter-xyz", ["pkg/a.py"])
    assert r.error and "exited 127" in r.error and r.ok


def test_run_lint_never_changes_files(tmp_path: Path):
    """Check-only by contract: a linter that edits (e.g. --fix) is undone."""
    ws = _ws(tmp_path)
    r = format_mod.run_lint(ws, "myfmt 1", ["pkg/a.py"])  # rewrites + exits 1
    assert not r.ok
    assert (ws.repo_dir / "pkg" / "a.py").read_text() == "x=1\ny=2\n"
    assert (ws.repo_dir / "pkg" / "b.py").read_text() == "x=1\n"
    assert _git(ws.repo_dir, "status", "--porcelain") == ""


def test_lint_fix_task_carries_findings_and_numpy_caution():
    task = format_mod.lint_fix_task("a.py:1:1: S311 random", ["a.py"])
    assert "S311 random" in task and "`a.py`" in task
    assert "len(a) > 0" in task and "noqa" in task
