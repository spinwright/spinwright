"""Exit-code behavior of ``spinwright run`` with the loop, PR assembly and
publish steps stubbed out (no LLM, no measurement)."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

from spinwright.cli import run as cli_run
from spinwright.optimization import loop as loop_mod
from spinwright.optimization.optimize import OptimizationResult
from spinwright.pr import publish as pr_publish


def _attempt(tmp_path: Path) -> OptimizationResult:
    return OptimizationResult(
        accepted=False,
        nodeid_or_extraction="x",
        baseline_walltime=None,
        candidate_walltime=None,
        baseline_callgrind=None,
        candidate_callgrind=None,
        candidate_verify=None,
        relative_improvement=0.05,
        relative_walltime_improvement=0.05,
        relative_callgrind_improvement=None,
        gate_metric="walltime_median",
        threshold=0.2,
        diff="diff --git a/m.py b/m.py\n",
        commit_sha=None,
        rejection_reason="below threshold",
        conversation=None,
        extraction_path=tmp_path / "h.py",
    )


@pytest.fixture
def stubbed(tmp_path: Path, monkeypatch):
    attempt = _attempt(tmp_path)
    loop_result = loop_mod.LoopResult(
        success=True,
        extraction_path=tmp_path / "h.py",
        baseline=None,
        iterations=[attempt],
        accepted_indices=[],
        final_walltime=None,
        final_callgrind=None,
        explored=["k"],
        stop_reason="max_iterations",
    )
    ws = SimpleNamespace(
        root=tmp_path, repo_dir=tmp_path, branch="b", base_sha="0" * 40
    )
    monkeypatch.setattr(cli_run.cli_extract, "_resolve_workspace", lambda p: ws)
    monkeypatch.setattr(
        cli_run, "resolve_extraction", lambda *a, **k: tmp_path / "h.py"
    )
    monkeypatch.setattr(cli_run.loop_mod, "run_loop", lambda **k: loop_result)
    monkeypatch.setattr(cli_run, "_read_extraction_metadata", lambda *a, **k: None)
    monkeypatch.setattr(cli_run.pr_builder, "build_pr", lambda **k: object())
    monkeypatch.setattr(
        cli_run.run_log, "write_run_directory", lambda **k: tmp_path / "run"
    )
    monkeypatch.setattr(
        cli_run.pr_publish,
        "commit_attempt_for_review",
        lambda ws, a: "a" * 40,
    )
    monkeypatch.setattr(
        cli_run.pr_publish,
        "publish",
        lambda **k: pr_publish.PublishResult(
            mode="local", pr_url=None, pushed_branch=None, skipped_reason=None
        ),
    )
    return tmp_path


def _args(tmp_path: Path, *, always_publish: bool) -> argparse.Namespace:
    return argparse.Namespace(
        config=None,
        workspace=str(tmp_path),
        extraction="h",
        model="anthropic/claude-test",
        skip_regression=True,
        test_path=[],
        no_pr=False,
        always_publish=always_publish,
        runs_dir=str(tmp_path / "runs"),
    )


def _factory(spec):
    return object(), "claude-test"


def test_run_exits_1_when_nothing_survives(stubbed, capsys):
    rc = cli_run.run(_args(stubbed, always_publish=False), provider_factory=_factory)
    assert rc == 1
    assert "PUBLISH=0" in capsys.readouterr().out


def test_run_exits_0_when_review_pr_published(stubbed, capsys):
    rc = cli_run.run(_args(stubbed, always_publish=True), provider_factory=_factory)
    out = capsys.readouterr().out
    assert "PUBLISH=1" in out
    assert "SURVIVING_PATCHES=0" in out
    assert rc == 0


@pytest.mark.parametrize("always_publish", [False, True])
def test_run_formats_only_when_publishing(stubbed, monkeypatch, always_publish):
    """--format-command runs after integration, and only when there is
    something to publish (here: the --always-publish review commit)."""
    from spinwright.repo import format as format_mod

    calls = []

    def fake(ws, command, *, since):
        calls.append((command, since))
        return format_mod.FormatResult(command=command, ran=True)

    monkeypatch.setattr(cli_run.format_mod, "run_format", fake)
    args = _args(stubbed, always_publish=always_publish)
    args.format_command = "nox -s format"
    cli_run.run(args, provider_factory=_factory)
    assert calls == ([("nox -s format", "0" * 40)] if always_publish else [])
