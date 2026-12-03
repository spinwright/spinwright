"""The gate judges patches against the unchanged code: stacked patches count
together, and each stacked patch must add at least a minimum step."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from spinwright import config as cfg_mod
from spinwright.llm.factory import ModelRoles
from spinwright.optimization import optimize, reference
from spinwright.repo import workspace as workspace_mod
from tests.agent_script import delegated
from tests.test_optimize import (
    FakeClient,
    FakeMessage,
    FakeText,
    FakeToolUse,
    _cfg,
    _make_workspace,
)

GATE = optimize._gate_rejection
LABEL = "median walltime"


def test_gate_without_stack_is_the_plain_threshold():
    assert GATE(0.25, 0.25, threshold=0.2, min_step=None, label=LABEL) is None
    reason = GATE(0.17, 0.17, threshold=0.2, min_step=None, label=LABEL)
    assert "17.00% is below threshold 20%" in reason
    assert GATE(None, None, threshold=0.2, min_step=None, label=LABEL)


def test_gate_with_stack_counts_the_total_and_requires_a_step():
    # -17% on top of an earlier -21%: total ~-34%, step -17% → accepted.
    assert GATE(0.17, 0.34, threshold=0.2, min_step=0.05, label=LABEL) is None
    # A near-zero change riding on earlier gains → rejected.
    reason = GATE(0.01, 0.22, threshold=0.2, min_step=0.05, label=LABEL)
    assert "minimum step 5%" in reason and "22.00%" in reason
    # The stack as a whole must still clear the threshold.
    reason = GATE(0.08, 0.15, threshold=0.2, min_step=0.05, label=LABEL)
    assert "vs the unchanged code 15.00% is below threshold 20%" in reason


def _git(repo: Path, *args: str, email: str = "x@x") -> str:
    return subprocess.run(
        ["git", "-c", f"user.email={email}", "-c", "user.name=n", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(repo: Path, path: str, text: str, *, email: str) -> str:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)
    _git(repo, "add", path, email=email)
    _git(repo, "commit", "-m", path, email=email)
    return _git(repo, "rev-parse", "HEAD")


def test_spinwright_commit_identity_matches_the_workspace():
    """unchanged_commit relies on spinwright's commits using this email."""
    src = Path(workspace_mod.__file__).read_text()
    assert f"user.email={reference.SPINWRIGHT_EMAIL}" in src


def test_unchanged_commit_skips_spinwright_commits(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    upstream = _commit(repo, "pkg/a.py", "x = 1\n", email="dev@example.com")
    sw = reference.SPINWRIGHT_EMAIL
    assert reference.unchanged_commit(repo) == upstream
    # An extraction commit (corpus only) is not a code change.
    _commit(repo, "spinwright/h.py", "def run(s): pass\n", email=sw)
    assert reference.unchanged_commit(repo) == upstream
    assert not reference.code_changed_since(repo, upstream, corpus_dir="spinwright")
    # An accepted patch is.
    _commit(repo, "pkg/a.py", "x = 2\n", email=sw)
    assert reference.unchanged_commit(repo) == upstream
    assert reference.code_changed_since(repo, upstream, corpus_dir="spinwright")
    # A later non-spinwright commit becomes the new unchanged code.
    later = _commit(repo, "pkg/b.py", "y = 1\n", email="dev@example.com")
    assert reference.unchanged_commit(repo) == later


def _fast_commit_as_spinwright(ws) -> None:
    """Commit the sleep removal as an accepted spinwright patch."""
    from tests.test_optimize import _FAST_TARGET_REPLACEMENT

    target = ws.repo_dir / "target_pkg" / "__init__.py"
    target.write_text(target.read_text().replace(*_FAST_TARGET_REPLACEMENT))
    workspace_mod.commit(ws, [target], "spinwright: optimize demo.py")


def _worktrees(repo: Path) -> int:
    return _git(repo, "worktree", "list").count("\n") + 1


@pytest.mark.slow
def test_measure_unchanged_measures_the_code_below_accepted_patches(tmp_path):
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(repeats=3)
    assert reference.measure_unchanged(ws, ext_path, cfg) is None  # no patches
    _fast_commit_as_spinwright(ws)
    ref = reference.measure_unchanged(ws, ext_path, cfg)
    assert ref is not None and ref.label.startswith("unchanged code (")
    assert ref.walltime.median_seconds > 0.004  # the 5 ms sleep is back
    assert _worktrees(ws.repo_dir) == 1  # temporary worktree removed


@pytest.mark.slow
def test_stacked_patch_needs_its_own_step(tmp_path: Path):
    """With the sleep already removed by an accepted patch, a comment-only
    edit is ~0% on its own: the stack is far past 20% vs the unchanged code,
    but the patch is rejected for missing the minimum step."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(repeats=3)
    _fast_commit_as_spinwright(ws)
    ref = reference.measure_unchanged(ws, ext_path, cfg)
    assert ref is not None
    target = str((ws.repo_dir / "target_pkg" / "__init__.py").resolve())
    client = FakeClient()
    client.messages.queue(
        *delegated(
            FakeMessage(
                content=[
                    FakeToolUse(
                        id="tu_1",
                        name="edit_file",
                        input={
                            "path": target,
                            "old_string": "def sum_squares(n):\n",
                            "new_string": "def sum_squares(n):  # noop\n",
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeMessage(content=[FakeText(text="comment")], stop_reason="end_turn"),
            review="neutral",
        )
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
        reference=ref,
    )
    assert not result.accepted
    assert "minimum step" in (result.rejection_reason or "")
    assert result.total_improvement is not None and result.total_improvement > 0.5
    assert result.reference_label == ref.label
    system = client.messages.calls[0]["system"][0]["text"]
    assert "Earlier accepted patches are already applied" in system


def test_default_min_step():
    assert cfg_mod.default().measurement.min_step_improvement == 0.05
