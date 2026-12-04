from __future__ import annotations

import json

import copy
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from typing import Any

from tests.agent_script import delegated, review_turns, text_turn, tool_turn
from spinwright.llm.factory import ModelRoles
from spinwright import config as cfg_mod
from spinwright.measurement.types import WalltimeResult
from spinwright.optimization import optimize
from spinwright.repo.workspace import Workspace


# ---------------------------------------------------------------------------
# Fake SDK
# ---------------------------------------------------------------------------


@dataclass
class FakeText:
    text: str
    type: str = "text"

    def model_dump(self, *, exclude_none: bool = True) -> dict:
        return {"type": "text", "text": self.text}


@dataclass
class FakeToolUse:
    id: str
    name: str
    input: dict
    type: str = "tool_use"

    def model_dump(self, *, exclude_none: bool = True) -> dict:
        return {
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": self.input,
        }


@dataclass
class FakeUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def model_dump(self, *, exclude_none: bool = True) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
        }


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)


class FakeMessages:
    def __init__(self) -> None:
        self.responses: list[FakeMessage] = []
        self.calls: list[dict] = []

    def queue(self, *responses: FakeMessage) -> None:
        self.responses.extend(responses)

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        if not self.responses:
            raise AssertionError("no fake response queued for this call")
        return self.responses.pop(0)


class FakeProvider:
    """Provider-protocol fake: queue FakeMessage objects; create_message pops and
    returns ProviderResponse. messages.calls retains kwargs for assertions."""

    name = "fake"

    def __init__(self) -> None:
        self.messages = FakeMessages()

    def create_message(self, **kwargs):
        from spinwright.llm.providers.base import ProviderResponse

        self.messages.calls.append(copy.deepcopy(kwargs))
        if not self.messages.responses:
            raise AssertionError("no fake response queued for this call")
        fake = self.messages.responses.pop(0)
        content = [b.model_dump() for b in fake.content]
        usage = (
            fake.usage.model_dump()
            if hasattr(fake.usage, "model_dump")
            else (fake.usage or {})
        )
        return ProviderResponse(
            content=content, stop_reason=fake.stop_reason, usage=usage
        )


FakeClient = FakeProvider  # backwards-compat alias for older test bodies


# ---------------------------------------------------------------------------
# Workspace + extraction fixture
# ---------------------------------------------------------------------------


_SLOW_TARGET = """
import time

def sum_squares(n):
    time.sleep(0.005)  # intentionally slow for the optimizer to fix
    return sum(i * i for i in range(n))
"""


_FAST_TARGET_REPLACEMENT = (
    "time.sleep(0.005)  # intentionally slow for the optimizer to fix\n    ",
    "",  # remove the sleep entirely
)


_EXTRACTION = """
from target_pkg import sum_squares

def setup():
    return {"n": 200}

def run(state):
    state["_out"] = sum_squares(state["n"])

def verify(state):
    assert state["_out"] == sum(i * i for i in range(state["n"]))
"""


def _make_workspace(tmp_path: Path) -> tuple[Workspace, Path]:
    root = tmp_path / "ws"
    repo = root / "repo"
    venv = root / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(Path(sys.executable))

    (repo / "target_pkg").mkdir(parents=True)
    (repo / "target_pkg" / "__init__.py").write_text(
        textwrap.dedent(_SLOW_TARGET).lstrip("\n")
    )
    extractions = repo / "spinwright"
    extractions.mkdir(parents=True)
    (extractions / "__init__.py").write_text("")
    ext_path = extractions / "demo.py"
    ext_path.write_text(textwrap.dedent(_EXTRACTION).lstrip("\n"))

    for cmd in (
        ["git", "init", "-b", "main"],
        ["git", "-c", "user.email=x@x", "-c", "user.name=x", "add", "."],
        ["git", "-c", "user.email=x@x", "-c", "user.name=x", "commit", "-m", "init"],
    ):
        subprocess.run(cmd, cwd=repo, check=True, capture_output=True)
    base_sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "-C", str(repo), "checkout", "-b", "spinwright/test"],
        check=True,
        capture_output=True,
    )
    return Workspace(
        root=root,
        repo_dir=repo,
        venv_dir=venv,
        branch="spinwright/test",
        base_sha=base_sha,
        keep=True,
    ), ext_path


def _cfg(threshold: float = 0.20, repeats: int = 3) -> cfg_mod.Config:
    return cfg_mod.from_dict(
        {
            "measurement": {
                "improvement_threshold": threshold,
                "walltime_repeats": repeats,
            },
            "budget": {"max_extraction_turns": 6},
        }
    )


# ---------------------------------------------------------------------------
# Helper tests
# ---------------------------------------------------------------------------


def _wt(median: float) -> WalltimeResult:
    return WalltimeResult(
        best_seconds=median,
        median_seconds=median,
        stddev_seconds=0.0,
        iterations_per_repeat=1,
        repeats=1,
    )


def test_relative_improvement_basic():
    import pytest as _pt

    assert optimize._relative_walltime_improvement(_wt(1.0), _wt(0.8)) == _pt.approx(
        0.2
    )
    assert optimize._relative_walltime_improvement(_wt(1.0), _wt(2.0)) == _pt.approx(
        -1.0
    )
    assert optimize._relative_walltime_improvement(_wt(0.0), _wt(0.5)) is None


def test_diff_paths_parses_diff_git_lines(tmp_path: Path):
    diff = (
        "diff --git a/foo/bar.py b/foo/bar.py\n"
        "index 1..2 100644\n"
        "--- a/foo/bar.py\n"
        "+++ b/foo/bar.py\n"
        "@@ -1,1 +1,1 @@\n"
        "-old\n+new\n"
    )
    paths = optimize._diff_paths(tmp_path, diff)
    assert paths == [(tmp_path / "foo" / "bar.py").resolve()]


# ---------------------------------------------------------------------------
# Orchestrator: happy path (LLM removes the sleep, big improvement, accepted)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_accepted_when_improvement_exceeds_threshold(tmp_path: Path):
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(threshold=0.20, repeats=3)
    target_file = str((ws.repo_dir / "target_pkg" / "__init__.py").resolve())

    client = FakeClient()
    client.messages.queue(
        *delegated(
            FakeMessage(
                content=[
                    FakeToolUse(
                        id="tu_1",
                        name="edit_file",
                        input={
                            "path": target_file,
                            "old_string": _FAST_TARGET_REPLACEMENT[0],
                            "new_string": _FAST_TARGET_REPLACEMENT[1],
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeMessage(
                content=[FakeText(text="removed the sleep")], stop_reason="end_turn"
            ),
            review="recommend",
        )
    )

    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.accepted, result.rejection_reason
    assert result.commit_sha is not None
    assert result.relative_improvement is not None
    assert result.relative_improvement > 0.20
    assert "time.sleep" in result.diff
    # Supervisor delegated once; the worker's conversation is recorded; the
    # advisory review ran; peak memory was measured for both sides.
    assert len(result.worker_conversations) == 1
    assert result.review is not None and result.review.verdict == "recommend"
    assert result.baseline_walltime.peak_memory_bytes is not None
    assert result.candidate_walltime.peak_memory_bytes is not None
    assert not client.messages.responses
    # The commit lands on the working branch
    log = (
        subprocess.run(
            ["git", "-C", str(ws.repo_dir), "log", "--oneline"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()
    )
    assert len(log) == 2
    assert "spinwright: optimize" in log[0]


@pytest.mark.slow
@pytest.mark.parametrize("block", [True, False])
def test_not_recommended_review_blocks_acceptance(tmp_path: Path, block: bool):
    """The sleep removal clears the threshold, but the review says
    not_recommended: by default that rejects and reverts the patch; with
    measurement.block_not_recommended = false it's accepted (advisory)."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = cfg_mod.from_dict(
        {
            "measurement": {
                "improvement_threshold": 0.20,
                "walltime_repeats": 3,
                "block_not_recommended": block,
            },
            "budget": {"max_extraction_turns": 6},
        }
    )
    target = ws.repo_dir / "target_pkg" / "__init__.py"
    original = target.read_text()
    client = FakeClient()
    client.messages.queue(
        *delegated(
            tool_turn(
                "edit_file",
                {
                    "path": str(target.resolve()),
                    "old_string": _FAST_TARGET_REPLACEMENT[0],
                    "new_string": _FAST_TARGET_REPLACEMENT[1],
                },
                tool_id="e1",
            ),
            text_turn("removed the sleep"),
            review="not_recommended",
        )
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.relative_improvement > 0.20  # the measurement gate passed
    assert result.review.verdict == "not_recommended"
    review_system = str(client.messages.calls[-2]["system"])
    if block:
        assert not result.accepted and result.commit_sha is None
        assert result.rejection_reason.startswith("supervisor review: not_recommended")
        assert target.read_text() == original  # reverted
        assert "part of the gate" in review_system
    else:
        assert result.accepted and result.commit_sha is not None
        assert "advisory" in review_system
    assert not client.messages.responses


@pytest.mark.slow
@pytest.mark.parametrize("breaks", [False, True])
def test_candidate_is_formatted_before_it_is_measured(tmp_path: Path, breaks: bool):
    """[pr] format_command runs on the candidate before the final measurement,
    so verify() and the gate judge the formatted code: a harmless formatter's
    change lands in the committed diff, and a "fix" that breaks behavior is
    caught (rejected) instead of shipped."""
    ws, ext_path = _make_workspace(tmp_path)
    if breaks:  # like ruff's `if len(a):` → `if a:` on a NumPy array
        script = "p.write_text(t.replace('return sum(', 'return -sum('))"
    else:
        script = "p.write_text(t.replace('def sum_squares(n):', 'def sum_squares(n):  # fmt'))"
    fmt = (
        f'{sys.executable} -c "import pathlib; p = '
        f"pathlib.Path('target_pkg/__init__.py'); t = p.read_text(); {script}\""
    )
    cfg = cfg_mod.from_dict(
        {
            "measurement": {"improvement_threshold": 0.20, "walltime_repeats": 3},
            "budget": {"max_extraction_turns": 6},
            "pr": {"format_command": fmt},
        }
    )
    target = ws.repo_dir / "target_pkg" / "__init__.py"
    client = FakeClient()
    client.messages.queue(
        *delegated(
            tool_turn(
                "edit_file",
                {
                    "path": str(target.resolve()),
                    "old_string": _FAST_TARGET_REPLACEMENT[0],
                    "new_string": _FAST_TARGET_REPLACEMENT[1],
                },
                tool_id="e1",
            ),
            text_turn("removed the sleep"),
            review=None if breaks else "recommend",
        )
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    # The delegation's candidate snapshot was already taken on formatted code.
    assert "reformatted" in result.candidate_measures[0]["formatted"]
    assert result.candidate_measures[0]["verify_passed"] is (not breaks)
    if breaks:
        assert not result.accepted
        assert result.rejection_reason == "candidate verify() failed"
        assert "return -sum(" in result.diff  # the formatted code was judged
    else:
        assert result.accepted, result.rejection_reason
        assert "# fmt" in result.diff and "time.sleep" in result.diff
    assert not client.messages.responses


@pytest.mark.slow
def test_lint_findings_go_to_the_worker_before_measuring(tmp_path: Path):
    """[pr] lint_command is check-only: the snapshot shows its findings, and
    those left when the supervisor finishes go to a worker fix round; the
    fixed (lint-clean) code is what gets measured and committed."""
    ws, ext_path = _make_workspace(tmp_path)
    lint = (
        f'{sys.executable} -c "import sys; '
        "bad = [p for p in sys.argv[1:] if 'BADLINT' in open(p).read()]; "
        "[print(p + ':1:1: X001 BADLINT found') for p in bad]; "
        'sys.exit(1 if bad else 0)"'
    )
    cfg = cfg_mod.from_dict(
        {
            "measurement": {"improvement_threshold": 0.20, "walltime_repeats": 3},
            "budget": {"max_extraction_turns": 6},
            "pr": {"lint_command": lint},
        }
    )
    target = ws.repo_dir / "target_pkg" / "__init__.py"
    path = str(target.resolve())
    client = FakeClient()
    client.messages.queue(
        tool_turn("delegate_to_worker", {"task": "remove the sleep"}, tool_id="d1"),
        tool_turn(
            "edit_file",
            {
                "path": path,
                "old_string": _FAST_TARGET_REPLACEMENT[0],
                "new_string": "# BADLINT\n    ",
            },
            tool_id="e1",
        ),
        text_turn("removed the sleep"),
        text_turn("done"),  # supervisor ends with a lint finding left
        tool_turn(  # the automatic lint-fix round
            "edit_file",
            {"path": path, "old_string": "# BADLINT\n    ", "new_string": ""},
            tool_id="e2",
        ),
        text_turn("removed the flagged comment"),
        *review_turns("recommend"),
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert "X001 BADLINT found" in result.candidate_measures[0]["lint"]
    fix_task = client.messages.calls[4]["messages"][0]["content"][0]["text"]
    assert "linter reports" in fix_task and "X001 BADLINT found" in fix_task
    assert len(result.worker_conversations) == 2  # delegation + lint round
    assert result.accepted, result.rejection_reason
    assert "BADLINT" not in result.diff and result.lint_output is None
    assert not client.messages.responses


# ---------------------------------------------------------------------------
# LLM makes no edits → rejected
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_no_edits_rejects_without_revert(tmp_path: Path):
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg()
    client = FakeClient()
    client.messages.queue(
        FakeMessage(content=[FakeText(text="nothing to do")], stop_reason="end_turn"),
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert not result.accepted
    assert "without applying any edits" in (result.rejection_reason or "")
    assert result.candidate_walltime is None  # never re-measured
    assert result.commit_sha is None


# ---------------------------------------------------------------------------
# LLM breaks verify → rejected + reverted
# ---------------------------------------------------------------------------


_BROKEN_REPLACEMENT = (
    "return sum(i * i for i in range(n))",
    "return 0  # broken on purpose",
)


@pytest.mark.slow
def test_broken_verify_rejects_and_reverts(tmp_path: Path):
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg()
    target_file = str((ws.repo_dir / "target_pkg" / "__init__.py").resolve())

    client = FakeClient()
    client.messages.queue(
        *delegated(
            FakeMessage(
                content=[
                    FakeToolUse(
                        id="tu_1",
                        name="edit_file",
                        input={
                            "path": target_file,
                            "old_string": _BROKEN_REPLACEMENT[0],
                            "new_string": _BROKEN_REPLACEMENT[1],
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeMessage(content=[FakeText(text="done")], stop_reason="end_turn"),
        )
    )

    original = (ws.repo_dir / "target_pkg" / "__init__.py").read_text()
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert not result.accepted
    assert result.candidate_verify is not None
    assert result.candidate_verify.passed is False
    assert "verify" in (result.rejection_reason or "").lower()
    # File restored to HEAD
    assert (ws.repo_dir / "target_pkg" / "__init__.py").read_text() == original
    assert result.reverted_paths


# ---------------------------------------------------------------------------
# LLM makes a slowing edit → rejected for below-threshold + reverted
# ---------------------------------------------------------------------------


_SLOWER_REPLACEMENT = (
    "return sum(i * i for i in range(n))",
    # Add an extra small sleep so candidate is even slower than baseline.
    "time.sleep(0.003)\n    return sum(i * i for i in range(n))",
)


@pytest.mark.slow
def test_slowing_edit_rejected_and_reverted(tmp_path: Path):
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(threshold=0.20, repeats=3)
    target_file = str((ws.repo_dir / "target_pkg" / "__init__.py").resolve())

    client = FakeClient()
    client.messages.queue(
        *delegated(
            FakeMessage(
                content=[
                    FakeToolUse(
                        id="tu_1",
                        name="edit_file",
                        input={
                            "path": target_file,
                            "old_string": _SLOWER_REPLACEMENT[0],
                            "new_string": _SLOWER_REPLACEMENT[1],
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeMessage(
                content=[FakeText(text="made it slower oops")], stop_reason="end_turn"
            ),
            review="not_recommended",
        )
    )

    original = (ws.repo_dir / "target_pkg" / "__init__.py").read_text()
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert not result.accepted
    assert result.candidate_verify is not None
    assert (
        result.candidate_verify.passed is True
    )  # verify still passes — it's just slower
    assert result.relative_improvement is not None
    assert result.relative_improvement < 0.20
    assert "threshold" in (result.rejection_reason or "")
    # File restored
    assert (ws.repo_dir / "target_pkg" / "__init__.py").read_text() == original
    # The advisory review ran on the measured (rejected) candidate and did
    # not change the outcome.
    assert result.review is not None and result.review.verdict == "not_recommended"
    assert not client.messages.responses


# ---------------------------------------------------------------------------
# Delegation: cap on worker calls; new files are part of the patch
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_delegation_cap_and_new_file_in_patch(tmp_path: Path):
    """With max_worker_delegations=1, a second delegate_to_worker call returns
    an error without running the worker. With max_worker_turns=1 the worker
    stops after one round and the supervisor gets a round-limit warning. A new
    module the worker writes shows up in the diff and is deleted when the
    attempt is rejected."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = cfg_mod.from_dict(
        {
            "measurement": {"improvement_threshold": 0.20, "walltime_repeats": 3},
            "budget": {
                "max_extraction_turns": 6,
                "max_worker_delegations": 1,
                "max_worker_turns": 1,
            },
        }
    )
    helper = ws.repo_dir / "target_pkg" / "_helper.py"
    client = FakeClient()
    client.messages.queue(
        tool_turn("delegate_to_worker", {"task": "add a helper"}, tool_id="d1"),
        tool_turn(
            "write_file",
            {"path": str(helper), "content": "def helper():\n    return 1\n"},
            tool_id="w1",
        ),
        # (worker round limit reached here; no worker end turn)
        tool_turn("delegate_to_worker", {"task": "one more"}, tool_id="d2"),
        text_turn("done"),
        *review_turns("neutral"),
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert len(result.worker_conversations) == 1
    assert result.worker_conversations[0].stop_reason == "max_turns"
    # The supervisor saw the round-limit warning with the first delegation's
    # result, then the cap error after the second delegate call.
    first_result = json.loads(
        client.messages.calls[2]["messages"][-1]["content"][0]["content"]
    )
    assert first_result["rounds_used"] == 1
    assert "round limit" in first_result["warning"]
    cap_result = str(client.messages.calls[3]["messages"][-1])
    assert "delegation limit reached" in cap_result
    assert "diff --git a/target_pkg/_helper.py b/target_pkg/_helper.py" in result.diff
    assert not result.accepted  # no speedup
    assert result.review is not None and result.review.verdict == "neutral"
    assert not helper.exists()  # rejected → new file removed
    status = subprocess.run(
        ["git", "-C", str(ws.repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "_helper.py" not in status
    assert not client.messages.responses


@pytest.mark.slow
def test_supervisor_refocus_becomes_the_attempt_focus(tmp_path: Path):
    """refocus returns the full analysis of the new target and the attempt
    records it as its final focus, with the path that led there."""
    ws, ext_path = _make_workspace(tmp_path)
    client = FakeClient()
    client.messages.queue(
        tool_turn("refocus", {"qualname": "target_pkg.sum_squares"}, tool_id="r1"),
        text_turn("no change worth making"),
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=_cfg(),
        models=ModelRoles.same(client, "claude-test"),
    )
    analysis = json.loads(
        client.messages.calls[1]["messages"][-1]["content"][0]["content"]
    )
    assert analysis["focus"] == "target_pkg.sum_squares"
    assert "Call graph from sum_squares (" in analysis["analysis"]
    # (Hot lines and source need line_profiler in the target venv; this
    # fake venv is a bare interpreter symlink, so test_profiling_tools covers
    # those parts.)
    assert result.focus is not None
    assert result.focus.qualname == "target_pkg.sum_squares"
    assert result.focus_chain == ["sum_squares (refocus)"]
    assert not result.accepted  # no edits
    assert not client.messages.responses


@pytest.mark.slow
def test_delegations_return_candidate_snapshots(tmp_path: Path):
    """A delegation that changes nothing returns no candidate; one that
    changes the tree returns the orchestrator's measurement plus the profile
    battery on the new code, and the last delegation nudges to finish."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = cfg_mod.from_dict(
        {
            "measurement": {"improvement_threshold": 0.20, "walltime_repeats": 3},
            "budget": {"max_extraction_turns": 8, "max_worker_delegations": 2},
        }
    )
    target_file = str((ws.repo_dir / "target_pkg" / "__init__.py").resolve())
    client = FakeClient()
    client.messages.queue(
        tool_turn("delegate_to_worker", {"task": "look around"}, tool_id="d1"),
        text_turn("nothing to change"),
        tool_turn("delegate_to_worker", {"task": "remove the sleep"}, tool_id="d2"),
        tool_turn(
            "edit_file",
            {
                "path": target_file,
                "old_string": _FAST_TARGET_REPLACEMENT[0],
                "new_string": _FAST_TARGET_REPLACEMENT[1],
            },
            tool_id="e1",
        ),
        text_turn("removed it"),
        text_turn("good enough"),
        *review_turns("recommend"),
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    first = json.loads(
        client.messages.calls[2]["messages"][-1]["content"][0]["content"]
    )
    assert "candidate" not in first and first["diff"] == ""
    second = json.loads(
        client.messages.calls[5]["messages"][-1]["content"][0]["content"]
    )
    cand = second["candidate"]
    assert cand["verify_passed"] is True
    assert float(cand["improvement"].rstrip("%")) > 20
    assert "Hot-function changes vs the attempt's baseline" in cand["profile"]
    assert "Call graph of run()" in cand["profile"]  # no focus: rooted at run()
    assert "last delegation" in second["next_step"]
    assert len(result.candidate_measures) == 1
    assert result.accepted
    tools = {t["name"] for t in client.messages.calls[0]["tools"]}
    assert "measure_candidate" not in tools
    assert not client.messages.responses


@pytest.mark.slow
def test_candidate_snapshot_reports_callgrind_when_it_gates(
    tmp_path: Path, monkeypatch
):
    """When Callgrind is the gate's metric, a snapshot's `improvement` is a
    quick Callgrind count (wall time alone can disagree with the gate), with
    wall time reported beside it."""
    from spinwright.measurement import callgrind as callgrind_mod
    from spinwright.measurement.types import CallgrindResult

    def cg(n: int) -> CallgrindResult:
        return CallgrindResult(n, 1, n, 0, "")

    real_dual = optimize._dual_measure

    def fake_dual(*args, **kwargs):
        kwargs["callgrind_enabled"] = False
        wt, vr, _, _ = real_dual(*args, **kwargs)
        return wt, vr, cg(1000), None

    snapshot_calls = []

    def fake_callgrind(*args, autoscale_min_instructions, **kwargs):
        snapshot_calls.append(autoscale_min_instructions)
        return cg(850), optimize.VerifyResult(passed=True, error=None)

    monkeypatch.setattr(optimize, "_dual_measure", fake_dual)
    monkeypatch.setattr(callgrind_mod, "measure_callgrind", fake_callgrind)

    ws, ext_path = _make_workspace(tmp_path)
    cfg = cfg_mod.from_dict(
        {
            "measurement": {"improvement_threshold": 0.20, "walltime_repeats": 3},
            "budget": {"max_extraction_turns": 8, "max_worker_delegations": 2},
        }
    )
    target_file = str((ws.repo_dir / "target_pkg" / "__init__.py").resolve())
    client = FakeClient()
    client.messages.queue(
        tool_turn("delegate_to_worker", {"task": "remove the sleep"}, tool_id="d1"),
        tool_turn(
            "edit_file",
            {
                "path": target_file,
                "old_string": _FAST_TARGET_REPLACEMENT[0],
                "new_string": _FAST_TARGET_REPLACEMENT[1],
            },
            tool_id="e1",
        ),
        text_turn("removed it"),
        text_turn("stopping"),
        *review_turns("neutral"),
    )
    result = optimize.optimize_once(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    reply = json.loads(
        client.messages.calls[3]["messages"][-1]["content"][0]["content"]
    )
    cand = reply["candidate"]
    assert cand["metric"] == "Callgrind instructions"
    assert cand["improvement"] == "+15.0%"
    assert float(cand["wall_time_improvement"].rstrip("%")) > 20
    assert cand["callgrind_instructions"] == {"baseline": 1000, "candidate": 850}
    assert "note" not in cand
    assert snapshot_calls == [200_000_000]
    assert not result.accepted  # the gate's Callgrind count also misses 20%
