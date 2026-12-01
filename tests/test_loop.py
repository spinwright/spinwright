from __future__ import annotations

import copy
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from typing import Any

from tests.agent_script import delegated
from spinwright.llm.factory import ModelRoles
from spinwright import config as cfg_mod
from spinwright.optimization import loop
from spinwright.profiling.cprofile import CProfileResult, ProfileEntry
from spinwright.repo.workspace import Workspace


# ---------------------------------------------------------------------------
# Fake SDK (compact)
# ---------------------------------------------------------------------------


@dataclass
class FakeText:
    text: str
    type: str = "text"

    def model_dump(self, *, exclude_none=True):
        return {"type": "text", "text": self.text}


@dataclass
class FakeToolUse:
    id: str
    name: str
    input: dict
    type: str = "tool_use"

    def model_dump(self, *, exclude_none=True):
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

    def model_dump(self, *, exclude_none=True):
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
    def __init__(self):
        self.responses, self.calls = [], []

    def queue(self, *r):
        self.responses.extend(r)

    def create(self, **kw):
        self.calls.append(copy.deepcopy(kw))
        if not self.responses:
            raise AssertionError("no fake response queued")
        return self.responses.pop(0)


class FakeProvider:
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


FakeClient = FakeProvider


# ---------------------------------------------------------------------------
# Focus selection — uses fake CProfileResult, no workspace needed
# ---------------------------------------------------------------------------


def _entry(
    funcname: str, filename: str, lineno: int = 1, cumtime: float = 0.0
) -> ProfileEntry:
    return ProfileEntry(
        funcname=funcname,
        filename=filename,
        lineno=lineno,
        calls=1,
        primitive_calls=1,
        tottime=0.0,
        cumtime=cumtime,
        tottime_per_call=0.0,
        cumtime_per_call=0.0,
    )


def _profile(*entries: ProfileEntry) -> CProfileResult:
    return CProfileResult(
        iterations=1,
        total_seconds=0.0,
        entries=tuple(entries),
        verify_passed=True,
        verify_error=None,
    )


def test_select_focus_picks_top_cumtime_in_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    prof = _profile(
        _entry("low", str(repo / "a.py"), cumtime=0.1),
        _entry("hot", str(repo / "b.py"), cumtime=1.0),
        _entry("mid", str(repo / "c.py"), cumtime=0.5),
    )
    focus = loop._select_focus(prof, repo, explored=[])
    assert focus is not None
    assert focus.funcname == "hot"


def test_select_focus_skips_explored(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    hot_entry = _entry("hot", str(repo / "b.py"), lineno=10, cumtime=1.0)
    mid_entry = _entry("mid", str(repo / "c.py"), lineno=20, cumtime=0.5)
    prof = _profile(hot_entry, mid_entry)
    explored_key = loop._explored_key(
        hot_entry.filename, hot_entry.lineno, hot_entry.funcname
    )
    focus = loop._select_focus(prof, repo, explored=[explored_key])
    assert focus is not None
    assert focus.funcname == "mid"


def test_select_focus_skips_files_outside_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    prof = _profile(
        _entry("stdlib_func", "/usr/lib/python3.14/json/__init__.py", cumtime=99.0),
        _entry("user_func", str(repo / "a.py"), cumtime=0.1),
    )
    focus = loop._select_focus(prof, repo, explored=[])
    assert focus is not None
    assert focus.funcname == "user_func"


def test_select_focus_skips_extraction_harness(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "spinwright").mkdir(parents=True)
    prof = _profile(
        _entry("harness", str(repo / "spinwright" / "x.py"), cumtime=99.0),
        _entry("user_func", str(repo / "pkg" / "mod.py"), cumtime=0.1),
    )
    focus = loop._select_focus(prof, repo, explored=[])
    assert focus is not None
    assert focus.funcname == "user_func"


def test_select_focus_when_workspace_path_contains_corpus_name(tmp_path: Path):
    """Regression: a workspace under e.g. ``~/src/spinwright-sf/`` has the
    corpus name ``spinwright`` in every path; only the repo-relative
    ``spinwright/`` directory is harness."""
    repo = tmp_path / "spinwright-sf" / "repo"
    (repo / "spinwright").mkdir(parents=True)
    prof = _profile(
        _entry("harness", str(repo / "spinwright" / "x.py"), cumtime=99.0),
        _entry("to_frame", str(repo / "pkg" / "reduce.py"), cumtime=5.0),
        _entry("helper", str(repo / "pkg" / "spinwright_util.py"), cumtime=1.0),
    )
    focus = loop.select_focus(prof, repo, explored=[])
    assert focus is not None and focus.funcname == "to_frame"
    focus = loop.select_focus(prof, repo, explored=[focus.explored_key])
    assert focus is not None and focus.funcname == "helper"


def test_select_focus_returns_none_when_all_explored(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    e1 = _entry("a", str(repo / "x.py"), lineno=1, cumtime=1.0)
    e2 = _entry("b", str(repo / "y.py"), lineno=2, cumtime=0.5)
    prof = _profile(e1, e2)
    explored = [
        loop._explored_key(e1.filename, e1.lineno, e1.funcname),
        loop._explored_key(e2.filename, e2.lineno, e2.funcname),
    ]
    assert loop._select_focus(prof, repo, explored=explored) is None


def test_select_focus_skips_internal_funcnames(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    prof = _profile(
        _entry("<module>", str(repo / "x.py"), cumtime=10.0),
        _entry("<genexpr>", str(repo / "y.py"), cumtime=5.0),
        _entry("real_work", str(repo / "z.py"), cumtime=1.0),
    )
    focus = loop._select_focus(prof, repo, explored=[])
    assert focus is not None
    assert focus.funcname == "real_work"


# ---------------------------------------------------------------------------
# qualname guessing
# ---------------------------------------------------------------------------


def test_guess_qualname_for_module(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    q = loop._guess_qualname(
        str(repo / "static_frame" / "core" / "index.py"),
        "_loc_to_iloc",
        repo,
    )
    assert q == "static_frame.core.index._loc_to_iloc"


def test_guess_qualname_drops_init_suffix(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    q = loop._guess_qualname(
        str(repo / "pkg" / "__init__.py"),
        "helper",
        repo,
    )
    assert q == "pkg.helper"


def test_guess_qualname_returns_none_outside_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    q = loop._guess_qualname(
        str(elsewhere / "mod.py"),
        "f",
        repo,
    )
    assert q is None


# ---------------------------------------------------------------------------
# End-to-end loop test with a real workspace + fake LLM
# ---------------------------------------------------------------------------


_TARGET_PKG = """
import time

def slow_a(n):
    time.sleep(0.003)
    return sum(i for i in range(n))

def slow_b(n):
    time.sleep(0.003)
    return sum(i * i for i in range(n))

def caller(n):
    return slow_a(n) + slow_b(n)
"""


_EXTRACTION = """
from target_pkg import caller

def setup():
    return {"n": 100}

def run(state):
    state["_out"] = caller(state["n"])

def verify(state):
    expected = sum(range(state["n"])) + sum(i * i for i in range(state["n"]))
    assert state["_out"] == expected
"""


def _make_workspace(tmp_path: Path) -> tuple[Workspace, Path]:
    root = tmp_path / "ws"
    repo = root / "repo"
    venv = root / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(Path(sys.executable))
    (repo / "target_pkg").mkdir(parents=True)
    (repo / "target_pkg" / "__init__.py").write_text(
        textwrap.dedent(_TARGET_PKG).lstrip("\n")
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


def _cfg(
    threshold=0.20,
    repeats=3,
    max_iters=3,
    tokens_per_run=None,
    wall_clock_minutes=None,
) -> cfg_mod.Config:
    budget: dict = {"max_patches_proposed": max_iters, "max_extraction_turns": 4}
    if tokens_per_run is not None:
        budget["tokens_per_run"] = tokens_per_run
    if wall_clock_minutes is not None:
        budget["max_wall_clock_minutes"] = wall_clock_minutes
    return cfg_mod.from_dict(
        {
            "measurement": {
                "improvement_threshold": threshold,
                "walltime_repeats": repeats,
            },
            "budget": budget,
        }
    )


@pytest.mark.slow
def test_loop_accepts_two_separate_focus_optimizations(tmp_path: Path):
    """Two slow functions; LLM removes the sleep in each across two iterations."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(max_iters=3)
    target_file = str((ws.repo_dir / "target_pkg" / "__init__.py").resolve())

    client = FakeClient()
    # iter 1: edit slow_a's sleep
    client.messages.queue(
        *delegated(
            FakeMessage(
                content=[
                    FakeToolUse(
                        id="tu_a",
                        name="edit_file",
                        input={
                            "path": target_file,
                            "old_string": "def slow_a(n):\n    time.sleep(0.003)\n    ",
                            "new_string": "def slow_a(n):\n    ",
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeMessage(
                content=[FakeText(text="killed slow_a sleep")], stop_reason="end_turn"
            ),
            review="recommend",
        )
    )
    # iter 2: edit slow_b's sleep
    client.messages.queue(
        *delegated(
            FakeMessage(
                content=[
                    FakeToolUse(
                        id="tu_b",
                        name="edit_file",
                        input={
                            "path": target_file,
                            "old_string": "def slow_b(n):\n    time.sleep(0.003)\n    ",
                            "new_string": "def slow_b(n):\n    ",
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeMessage(
                content=[FakeText(text="killed slow_b sleep")], stop_reason="end_turn"
            ),
            review="recommend",
        )
    )
    # iter 3: no more improvements; LLM ends without editing
    client.messages.queue(
        FakeMessage(content=[FakeText(text="nothing more")], stop_reason="end_turn"),
    )

    result = loop.run_loop(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )

    assert result.success
    assert result.accepted_count == 2
    assert result.stop_reason in {"max_iterations", "no_remaining_bottlenecks"}
    # Both edits made it to commits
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
    # init + 2 spinwright commits
    assert len(log) >= 3
    spinwright_commits = [line for line in log if "spinwright: optimize" in line]
    assert len(spinwright_commits) == 2


def test_loop_stops_on_token_budget(tmp_path: Path):
    """Cumulative token usage reaching budget.tokens_per_run halts the loop
    before the next iteration starts, even with patch budget remaining."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(max_iters=5, tokens_per_run=1000)

    client = FakeClient()
    # iter 1: LLM makes no edit but burns 1200 tokens (> 1000 budget). Only one
    # response is queued — if the loop tried a second iteration, FakeMessages
    # would raise "no fake response queued", so reaching the assertions proves
    # iteration 2 never started.
    client.messages.queue(
        FakeMessage(
            content=[FakeText(text="no change")],
            stop_reason="end_turn",
            usage=FakeUsage(input_tokens=600, output_tokens=600),
        ),
    )

    result = loop.run_loop(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.success
    assert result.stop_reason == "token_budget_exhausted"
    assert len(result.iterations) == 1
    assert result.spent_tokens == 1200


def test_loop_marks_accepted_focus_explored(tmp_path: Path, monkeypatch):
    """An accepted focus is added to ``explored`` so the next iteration moves
    on instead of re-selecting it."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(max_iters=2)
    foci = []

    def _fake_optimize_once(*, focus_hint, extraction_path, **kwargs):
        foci.append(focus_hint.explored_key)
        return loop.OptimizationResult(
            accepted=True,
            nodeid_or_extraction=str(extraction_path),
            baseline_walltime=None,
            candidate_walltime=None,
            baseline_callgrind=None,
            candidate_callgrind=None,
            candidate_verify=None,
            relative_improvement=0.5,
            relative_walltime_improvement=0.5,
            relative_callgrind_improvement=None,
            gate_metric="walltime_median",
            threshold=0.2,
            diff="",
            commit_sha=None,
            rejection_reason=None,
            conversation=None,
            extraction_path=extraction_path,
        )

    monkeypatch.setattr(loop, "optimize_once", _fake_optimize_once)
    result = loop.run_loop(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(FakeClient(), "claude-test"),
    )
    assert result.success
    assert len(foci) == 2
    assert result.accepted_count == 2
    assert result.explored == foci
    assert len(set(foci)) == len(foci)


@pytest.mark.slow
def test_loop_stops_on_wall_clock(tmp_path: Path):
    """Elapsed wall-clock past budget.max_wall_clock_minutes halts the loop
    before the next iteration starts, and the patch accepted by the iteration
    that did run is preserved in the result."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(max_iters=5, wall_clock_minutes=1)  # 60s deadline
    target_file = str((ws.repo_dir / "target_pkg" / "__init__.py").resolve())

    # Scripted monotonic clock (run_loop is the only in-module caller): start=0,
    # iter-0 check=0 (< 60s -> runs), iter-1 check=100 (>= 60s -> stop), and the
    # clamp covers the final elapsed read. Patch only loop's `time` reference so
    # no other module's clock is disturbed.
    ticks = iter([0.0, 0.0, 100.0])
    last = [0.0]

    class _FakeTime:
        @staticmethod
        def monotonic():
            try:
                last[0] = next(ticks)
            except StopIteration:
                pass
            return last[0]

    client = FakeClient()
    # iter 0: accept an edit (kill slow_a's sleep) so there's a real result to keep.
    client.messages.queue(
        *delegated(
            FakeMessage(
                content=[
                    FakeToolUse(
                        id="tu_wc",
                        name="edit_file",
                        input={
                            "path": target_file,
                            "old_string": "def slow_a(n):\n    time.sleep(0.003)\n    ",
                            "new_string": "def slow_a(n):\n    ",
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeMessage(
                content=[FakeText(text="killed slow_a")], stop_reason="end_turn"
            ),
            review="recommend",
        )
    )
    # No iter-1 responses queued: if the loop tried a second iteration the fake
    # client would raise, so reaching the assertions proves it stopped.

    real_time = loop.time
    loop.time = _FakeTime
    try:
        result = loop.run_loop(
            ws=ws,
            extraction_path=ext_path,
            config=cfg,
            models=ModelRoles.same(client, "claude-test"),
        )
    finally:
        loop.time = real_time

    assert result.success
    assert result.stop_reason == "wall_clock_exhausted"
    assert len(result.iterations) == 1
    assert result.accepted_count == 1
    assert result.elapsed_seconds == 100.0


@pytest.mark.slow
def test_loop_records_explored_for_rejections(tmp_path: Path):
    """LLM declines to edit each iteration; orchestrator should keep moving
    to the next focus rather than re-asking the same one."""
    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(max_iters=3)

    client = FakeClient()
    # All three iterations: LLM ends immediately with no edits.
    for i in range(3):
        client.messages.queue(
            FakeMessage(
                content=[FakeText(text=f"no improvement {i}")], stop_reason="end_turn"
            ),
        )

    result = loop.run_loop(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.success
    assert result.accepted_count == 0
    # All three iterations added to explored, each with a distinct focus key
    assert len(result.explored) == 3
    assert len(set(result.explored)) == 3


def test_loop_marks_final_focus_explored_too(tmp_path: Path, monkeypatch):
    """When an attempt ends on a different function (automatic descent or a
    supervisor refocus), both the picked and the final focus are explored."""
    from spinwright.optimization.optimize import FocusHint

    ws, ext_path = _make_workspace(tmp_path)
    cfg = _cfg(max_iters=1)
    final = FocusHint(
        funcname="deep", filename="/x.py", lineno=7, explored_key="/x.py:7:deep"
    )

    def _fake_optimize_once(*, focus_hint, extraction_path, **kwargs):
        return loop.OptimizationResult(
            accepted=False,
            nodeid_or_extraction=str(extraction_path),
            baseline_walltime=None,
            candidate_walltime=None,
            baseline_callgrind=None,
            candidate_callgrind=None,
            candidate_verify=None,
            relative_improvement=0.0,
            relative_walltime_improvement=0.0,
            relative_callgrind_improvement=None,
            gate_metric="walltime_median",
            threshold=0.2,
            diff="",
            commit_sha=None,
            rejection_reason="below threshold",
            conversation=None,
            extraction_path=extraction_path,
            focus=final,
            focus_chain=[focus_hint.funcname, "deep (90% of its caller's time)"],
        )

    monkeypatch.setattr(loop, "optimize_once", _fake_optimize_once)
    result = loop.run_loop(
        ws=ws,
        extraction_path=ext_path,
        config=cfg,
        models=ModelRoles.same(FakeClient(), "claude-test"),
    )
    assert len(result.explored) == 2
    assert result.explored[1] == "/x.py:7:deep"
