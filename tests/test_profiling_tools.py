"""Supervisor analysis tools: line profiler, call graph, sampling profiler,
the focus brief, and lazy installation of the profilers."""

from __future__ import annotations

import argparse
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from spinwright.optimization.optimize import FocusHint
from spinwright.profiling import analysis, battery
from spinwright.repo import venv as venv_mod
from spinwright.tools import registry

PY = Path(sys.executable)

_PKG = """
def slow_sum(xs):
    total = 0
    for x in xs:
        total += x * x
    return total


def outer(n):
    out = 0
    for i in range(n):
        out += slow_sum(range(200))
    return out


class Acc:
    def compute(self, n):
        acc = []
        for i in range(n):
            acc.append(i % 7)
        return sum(acc)
"""

_HARNESS = """
from toypkg import outer, Acc

def setup():
    return {"n": 20}

def run(state):
    state["out"] = outer(state["n"]) + Acc().compute(2000)

def verify(state):
    assert state["out"] > 0
"""


@pytest.fixture
def toy(tmp_path: Path) -> tuple[Path, Path]:
    pkg = tmp_path / "toypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(textwrap.dedent(_PKG).lstrip("\n"))
    harness = tmp_path / "harness.py"
    harness.write_text(textwrap.dedent(_HARNESS).lstrip("\n"))
    return tmp_path, harness


def _line_of(path: Path, text: str) -> int:
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        if text in line:
            return i
    raise AssertionError(text)


def test_line_profile_ranks_the_loop_body(toy):
    repo, harness = toy
    r = analysis.line_profile(PY, harness, "toypkg.slow_sum", cwd=repo)
    assert "error" not in r, r
    top = max(r["lines"], key=lambda ln: ln["percent"])
    assert top["source"].strip() in {"total += x * x", "for x in xs:"}
    assert r["file"] == "toypkg/__init__.py"  # short path, relative to repo
    assert all(ln["hits"] > 0 for ln in r["lines"])


def test_line_profile_by_location_finds_a_method(toy):
    """A cProfile location works where a guessed qualname would not
    (methods); this is what the focus brief uses."""
    repo, harness = toy
    src = repo / "toypkg" / "__init__.py"
    lineno = _line_of(src, "def compute")
    target = f"{src}:{lineno}:compute"
    r = analysis.line_profile(PY, harness, target, cwd=repo)
    assert "error" not in r, r
    assert any("acc.append" in ln["source"] for ln in r["lines"])


def test_line_profile_errors_are_returned(toy):
    repo, harness = toy
    assert (
        "could not resolve"
        in analysis.line_profile(PY, harness, "toypkg.nope", cwd=repo)["error"]
    )
    assert (
        "not a Python function"
        in analysis.line_profile(PY, harness, "toypkg.Acc", cwd=repo)["error"]
    )


def test_call_graph_reports_callers_and_callees(toy):
    repo, harness = toy
    g = analysis.call_graph(PY, harness, "toypkg.outer", cwd=repo)
    assert "error" not in g, g
    assert g["function"].startswith("outer (toypkg/__init__.py:")
    assert g["callers"][0]["function"].startswith("run (harness.py:")
    assert g["callees"][0]["function"].startswith("slow_sum (toypkg/__init__.py:")
    assert g["callees"][0]["calls"] == 20 * g["iterations"]


_DEEP_PKG = """
def leaf_loop(n):
    total = 0
    for i in range(n):
        total += i * i
    return total


def helper(n):
    return leaf_loop(n) + leaf_loop(n // 2)


def mid_a(n):
    return helper(n * 3)


def mid_b(n):
    return helper(n)


def tiny():
    return 1


def fact(n):
    return 1 if n <= 1 else n * fact(n - 1)


def top(n):
    return mid_a(n) + mid_b(n) + tiny() + fact(30)
"""

_DEEP_HARNESS = """
from deeppkg import top

def setup():
    return {}

def run(state):
    state["out"] = top(3000)

def verify(state):
    assert state["out"] > 0
"""


@pytest.fixture
def deep(tmp_path: Path) -> tuple[Path, Path]:
    pkg = tmp_path / "deeppkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(textwrap.dedent(_DEEP_PKG).lstrip("\n"))
    harness = tmp_path / "harness.py"
    harness.write_text(textwrap.dedent(_DEEP_HARNESS).lstrip("\n"))
    return tmp_path, harness


def _tree_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if "%" in ln and "×" in ln]


def test_call_tree_shows_the_whole_run_several_levels_deep(deep):
    """run → top → mid_a/mid_b → helper → leaf_loop: helper is shared, so
    it is expanded once (under mid_a, its bigger caller) and referenced from
    mid_b; leaf_loop, four levels down, has the most self time."""
    repo, harness = deep
    r = analysis.call_tree(PY, harness, cwd=repo, iterations=20)
    assert "error" not in r, r
    text = r["text"]
    assert text.startswith("Call graph of run() over 20 calls")
    lines = _tree_lines(text)
    assert lines[0].startswith("100.0%") and "[1] run (harness.py:" in lines[0]

    def line_with(s: str) -> str:
        return next(ln for ln in lines if s in ln)

    def depth(ln: str) -> int:  # column where the [id] / → starts
        return min(i for i in (ln.find("["), ln.find("→")) if i >= 0)

    mid_a = line_with("] mid_a (")
    helper = line_with("] helper (deeppkg/__init__.py:")
    leaf = line_with("] leaf_loop (deeppkg/__init__.py:")
    assert lines.index(mid_a) < lines.index(helper) < lines.index(leaf)
    assert depth(mid_a) < depth(helper) < depth(leaf)
    assert "(total" in helper and "2 callers" in helper
    helper_id = helper.split("[", 1)[1].split("]", 1)[0]
    assert f"→ [{helper_id}] helper" in text  # referenced from mid_b
    assert sum("] helper (" in ln for ln in lines) == 1  # expanded once
    assert "Most self time: leaf_loop" in text
    # Recursion terminates (fact calls itself) and tiny is below 0.5%.
    assert "] tiny (" not in text
    assert r["nodes"] >= 6 and r["omitted"] >= 0


def test_call_tree_rooted_at_a_function_and_by_relative_location(deep):
    repo, harness = deep
    r = analysis.call_tree(PY, harness, "deeppkg.mid_b", cwd=repo, iterations=20)
    assert "error" not in r, r
    assert r["text"].startswith("Call graph from mid_b (deeppkg/__init__.py:")
    assert "whole-run figures" in r["text"]
    assert "] mid_a (" not in r["text"]
    # Relative file:line:func locations (as the labels print them) resolve.
    src = repo / "deeppkg" / "__init__.py"
    loc = f"deeppkg/__init__.py:{_line_of(src, 'def helper')}:helper"
    r2 = analysis.call_tree(PY, harness, loc, cwd=repo, iterations=20)
    assert r2["text"].startswith("Call graph from helper (deeppkg/__init__.py:")


def test_call_tree_thresholds_and_caps(deep):
    repo, harness = deep
    full = analysis.call_tree(PY, harness, cwd=repo, iterations=20)
    coarse = analysis.call_tree(
        PY, harness, cwd=repo, iterations=20, node_threshold=0.5
    )
    assert coarse["nodes"] < full["nodes"]
    capped = analysis.call_tree(PY, harness, cwd=repo, iterations=20, max_nodes=3)
    assert capped["nodes"] == 3 and capped["omitted"] > 0
    assert "more functions omitted" in capped["text"]
    short = analysis.call_tree(PY, harness, cwd=repo, iterations=20, max_chars=600)
    assert "more functions omitted" in short["text"]


def test_call_tree_expands_a_shared_function_under_its_largest_caller(tmp_path):
    """big() has more total time than wrap(), its main caller (top also
    calls it lightly), so it's placed before wrap; it must still be
    expanded under wrap, not under the light direct edge from top."""
    pkg = tmp_path / "sharedpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        textwrap.dedent(
            """
            def big(n):
                total = 0
                for i in range(n):
                    total += i * i
                return total


            def wrap(n):
                return big(n)


            def top():
                return wrap(200_000) + big(10_000)
            """
        ).lstrip("\n")
    )
    harness = tmp_path / "harness.py"
    harness.write_text(
        "from sharedpkg import top\n"
        "def setup():\n    return {}\n"
        "def run(state):\n    state['o'] = top()\n"
        "def verify(state):\n    assert state['o'] > 0\n"
    )
    r = analysis.call_tree(PY, harness, cwd=tmp_path, iterations=3)
    assert "error" not in r, r
    lines = _tree_lines(r["text"])
    expanded = [ln for ln in lines if "→" not in ln]  # skip back-references
    wrap = next(i for i, ln in enumerate(expanded) if "] wrap (sharedpkg" in ln)
    big = next(i for i, ln in enumerate(expanded) if "] big (sharedpkg" in ln)
    assert big == wrap + 1

    def col(ln: str) -> int:  # where the [id] starts = nesting depth
        return ln.index("[")

    assert col(expanded[big]) > col(expanded[wrap])  # nested under wrap
    assert any("→ [" in ln and "big" in ln for ln in lines)  # top's edge


def test_call_tree_errors_are_returned(deep):
    repo, harness = deep
    r = analysis.call_tree(PY, harness, "deeppkg.nope", cwd=repo, iterations=5)
    assert "error" in r


def test_call_graph_tool_defaults_to_the_whole_run(deep):
    repo, harness = deep
    tools = {
        t.name: t
        for t in registry.build_supervisor_tools(
            delegate=dict,
            workspace_root=repo,
            repo_dir=repo,
            venv_python=PY,
            extraction_path=harness,
        )
    }
    out = tools["call_graph"].handler({})
    assert out["text"].startswith("Call graph of run()")
    assert "] leaf_loop (" in out["text"]
    assert "qualname" not in tools["call_graph"].input_schema.get("required", [])


def test_sampling_profile_tree_mentions_hot_function(toy):
    repo, harness = toy
    r = analysis.sampling_profile(PY, harness, cwd=repo, seconds=0.5)
    assert "error" not in r, r
    assert r["run_calls"] > 0
    assert "slow_sum" in r["tree"]


def _analyze(*args, sampling: bool = False, **kwargs):
    """The focus battery plus its text (sampling off unless asked: ~1.5 s)."""
    s = battery.snapshot(*args, sampling=sampling, **kwargs)
    s.text = battery.format_focus(s)
    return s


def _outer_focus(repo: Path) -> FocusHint:
    src = repo / "toypkg" / "__init__.py"
    return FocusHint(
        funcname="outer",
        filename=str(src),
        lineno=_line_of(src, "def outer"),
        qualname="toypkg.wrong_guess",  # ignored: analysis uses the location
    )


def test_focus_descends_into_dominant_in_repo_callee(toy):
    """outer spends ~all its time in slow_sum, so the focus moves there; the
    brief carries the chain, slow_sum's call graph, hot lines and source."""
    repo, harness = toy
    a = _analyze(PY, harness, battery.location(_outer_focus(repo)), cwd=repo)
    assert a.focus is not None
    assert a.focus.funcname == "slow_sum"
    assert a.focus.qualname == "toypkg.slow_sum"
    assert a.focus.explored_key == battery.location(a.focus)
    assert a.chain[0] == "outer" and a.chain[1].startswith("slow_sum (")
    assert "Focus descended" in a.text and "outer → slow_sum" in a.text
    assert "Hottest lines of slow_sum" in a.text
    assert "total += x * x" in a.text
    assert "```python\ndef slow_sum(xs):" in a.text  # source included
    assert len(a.text) <= battery.FOCUS_MAX_CHARS + 30


def test_focus_no_descent_when_disabled(toy):
    repo, harness = toy
    a = _analyze(
        PY, harness, battery.location(_outer_focus(repo)), cwd=repo, descend=False
    )
    assert a.focus.funcname == "outer" and a.chain == ["outer"]
    assert "Focus descended" not in a.text
    # The deep call tree below the focus, rooted at outer.
    assert "Call graph from outer (toypkg/__init__.py:" in a.text
    assert "[2] slow_sum (toypkg/__init__.py:1)" in a.text
    assert "out += slow_sum(range(200))" in a.text


def test_focus_descent_stops_before_explored_functions(toy):
    """A later loop iteration must not descend back onto a function an
    earlier iteration already worked on."""
    repo, harness = toy
    start = battery.location(_outer_focus(repo))
    first = _analyze(PY, harness, start, cwd=repo)
    assert first.focus.funcname == "slow_sum"
    again = _analyze(PY, harness, start, cwd=repo, avoid={first.focus.explored_key})
    assert again.focus.funcname == "outer" and again.chain == ["outer"]
    assert "descent stopped before slow_sum" in again.text
    assert "earlier iteration" in again.text


def test_focus_no_descent_without_dominant_in_repo_callee(toy):
    """Acc.compute's time is its own loop plus builtins (list.append), not
    an in-repo callee, so the focus stays; the qualname is exact."""
    repo, harness = toy
    a = _analyze(PY, harness, "toypkg.Acc.compute", cwd=repo)
    assert a.chain == ["Acc.compute"]
    assert a.focus.qualname == "toypkg.Acc.compute"
    assert "acc.append" in a.text


def test_focus_brief_is_none_when_analysis_fails(toy):
    repo, harness = toy
    focus = FocusHint(funcname="ghost", filename="/nowhere.py", lineno=1)
    s = battery.snapshot(PY, harness, battery.location(focus), cwd=repo)
    assert s.error and s.focus is None
    assert battery.format_focus(s) is None


def test_only_the_supervisor_gets_analysis_tools(toy):
    repo, harness = toy
    kwargs = dict(
        workspace_root=repo, repo_dir=repo, venv_python=PY, extraction_path=harness
    )
    sup = {
        t.name
        for t in registry.build_supervisor_tools(delegate=dict, refocus=dict, **kwargs)
    }
    wrk = {t.name for t in registry.build_worker_tools(**kwargs)}
    new = {"profile_lines", "call_graph", "profile_sampling"}
    assert new <= sup
    assert not (new & wrk)
    assert "delegate_to_worker" in sup and "refocus" in sup
    # Candidates are measured automatically after each delegation.
    assert "measure_candidate" not in sup and "measure_candidate" not in wrk
    assert "edit_file" not in sup


def test_ensure_packages_is_noop_when_importable(monkeypatch):
    venv_mod._ensured.clear()
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(venv_mod.subprocess, "run", fake_run)
    assert venv_mod.ensure_packages(Path("/v/python"), ("line_profiler",)) is None
    assert len(calls) == 1 and calls[0][1] == "-c"  # import probe only
    # Cached: no second probe.
    assert venv_mod.ensure_packages(Path("/v/python"), ("line_profiler",)) is None
    assert len(calls) == 1


def test_ensure_packages_reports_pip_failure(monkeypatch):
    venv_mod._ensured.clear()

    def fake_run(cmd, **kw):
        if "sys.prefix" in " ".join(cmd):  # venv check passes
            return subprocess.CompletedProcess(cmd, 0, "True\n", "")
        rc = 1  # import probe fails, then pip fails
        return subprocess.CompletedProcess(cmd, rc, "", "No matching distribution")

    monkeypatch.setattr(venv_mod.subprocess, "run", fake_run)
    err = venv_mod.ensure_packages(Path("/v/python"), ("pyinstrument",))
    assert err and "pyinstrument==5.1.4" in err and "No matching" in err
    venv_mod._ensured.clear()


@pytest.mark.parametrize("no_focus", [False, True])
def test_optimize_cli_picks_focus_unless_disabled(monkeypatch, tmp_path, no_focus):
    from spinwright.cli import optimize as cli_optimize
    from spinwright.llm.factory import ModelRoles

    sentinel = FocusHint(funcname="f", filename="x.py", lineno=1)
    seen = {}
    monkeypatch.setattr(
        cli_optimize, "_resolve_workspace", lambda _: SimpleNamespace(root=tmp_path)
    )
    monkeypatch.setattr(cli_optimize, "resolve_extraction", lambda *a, **k: tmp_path)
    monkeypatch.setattr(
        cli_optimize,
        "build_roles",
        lambda *a, **k: ModelRoles.same(object(), "m"),
    )
    monkeypatch.setattr(cli_optimize, "_pick_focus", lambda *a: sentinel)
    monkeypatch.setattr(
        cli_optimize.reference_mod, "measure_unchanged", lambda *a, **k: None
    )
    monkeypatch.setattr(
        cli_optimize.opt_mod,
        "optimize_once",
        lambda **kw: seen.update(kw) or SimpleNamespace(accepted=False),
    )
    monkeypatch.setattr(cli_optimize, "_report", lambda r: None)
    args = argparse.Namespace(
        workspace=str(tmp_path), extraction="x", config=None, no_focus=no_focus
    )
    cli_optimize.run(args)
    assert seen["focus_hint"] is (None if no_focus else sentinel)


def test_ensure_packages_never_installs_outside_a_venv(monkeypatch):
    venv_mod._ensured.clear()
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "sys.prefix" in " ".join(cmd):
            return subprocess.CompletedProcess(cmd, 0, "False\n", "")
        return subprocess.CompletedProcess(cmd, 1, "", "")  # import fails

    monkeypatch.setattr(venv_mod.subprocess, "run", fake_run)
    err = venv_mod.ensure_packages(Path("/usr/bin/python3"), ("line_profiler",))
    assert err and "not a virtual environment" in err
    assert not any("pip" in c for c in calls)
    venv_mod._ensured.clear()


def test_focus_analysis_carries_source_for_delegations(toy):
    repo, harness = toy
    a = _analyze(PY, harness, "toypkg.slow_sum", cwd=repo)
    assert a.source is not None and a.source.startswith("def slow_sum(xs):")
    assert a.source_location == "toypkg/__init__.py:1"


def test_worker_message_includes_focus_source_and_flags_staleness():
    from spinwright.optimization import optimize

    src = ("toypkg/__init__.py:1", "def slow_sum(xs):\n    return 0\n")
    first = optimize._build_worker_message(
        extraction_path=Path("/h.py"),
        focus_hint=None,
        task="do it",
        focus_source=src,
    )
    assert "def slow_sum(xs):" in first and "no need to read_source" in first
    assert first.index("def slow_sum") < first.index("Task from the supervisor")
    later = optimize._build_worker_message(
        extraction_path=Path("/h.py"),
        focus_hint=None,
        task="fix it",
        focus_source=src,
        source_may_be_stale=True,
    )
    assert "Earlier delegations may have edited it" in later


def test_both_roles_get_read_lines(toy):
    repo, harness = toy
    kwargs = dict(
        workspace_root=repo, repo_dir=repo, venv_python=PY, extraction_path=harness
    )
    sup = {t.name for t in registry.build_supervisor_tools(delegate=dict, **kwargs)}
    wrk = {t.name for t in registry.build_worker_tools(**kwargs)}
    assert "read_lines" in sup and "read_lines" in wrk


def test_supervisor_prompt_describes_the_automatic_battery():
    from spinwright.optimization import optimize

    prompt = " ".join(
        optimize._build_system_prompt(
            threshold=0.2,
            primary_metric="walltime_median",
            focus_hint=None,
            tools=[],
        ).split()
    )
    assert "measure_candidate" not in prompt
    assert "Analysis comes to you automatically" in prompt
    assert "returns a `candidate` snapshot" in prompt
    assert "never use the profilers to estimate a patch's gain" in prompt


# ---------------------------------------------------------------------------
# Analysis battery (profiling.battery)
# ---------------------------------------------------------------------------


def test_battery_snapshot_has_tree_stats_lines_and_sampling(deep):
    """One battery: descent, the tree below the final focus, whole-run stats
    per run() call, hottest lines with source, and the sampling profile."""
    repo, harness = deep
    s = battery.snapshot(PY, harness, "deeppkg.helper", cwd=repo)
    assert s.error is None and s.focus is not None
    # helper → leaf_loop dominates (100%), so the focus descends.
    assert s.focus.funcname == "leaf_loop" and s.chain[0] == "helper"
    assert s.tree_text.startswith("Call graph from leaf_loop (")
    shorts = [r["short"] for r in s.stats]
    assert "leaf_loop" in shorts and "helper" in shorts
    leaf = next(r for r in s.stats if r["short"] == "leaf_loop")
    assert leaf["cum_ms"] > 0 and leaf["calls_per_run"] == 4  # 2 per helper call
    assert s.lines is not None and s.source.startswith("def leaf_loop(n):")
    assert s.sampling_text and "leaf_loop" in s.sampling_text
    text = battery.format_focus(s)
    assert "Sampling profile of run()" in text
    assert "Hottest lines of leaf_loop" in text


def test_battery_from_run_without_descent(deep):
    repo, harness = deep
    s = battery.snapshot(PY, harness, "", cwd=repo, descend=False, sampling=False)
    assert s.focus_is_run and s.lines is None  # run() itself isn't line-profiled
    assert s.tree_text.startswith("Call graph of run()")


def test_profiling_iterations_follow_the_time_budget(deep):
    """A fixed iteration count would take seconds on a 20 ms harness; the
    budget cuts it (and never goes below 3)."""
    repo, harness = deep
    g = analysis.call_graph(
        PY, harness, "deeppkg.helper", cwd=repo, iterations=10_000, budget_seconds=0.05
    )
    assert "error" not in g, g
    assert 3 <= g["iterations"] < 10_000


def _row(key, cum, calls=1.0, pct=10.0):
    return {
        "key": key,
        "short": key,
        "label": key,
        "calls_per_run": calls,
        "self_ms": cum / 2,
        "cum_ms": cum,
        "pct": pct,
    }


def test_format_changes_orders_movers_and_marks_new_and_gone():
    before = [_row("sort", 10.0), _row("take", 4.0), _row("steady", 1.0)]
    after = [_row("sort", 2.0, calls=2), _row("steady", 1.01), _row("radix", 3.0)]
    text = battery.format_changes(before, after)
    lines = text.splitlines()[1:]
    assert lines[0].startswith("- sort: 10.000 → 2.000 ms/run (-80%)")
    assert "calls/run 1 → 2" in lines[0]
    assert any(line.startswith("- take: 4.000 ms/run → gone") for line in lines)
    assert any(line.startswith("- radix: new, 3.000 ms/run") for line in lines)
    assert lines[-1].startswith("- steady:")  # smallest move last
    assert battery.format_changes([], []) is None
