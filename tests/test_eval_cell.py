from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.agent_script import review_turns, text_turn, tool_turn
from tests.test_optimize import (
    _EXTRACTION,
    _FAST_TARGET_REPLACEMENT,
    FakeClient,
    _make_workspace,
)
from spinwright.evals import cell as cell_mod
from spinwright.evals import report as report_mod
from spinwright.evals import suite as suite_mod
from spinwright.evals.suite import Cell


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _toy_suite(tmp_path: Path) -> tuple[Path, Path]:
    """A prepped toy workspace plus a suite pinned to its commit, whose
    frozen harness (bench.py) is new to the repo."""
    ws, _ = _make_workspace(tmp_path)
    repo = ws.repo_dir
    # The fixture symlinks the base interpreter, which loses this venv's
    # site-packages; the regression check needs pytest, so wrap instead.
    py = ws.venv_dir / "bin" / "python"
    py.unlink()
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_toy.py").write_text(
        "from target_pkg import sum_squares\n\n"
        "def test_sum():\n    assert sum_squares(3) == 5\n"
    )
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=x@x", "-c", "user.name=x", "commit", "-m", "tests")
    commit = _git(repo, "rev-parse", "HEAD")

    d = tmp_path / "suite"
    (d / "harnesses").mkdir(parents=True)
    (d / "harnesses" / "bench.py").write_text(textwrap.dedent(_EXTRACTION).lstrip("\n"))
    (d / "suite.toml").write_text(
        textwrap.dedent(
            f"""
            name = "toy-1"
            repo = "https://example.com/toy.git"
            commit = "{commit}"

            [config]
            measurement = {{ improvement_threshold = 0.20, walltime_repeats = 3 }}
            budget = {{ max_patches_proposed = 1, max_extraction_turns = 8, max_worker_delegations = 2 }}

            [[case]]
            id = "sum"
            nodeid = "tests/test_toy.py::test_sum"
            harness = "harnesses/bench.py"
            regression = ["tests"]
            """
        )
    )
    return ws.root, d


def _cell(sup="ollama/glm-5.4", wrk="ollama/glm-5.4") -> Cell:
    return Cell(
        case="sum",
        pair="glm",
        supervisor=sup,
        worker=wrk,
        judge="anthropic/claude-opus-5-5",
        repeat=1,
        id="sum--glm--r1",
    )


@pytest.mark.slow
def test_run_cell_scores_with_the_judge(tmp_path: Path):
    root, suite_dir = _toy_suite(tmp_path)
    suite = suite_mod.load(suite_dir)
    target_file = str((root / "repo" / "target_pkg" / "__init__.py").resolve())
    client = FakeClient()
    client.messages.queue(
        # supervisor delegates; the worker removes the sleep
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
        text_turn("done"),
        *review_turns("recommend"),  # the pair's own review (the gate)
        *review_turns("neutral", summary="Judge: fine but obvious."),  # the judge
    )
    specs = []

    def factory(spec: str):
        specs.append(spec)
        return client, "fake-model"

    out = cell_mod.run_cell(
        suite, _cell(), tmp_path / "out", workspace=root, provider_factory=factory
    )
    d = json.loads((tmp_path / "out" / "cell.json").read_text())
    assert d == out.data
    assert d["status"] == "ok", d.get("error")
    assert d["suite"] == {
        "name": "toy-1",
        "hash": suite.hash,
        "commit": suite.commit,
        "case_hash": suite.case("sum").hash,
    }
    assert set(specs) == {"ollama/glm-5.4", "anthropic/claude-opus-5-5"}
    assert d["accepted"] == 1 and d["success"] is True
    assert d["regression"]["passed"] is True
    it = d["iterations"][0]
    assert it["pair_review"] == "recommend"
    assert it["judge"]["verdict"] == "neutral"
    assert it["judge"]["summary"] == "Judge: fine but obvious."
    assert it["delegations"] == 1 and it["tool_calls"] == {"delegate_to_worker": 1}
    assert it["improvement_pct"] > 20
    assert d["best"]["improvement_pct"] == it["improvement_pct"]
    assert set(d["tokens"]) == {"supervisor", "worker", "judge"}
    assert (tmp_path / "out" / "run" / "run_summary.json").exists()
    assert "sleep" in (tmp_path / "out" / "diff.patch").read_text()
    # the harness was committed as spinwright on a fresh eval branch
    repo = root / "repo"
    assert _git(repo, "branch", "--show-current") == "spinwright/eval-sum--glm--r1"
    assert (repo / "spinwright" / "bench.py").exists()
    assert not client.messages.responses

    md, _ = report_mod.report([d])
    assert "| glm |" in md and "| 1/1 |" in md


@pytest.mark.slow
def test_run_cell_records_errors_instead_of_raising(tmp_path: Path):
    root, suite_dir = _toy_suite(tmp_path)
    suite = suite_mod.load(suite_dir)

    def factory(spec: str):
        if spec == "ollama/nope":
            raise RuntimeError("model 'nope' not found")
        return FakeClient(), "fake-model"

    out = cell_mod.run_cell(
        suite,
        _cell(wrk="ollama/nope"),
        tmp_path / "out",
        workspace=root,
        provider_factory=factory,
    )
    assert out.status == "error"
    assert out.data["error_kind"] == "model_not_found"
    assert out.data["stage"] == "models"
    assert (tmp_path / "out" / "cell.json").exists()

    # A provider failing mid-loop (here: no scripted response) is also an error.
    out2 = cell_mod.run_cell(
        suite, _cell(), tmp_path / "out2", workspace=root,
        provider_factory=lambda spec: (FakeClient(), "fake-model"),
    )  # fmt: skip
    assert out2.status == "error"
    assert out2.data["error"]


def test_run_cell_records_a_timeout(tmp_path: Path, monkeypatch):
    d = tmp_path / "suite"
    (d / "h").mkdir(parents=True)
    (d / "h" / "bench.py").write_text("def run(state): pass\n")
    (d / "suite.toml").write_text(
        'name = "t"\nrepo = "https://example.com/t.git"\n'
        f'commit = "{"a" * 40}"\n'
        '[[case]]\nid = "c"\nnodeid = "t.py::test_c"\nharness = "h/bench.py"\n'
    )
    suite = suite_mod.load(d)

    def slow_prep(*args, **kwargs):
        import time

        time.sleep(5)

    monkeypatch.setattr(cell_mod, "prepare_workspace", slow_prep)
    cell = Cell(
        case="c", pair="p", supervisor="ollama/a", worker="ollama/b",
        judge="anthropic/j", repeat=1, id="c--p--r1",
    )  # fmt: skip
    out = cell_mod.run_cell(
        suite,
        cell,
        tmp_path / "out",
        provider_factory=lambda spec: (FakeClient(), "fake-model"),
        timeout_minutes=0.005,  # 0.3 s
        emit=lambda m: None,
    )
    assert out.status == "error"
    assert out.data["error_kind"] == "timeout"
    assert "stage workspace" in out.data["error"]
    assert out.data["elapsed_seconds"] < 3
    assert json.loads((tmp_path / "out" / "cell.json").read_text())["status"] == "error"


def _rejected_iteration(diff: str, *, review_verdict: str = "not_recommended"):
    from types import SimpleNamespace

    from spinwright.optimization.review import PatchReview

    return SimpleNamespace(
        accepted=False,
        measurement_passed=True,
        diff=diff,
        review=PatchReview(
            verdict=review_verdict,
            summary="Breaks boolean keys.",
            performance="Real 5x.",
            complexity="Two paths.",
        ),
    )


def test_judge_sees_the_review_rejection_and_the_patched_tree(tmp_path: Path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "m.py").write_text("x = 1\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=x@x", "-c", "user.name=x", "commit", "-qm", "a")
    (repo / "m.py").write_text("x = 2\n")
    diff = _git(repo, "diff") + "\n"
    _git(repo, "checkout", "m.py")

    it = _rejected_iteration(diff)
    assert cell_mod._apply_for_judge(repo, it) is True
    assert (repo / "m.py").read_text() == "x = 2\n"
    note = cell_mod._outcome_note(it, applied=True)
    assert "passed the measurement gate" in note
    assert "Breaks boolean keys." in note and "WITH this patch" in note
    cell_mod._unapply_for_judge(repo, it)
    assert (repo / "m.py").read_text() == "x = 1\n"

    # A patch that no longer applies: the judge is told it reads the old code.
    bad = _rejected_iteration("diff --git a/nope.py b/nope.py\n--- a/nope.py\n")
    assert cell_mod._apply_for_judge(repo, bad) is False
    assert "WITHOUT" in cell_mod._outcome_note(bad, applied=False)


def test_freeze_add_appends_a_case_pinned_to_its_own_commit(tmp_path: Path):
    from spinwright.evals import freeze as freeze_mod
    from spinwright.evals.suite import SuiteError
    from spinwright.repo import workspace as workspace_mod

    root, suite_dir = _toy_suite(tmp_path)
    ws = workspace_mod.reuse(root)
    repo = ws.repo_dir
    # The target moves on, then a run extracts a harness (a spinwright commit).
    (repo / "tests" / "test_more.py").write_text(
        "from target_pkg import sum_squares\n\n"
        "def test_more():\n    assert sum_squares(4) == 14\n"
    )
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=x@x", "-c", "user.name=x", "commit", "-m", "more")
    find_commit = _git(repo, "rev-parse", "HEAD")
    corpus = repo / "spinwright"
    corpus.mkdir(exist_ok=True)
    stem = "tests_test_more__test_more"
    (corpus / f"{stem}.py").write_text(textwrap.dedent(_EXTRACTION).lstrip("\n"))
    (corpus / f"{stem}.NOTES.md").write_text("notes\n")
    workspace_mod.commit(
        ws, [corpus / f"{stem}.py", corpus / f"{stem}.NOTES.md"], "spinwright: extract"
    )
    before = suite_mod.load(suite_dir)

    ids = freeze_mod.add_cases(
        root,
        suite_dir,
        nodeids=["tests/test_more.py::test_more"],
        min_run_seconds=0.0,
        note="found in PR #1",
    )
    assert ids == ["more"]
    after = suite_mod.load(suite_dir)
    new = after.case("more")
    assert new.commit == find_commit and after.commit_for(new) == find_commit
    assert after.commit_for(after.case("sum")) == before.commit
    # The old case's version is unchanged, so its results stay comparable.
    assert after.case("sum").hash == before.case("sum").hash
    assert after.hash != before.hash
    assert "# found in PR #1" in (suite_dir / "suite.toml").read_text()
    assert (suite_dir / "harnesses" / f"{stem}.NOTES.md").exists()

    # Adding the same test at the same commit is refused, and nothing changes.
    text = (suite_dir / "suite.toml").read_text()
    with pytest.raises(SuiteError, match="already has"):
        freeze_mod.add_cases(root, suite_dir, nodeids=["tests/test_more.py::test_more"])
    assert (suite_dir / "suite.toml").read_text() == text


def test_freeze_add_restores_the_suite_on_failure(tmp_path: Path):
    from spinwright.evals import freeze as freeze_mod
    from spinwright.evals.suite import SuiteError
    from spinwright.repo import workspace as workspace_mod

    root, suite_dir = _toy_suite(tmp_path)
    ws = workspace_mod.reuse(root)
    repo = ws.repo_dir
    # Same test and commit as the existing case: refused up front.
    with pytest.raises(SuiteError, match="already has"):
        freeze_mod.add_cases(root, suite_dir, nodeids=["tests/test_toy.py::test_sum"])
    # At a newer commit it is a new case, but this harness fails its check.
    (repo / "README").write_text("moved on\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.email=x@x", "-c", "user.name=x", "commit", "-m", "next")
    corpus = repo / "spinwright"
    corpus.mkdir(exist_ok=True)
    bad = corpus / "tests_test_toy__test_sum.py"
    bad.write_text("def setup():\n    raise RuntimeError('boom')\n")
    workspace_mod.commit(ws, [bad], "spinwright: extract")
    text = (suite_dir / "suite.toml").read_text()
    files = sorted((suite_dir / "harnesses").iterdir())
    with pytest.raises(SuiteError, match="sanity check"):
        freeze_mod.add_cases(root, suite_dir, nodeids=["tests/test_toy.py::test_sum"])
    assert (suite_dir / "suite.toml").read_text() == text
    assert sorted((suite_dir / "harnesses").iterdir()) == files
