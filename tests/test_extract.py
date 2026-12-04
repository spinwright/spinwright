from __future__ import annotations

import copy
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spinwright.llm.factory import ModelRoles
from spinwright import config as cfg_mod
from spinwright.extraction import extract
from spinwright.repo.workspace import Workspace


# ---------------------------------------------------------------------------
# Fake SDK (same shape as test_dispatch.py — kept local to avoid import churn)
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
# Workspace fixture: tmp dir, fake venv (symlink to sys.executable), git init
# ---------------------------------------------------------------------------


def _make_workspace(tmp_path: Path, test_source: str) -> Workspace:
    root = tmp_path / "ws"
    repo = root / "repo"
    venv_dir = root / ".venv"

    (venv_dir / "bin").mkdir(parents=True)
    (venv_dir / "bin" / "python").symlink_to(Path(sys.executable))

    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_mod.py").write_text(
        textwrap.dedent(test_source).lstrip("\n")
    )
    # Trivial package so the extraction can `from target_pkg import ...`
    (repo / "target_pkg").mkdir()
    (repo / "target_pkg" / "__init__.py").write_text(
        "def sum_of_squares(xs):\n    return sum(x * x for x in xs)\n"
    )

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
        venv_dir=venv_dir,
        branch="spinwright/test",
        base_sha=base_sha,
        keep=True,
    )


_DEFAULT_TEST = """
    from target_pkg import sum_of_squares

    def test_sum_of_squares():
        xs = list(range(100))
        assert sum_of_squares(xs) == sum(x * x for x in xs)
"""


def _config(
    corpus_dir: str = "extractions",
    min_run_seconds: float = 0.0,
    lint_command: str = "",
) -> cfg_mod.Config:
    # min_run_seconds=0 disables the sizing check except in the sizing tests,
    # whose scripted turns include the worker's sizing round.
    return cfg_mod.from_dict(
        {
            "corpus": {"dir": corpus_dir},
            "budget": {"max_extraction_turns": 6},
            "measurement": {"min_run_seconds": min_run_seconds},
            "pr": {"lint_command": lint_command},
        }
    )


# ---------------------------------------------------------------------------
# sanitize_test_id
# ---------------------------------------------------------------------------


def test_sanitize_function_id():
    assert (
        extract.sanitize_test_id("tests/test_foo.py::test_bar")
        == "tests_test_foo__test_bar"
    )


def test_sanitize_method_id():
    assert (
        extract.sanitize_test_id("tests/test_foo.py::TestThing::test_bar")
        == "tests_test_foo__TestThing__test_bar"
    )


def test_sanitize_strips_parametrize_suffix():
    assert (
        extract.sanitize_test_id("tests/test_foo.py::test_bar[1]")
        == "tests_test_foo__test_bar"
    )


def test_sanitize_root_level_test_file_is_not_collectable():
    # A root-level nodeid would otherwise yield ``test_foo__test_bar.py``,
    # which pytest's default ``test_*.py`` pattern collects.
    name = extract.sanitize_test_id("test_foo.py::test_bar")
    assert name == "sw_test_foo__test_bar"


def test_sanitize_trailing_test_is_not_collectable():
    # ``*_test.py`` is pytest's other default pattern.
    name = extract.sanitize_test_id("tests/test_foo.py::TestThing::bar_test")
    assert name == "tests_test_foo__TestThing__bar_test_sw"
    assert not name.startswith("test_")


# ---------------------------------------------------------------------------
# Happy path: LLM writes a good extraction and ends the turn
# ---------------------------------------------------------------------------


_GOOD_EXTRACTION = """
from target_pkg import sum_of_squares

def setup():
    return {"xs": list(range(100))}

def run(state):
    state["_out"] = sum_of_squares(state["xs"])

def verify(state):
    assert state["_out"] == sum(x * x for x in state["xs"])
"""


def test_happy_path_writes_commits_and_succeeds(tmp_path: Path):
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    cfg = _config()

    client = FakeClient()
    client.messages.queue(
        FakeMessage(
            content=[
                FakeText(text="writing extraction"),
                FakeToolUse(
                    id="tu_1",
                    name="write_file",
                    input={
                        # The path the orchestrator dictates is the resolved
                        # corpus path — the LLM is supposed to use it. We
                        # mirror that here by writing into corpus_dir.
                        "path": str(
                            (
                                ws.repo_dir
                                / "extractions"
                                / "tests_test_mod__test_sum_of_squares.py"
                            ).resolve()
                        ),
                        "content": _GOOD_EXTRACTION.lstrip("\n"),
                    },
                ),
            ],
            stop_reason="tool_use",
        ),
        FakeMessage(content=[FakeText(text="done")], stop_reason="end_turn"),
        *_extraction_review("approve", "Faithful to the test."),
    )

    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )

    assert result.success, result.failure_reason
    assert result.extraction_path is not None
    assert result.extraction_path.exists()
    assert result.notes_path is not None and result.notes_path.exists()
    assert result.commit_sha is not None
    assert result.sanity_passed
    # NOTES.md contains commit SHA + nodeid + date + the supervisor review
    notes = result.notes_path.read_text()
    assert "test_sum_of_squares" in notes
    assert ws.base_sha in notes
    assert [r.verdict for r in result.reviews] == ["approve"]
    assert "Verdict: **approve**" in notes
    assert "Faithful to the test." in notes
    assert not client.messages.responses  # every scripted turn consumed


def _extraction_review(verdict: str, feedback: str) -> list[FakeMessage]:
    """Supervisor turns: submit_extraction_review, then end the turn."""
    return [
        FakeMessage(
            content=[
                FakeToolUse(
                    id=f"rv_{verdict}",
                    name="submit_extraction_review",
                    input={"verdict": verdict, "feedback": feedback},
                )
            ],
            stop_reason="tool_use",
        ),
        FakeMessage(content=[FakeText(text="reviewed")], stop_reason="end_turn"),
    ]


_REVISED_EXTRACTION = _GOOD_EXTRACTION.replace("range(100)", "range(1000)")


def test_review_revise_triggers_worker_revision_then_approve(tmp_path: Path):
    """Supervisor asks for a revision; the worker revises; the second review
    approves. Both reviews and the revision conversation are recorded."""
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    cfg = _config()
    target = str(
        (
            ws.repo_dir / "extractions" / "tests_test_mod__test_sum_of_squares.py"
        ).resolve()
    )

    def _write(content: str, tu_id: str) -> list[FakeMessage]:
        return [
            FakeMessage(
                content=[
                    FakeToolUse(
                        id=tu_id,
                        name="write_file",
                        input={"path": target, "content": content.lstrip("\n")},
                    )
                ],
                stop_reason="tool_use",
            ),
            FakeMessage(content=[FakeText(text="written")], stop_reason="end_turn"),
        ]

    client = FakeClient()
    client.messages.queue(
        *_write(_GOOD_EXTRACTION, "w1"),
        *_extraction_review("revise", "Use a larger input (1000 items)."),
        *_write(_REVISED_EXTRACTION, "w2"),
        *_extraction_review("approve", "Now representative."),
    )
    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.success, result.failure_reason
    assert [r.verdict for r in result.reviews] == ["revise", "approve"]
    assert len(result.revision_conversations) == 1
    assert "range(1000)" in result.extraction_path.read_text()
    # The revision request carried the reviewer's feedback to the worker.
    revision_call = client.messages.calls[4]
    assert "Use a larger input" in str(revision_call["messages"][0])
    notes = result.notes_path.read_text()
    assert "Verdict: **approve**" in notes
    assert "Revision rounds: 1" in notes
    assert not client.messages.responses


def test_revision_that_breaks_sanity_is_rolled_back(tmp_path: Path):
    """A revision that fails the sanity check is discarded: the previously
    passing harness is committed, with the unresolved review in NOTES.md."""
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    cfg = _config()
    target = str(
        (
            ws.repo_dir / "extractions" / "tests_test_mod__test_sum_of_squares.py"
        ).resolve()
    )
    client = FakeClient()
    client.messages.queue(
        FakeMessage(
            content=[
                FakeToolUse(
                    id="w1",
                    name="write_file",
                    input={"path": target, "content": _GOOD_EXTRACTION.lstrip("\n")},
                )
            ],
            stop_reason="tool_use",
        ),
        FakeMessage(content=[FakeText(text="written")], stop_reason="end_turn"),
        *_extraction_review("revise", "Tighten verify."),
        FakeMessage(
            content=[
                FakeToolUse(
                    id="w2",
                    name="write_file",
                    input={"path": target, "content": _BROKEN_EXTRACTION.lstrip("\n")},
                )
            ],
            stop_reason="tool_use",
        ),
        FakeMessage(content=[FakeText(text="revised")], stop_reason="end_turn"),
    )
    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.success
    assert result.extraction_path.read_text() == _GOOD_EXTRACTION.lstrip("\n")
    assert [r.verdict for r in result.reviews] == ["revise"]
    assert "Verdict: **revise**" in result.notes_path.read_text()
    assert not client.messages.responses


# ---------------------------------------------------------------------------
# Broken extraction → sanity check fails → no commit
# ---------------------------------------------------------------------------


_BROKEN_EXTRACTION = """
from target_pkg import sum_of_squares

def setup():
    return {"xs": list(range(100))}

def run(state):
    state["_out"] = sum_of_squares(state["xs"])

def verify(state):
    assert state["_out"] == 0   # wrong on purpose
"""


def test_sanity_failure_does_not_commit(tmp_path: Path):
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    cfg = _config()

    target = str(
        (
            ws.repo_dir / "extractions" / "tests_test_mod__test_sum_of_squares.py"
        ).resolve()
    )
    client = FakeClient()
    client.messages.queue(
        FakeMessage(
            content=[
                FakeToolUse(
                    id="tu_1",
                    name="write_file",
                    input={"path": target, "content": _BROKEN_EXTRACTION.lstrip("\n")},
                )
            ],
            stop_reason="tool_use",
        ),
        FakeMessage(content=[FakeText(text="should be good")], stop_reason="end_turn"),
    )

    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert not result.success
    assert result.sanity_passed is False
    assert result.sanity_error is not None
    assert "AssertionError" in result.sanity_error
    assert result.commit_sha is None
    # Working branch should have no new commits beyond init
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
    assert len(log) == 1


# ---------------------------------------------------------------------------
# LLM never writes the file → orchestrator reports failure
# ---------------------------------------------------------------------------


def test_missing_extraction_reports_failure(tmp_path: Path):
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    cfg = _config()
    client = FakeClient()
    client.messages.queue(
        FakeMessage(
            content=[FakeText(text="I refuse to write the file")],
            stop_reason="end_turn",
        ),
    )
    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert not result.success
    assert result.extraction_path is None
    assert result.commit_sha is None
    assert "without writing" in (result.failure_reason or "")


# ---------------------------------------------------------------------------
# Ineligible test → bail out before calling the LLM at all
# ---------------------------------------------------------------------------


_INELIGIBLE_TEST = """
    import pytest

    @pytest.mark.parametrize('n', [1, 2])
    def test_param(n):
        assert n > 0
"""


def test_ineligible_test_short_circuits(tmp_path: Path):
    ws = _make_workspace(tmp_path, _INELIGIBLE_TEST)
    cfg = _config()
    client = (
        FakeClient()
    )  # no responses queued — if extract calls the LLM, AssertionError

    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_param",
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert not result.success
    assert result.failure_reason and "ineligible" in result.failure_reason
    assert result.eligibility_reasons
    # FakeClient was never called
    assert client.messages.calls == []


# ---------------------------------------------------------------------------
# Test file missing → fail before LLM
# ---------------------------------------------------------------------------


def test_missing_test_file_short_circuits(tmp_path: Path):
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    cfg = _config()
    client = FakeClient()
    result = extract.extract(
        ws=ws,
        nodeid="tests/does_not_exist.py::test_x",
        config=cfg,
        models=ModelRoles.same(client, "claude-test"),
    )
    assert not result.success
    assert "not found" in (result.failure_reason or "")
    assert client.messages.calls == []


# ---------------------------------------------------------------------------
# Sizing: run() must take at least measurement.min_run_seconds
# ---------------------------------------------------------------------------


# Stands in for "a larger workload": the same call plus ~3 ms of waiting.
_SIZED_EXTRACTION = _GOOD_EXTRACTION.replace(
    "from target_pkg import sum_of_squares",
    "import time\nfrom target_pkg import sum_of_squares",
).replace(
    'state["_out"] = sum_of_squares(state["xs"])',
    'state["_out"] = sum_of_squares(state["xs"])\n    time.sleep(0.003)',
)


def _write_turns(path: Path, content: str, tool_id: str) -> list[FakeMessage]:
    return [
        FakeMessage(
            content=[
                FakeToolUse(
                    id=tool_id,
                    name="write_file",
                    input={"path": str(path), "content": content.lstrip("\n")},
                )
            ],
            stop_reason="tool_use",
        ),
        FakeMessage(content=[FakeText(text="done")], stop_reason="end_turn"),
    ]


def _harness_path(ws) -> Path:
    return (
        ws.repo_dir / "extractions" / "tests_test_mod__test_sum_of_squares.py"
    ).resolve()


def test_short_harness_gets_a_sizing_round(tmp_path: Path):
    """The first harness runs in microseconds; the orchestrator times it and
    sends it back with the number; the enlarged harness is committed."""
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    target = _harness_path(ws)
    client = FakeClient()
    client.messages.queue(
        *_write_turns(target, _GOOD_EXTRACTION, "w1"),
        *_write_turns(target, _SIZED_EXTRACTION, "w2"),  # sizing round
        *_extraction_review("approve", "ok"),
    )
    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=_config(min_run_seconds=0.001),
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.success, result.failure_reason
    assert len(result.sizing_conversations) == 1
    assert result.run_seconds is not None and result.run_seconds >= 0.001
    sizing_msg = client.messages.calls[2]["messages"][0]["content"][0]["text"]
    assert "below the 1 ms minimum" in sizing_msg
    assert "time.sleep(0.003)" in target.read_text()
    notes = result.notes_path.read_text()
    assert "run() per call:" in notes and "sizing rounds: 1" in notes
    assert not client.messages.responses


def test_sizing_that_breaks_sanity_is_rolled_back(tmp_path: Path):
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    target = _harness_path(ws)
    client = FakeClient()
    client.messages.queue(
        *_write_turns(target, _GOOD_EXTRACTION, "w1"),
        *_write_turns(target, "def setup(:\n", "w2"),  # syntax error
        *_extraction_review("approve", "ok"),
    )
    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=_config(min_run_seconds=0.001),
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.success  # the passing (if short) harness is kept
    assert target.read_text() == _GOOD_EXTRACTION.lstrip("\n")
    assert result.run_seconds is not None and result.run_seconds < 0.001
    assert "below the minimum" in result.notes_path.read_text()
    assert not client.messages.responses


def test_extraction_prompt_states_the_minimum():
    prompt = extract._build_system_prompt(min_run_seconds=0.002)
    assert "at least 2 ms" in prompt and "2-40 ms" in prompt
    assert "__MIN_RUN_MS__" not in prompt and "__AIM_MS__" not in prompt


# ---------------------------------------------------------------------------
# Lint: [pr] lint_command findings on the harness go back to the worker
# ---------------------------------------------------------------------------

# Check-only stand-in linter: flags files containing BADLINT.
_LINT = (
    f'{sys.executable} -c "import sys; '
    "bad = [p for p in sys.argv[1:] if 'BADLINT' in open(p).read()]; "
    "[print(p + ':1:1: X001 BADLINT found') for p in bad]; "
    'sys.exit(1 if bad else 0)"'
)


def test_harness_lint_findings_get_a_worker_fix_round(tmp_path: Path):
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    target = _harness_path(ws)
    client = FakeClient()
    client.messages.queue(
        *_write_turns(target, "# BADLINT\n" + _GOOD_EXTRACTION, "w1"),
        *_write_turns(target, _GOOD_EXTRACTION, "w2"),  # the lint fix
        *_extraction_review("approve", "ok"),
    )
    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=_config(lint_command=_LINT),
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.success, result.failure_reason
    fix_msg = client.messages.calls[2]["messages"][0]["content"][0]["text"]
    assert "X001 BADLINT found" in fix_msg and "linter reports" in fix_msg
    assert "BADLINT" not in target.read_text()
    assert "Lint (" in result.notes_path.read_text()
    assert "clean" in result.notes_path.read_text()
    assert not client.messages.responses


def test_harness_lint_findings_left_after_the_rounds_are_noted(tmp_path: Path):
    ws = _make_workspace(tmp_path, _DEFAULT_TEST)
    target = _harness_path(ws)
    bad = "# BADLINT\n" + _GOOD_EXTRACTION
    client = FakeClient()
    client.messages.queue(
        *_write_turns(target, bad, "w1"),
        *_write_turns(target, bad, "w2"),  # the fix round doesn't fix it
        *_extraction_review("approve", "ok"),
    )
    result = extract.extract(
        ws=ws,
        nodeid="tests/test_mod.py::test_sum_of_squares",
        config=_config(lint_command=_LINT),
        models=ModelRoles.same(client, "claude-test"),
    )
    assert result.success  # lint never blocks the harness
    notes = result.notes_path.read_text()
    assert "findings remain" in notes and "X001 BADLINT found" in notes
    assert not client.messages.responses
