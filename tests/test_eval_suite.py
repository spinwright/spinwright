from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from spinwright.cli import main as cli_main
from spinwright.evals import suite as suite_mod
from spinwright.evals.cell import classify_error
from spinwright.evals.freeze import case_id
from spinwright.evals.suite import SuiteError

SHA = "a" * 40


def make_suite(tmp_path: Path, *, extra: str = "", cases: str | None = None) -> Path:
    d = tmp_path / "suite"
    (d / "harnesses").mkdir(parents=True, exist_ok=True)
    (d / "harnesses" / "h1.py").write_text("def setup(): pass\n")
    (d / "harnesses" / "h1.NOTES.md").write_text("notes\n")
    (d / "harnesses" / "h2.py").write_text("def setup(): pass\n")
    if cases is None:
        cases = """
            [[case]]
            id = "one"
            nodeid = "tests/test_a.py::test_one"
            harness = "harnesses/h1.py"
            regression = ["tests/test_a.py"]

            [[case]]
            id = "two"
            nodeid = "tests/test_a.py::test_two"
            harness = "harnesses/h2.py"
        """
    (d / "suite.toml").write_text(
        textwrap.dedent(
            f"""
            name = "toy-1"
            repo = "https://example.com/toy.git"
            commit = "{SHA}"
            python = "3.14"
            requirements = ["requirements.txt"]
            {extra}

            [config]
            budget = {{ max_patches_proposed = 1 }}
            """
        )
        + textwrap.dedent(cases)
    )
    return d


def make_roster(tmp_path: Path, body: str | None = None) -> Path:
    p = tmp_path / "pairs.toml"
    p.write_text(
        textwrap.dedent(
            body
            or """
            judge = "anthropic/claude-opus-5-5"

            [[pair]]
            name = "glm"
            supervisor = "ollama/glm-5.4"
            worker = "ollama/glm-5.4"

            [[pair]]
            name = "glm+minimax"
            supervisor = "ollama/glm-5.4"
            worker = "ollama/minimax-m3.1-flash"
            """
        )
    )
    return p


def test_load_suite(tmp_path: Path):
    s = suite_mod.load(make_suite(tmp_path))
    assert s.name == "toy-1" and s.commit == SHA
    assert [c.id for c in s.cases] == ["one", "two"]
    assert s.case("one").regression == ("tests/test_a.py",)
    assert s.requirements == ("requirements.txt",)
    assert s.spinwright_config().budget.max_patches_proposed == 1
    assert len(s.hash) == 16


def test_suite_hash_tracks_harnesses_and_notes(tmp_path: Path):
    d = make_suite(tmp_path)
    h0 = suite_mod.load(d).hash
    assert suite_mod.load(d).hash == h0  # stable
    (d / "harnesses" / "h1.NOTES.md").write_text("changed\n")
    h1 = suite_mod.load(d).hash
    assert h1 != h0
    (d / "harnesses" / "h2.py").write_text("def setup(): return 1\n")
    assert suite_mod.load(d).hash != h1


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"extra": "bogus = 1"}, "unknown keys"),
        ({"cases": ""}, r"no \[\[case\]\]"),
        (
            {
                "cases": '[[case]]\nid = "x"\nnodeid = "n"\nharness = "harnesses/nope.py"\n'
            },
            "missing",
        ),
        (
            {
                "cases": '[[case]]\nid = "x"\nnodeid = "n"\nharness = "harnesses/h1.py"\n'
                '[[case]]\nid = "x"\nnodeid = "m"\nharness = "harnesses/h2.py"\n'
            },
            "duplicate case id",
        ),
        (
            {
                "cases": '[[case]]\nid = "x y"\nnodeid = "n"\nharness = "harnesses/h1.py"\n'
            },
            "invalid characters",
        ),
    ],
)
def test_suite_validation_is_strict(tmp_path: Path, kwargs, message):
    with pytest.raises(SuiteError, match=message):
        suite_mod.load(make_suite(tmp_path, **kwargs))


def test_suite_requires_full_sha_and_valid_config(tmp_path: Path):
    d = make_suite(tmp_path)
    text = (d / "suite.toml").read_text()
    (d / "suite.toml").write_text(text.replace(SHA, "abc123"))
    with pytest.raises(SuiteError, match="full 40-hex"):
        suite_mod.load(d)
    (d / "suite.toml").write_text(
        text.replace("max_patches_proposed = 1", "no_such_budget = 1")
    )
    with pytest.raises(SuiteError, match="bad \\[config\\]"):
        suite_mod.load(d)


def test_roster_and_matrix(tmp_path: Path):
    s = suite_mod.load(make_suite(tmp_path))
    r = suite_mod.load_roster(make_roster(tmp_path))
    assert r.models() == [
        "anthropic/claude-opus-5-5",
        "ollama/glm-5.4",
        "ollama/minimax-m3.1-flash",
    ]
    cells = suite_mod.matrix(s, r, repeats=2)
    assert len(cells) == 2 * 2 * 2
    assert cells[0].id == "one--glm--r1"
    assert {c.judge for c in cells} == {"anthropic/claude-opus-5-5"}
    only = suite_mod.matrix(s, r, cases=["two"], pairs=["glm"])
    assert [c.id for c in only] == ["two--glm--r1"]
    dropped = suite_mod.matrix(s, r, exclude_models={"ollama/minimax-m3.1-flash"})
    assert {c.pair for c in dropped} == {"glm"}
    with pytest.raises(SuiteError, match="no case"):
        suite_mod.matrix(s, r, cases=["nope"])


def test_roster_rejects_judge_in_a_pair(tmp_path: Path):
    p = make_roster(
        tmp_path,
        """
        judge = "ollama/glm-5.4"
        [[pair]]
        name = "glm"
        supervisor = "ollama/glm-5.4"
        worker = "ollama/beam"
        """,
    )
    with pytest.raises(SuiteError, match="judge"):
        suite_mod.load_roster(p)


def test_matrix_cli_drops_preflight_failures(tmp_path: Path, capsys):
    d = make_suite(tmp_path)
    roster = make_roster(tmp_path)
    pf = tmp_path / "preflight.json"
    pf.write_text(
        json.dumps(
            [
                {"model": "anthropic/claude-opus-5-5", "ok": True},
                {"model": "ollama/glm-5.4", "ok": True},
                {"model": "ollama/minimax-m3.1-flash", "ok": False},
            ]
        )
    )
    rc = cli_main(
        [
            "eval",
            "matrix",
            "--suite",
            str(d),
            "--pairs",
            str(roster),
            "--preflight",
            str(pf),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert {c["pair"] for c in out["include"]} == {"glm"}
    assert len(out["include"]) == 2
    rc = cli_main(
        [
            "eval",
            "matrix",
            "--suite",
            str(d),
            "--pairs",
            str(roster),
            "--max-cells",
            "1",
        ]
    )
    assert rc == 2


def test_classify_error():
    assert classify_error("Error code: 400 - maximum context length exceeded") == (
        "context_length"
    )
    assert classify_error("HTTP 429 Too Many Requests") == "rate_limit"
    assert classify_error("model 'glm-9' not found") == "model_not_found"
    assert classify_error("Request timed out") == "timeout"
    assert classify_error("MissingAPIKeyError: OLLAMA_API_KEY") == "auth"
    assert classify_error("KeyError: 'x'") == "other"
    assert classify_error("502 Bad Gateway") == "provider"


def test_case_id():
    assert case_id(
        "static_frame/test/unit/test_pivot.py::TestUnit::test_pivot_core_b"
    ) == ("pivot_core_b")
    assert case_id("t.py::test_x[1-2]") == "x"


def test_preflight_checks_tool_calling():
    from tests.agent_script import text_turn, tool_turn
    from tests.test_optimize import FakeClient
    from spinwright.evals import preflight as pf_mod

    good = FakeClient()
    good.messages.queue(
        tool_turn("record_answer", {"answer": 5}, tool_id="t1"), text_turn("done")
    )
    silent = FakeClient()
    silent.messages.queue(text_turn("5"))
    clients = {"ollama/good": good, "ollama/silent": silent}

    def factory(spec):
        if spec not in clients:
            raise RuntimeError(f"model {spec!r} not found")
        return clients[spec], "m"

    res = {
        r.model: r
        for r in pf_mod.preflight(
            list(clients) + ["ollama/x"], provider_factory=factory
        )
    }
    assert res["ollama/good"].ok
    assert (
        not res["ollama/silent"].ok
        and res["ollama/silent"].error_kind == "no_tool_call"
    )
    assert not res["ollama/x"].ok and res["ollama/x"].error_kind == "model_not_found"
