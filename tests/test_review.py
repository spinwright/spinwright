"""Supervisor reviews (the patch review gates; the harness review is
advisory) and model-role resolution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

from spinwright import config as cfg_mod
from spinwright.cli._models import resolve_specs
from spinwright.llm import factory
from spinwright.llm.factory import ModelRoles, make_roles
from spinwright.measurement.types import WalltimeResult
from spinwright.optimization import review
from tests.agent_script import review_turns, text_turn, tool_turn
from tests.test_dispatch import FakeProvider

PY = Path(sys.executable)


def _wt(median: float, peak: int | None) -> WalltimeResult:
    return WalltimeResult(
        best_seconds=median,
        median_seconds=median,
        stddev_seconds=0.0,
        iterations_per_repeat=10,
        repeats=3,
        peak_memory_bytes=peak,
    )


def _review(client: FakeProvider, *, gating: bool = False) -> review.PatchReview:
    return review.review_patch(
        models=ModelRoles.same(client, "claude-test"),
        diff="diff --git a/x.py b/x.py\n+fast = True\n",
        baseline_wt=_wt(2e-6, 1000),
        candidate_wt=_wt(1e-6, 3000),
        baseline_cg=None,
        candidate_cg=None,
        gate_metric="walltime_median",
        threshold=0.2,
        accepted=True,
        gating=gating,
        focus_label="pkg.mod.slow",
        agent_summary="Vectorized the loop.",
        venv_python=PY,
        max_turns=4,
    )


def test_review_patch_captures_submit_review():
    client = FakeProvider()
    client.messages.queue(*review_turns("not_recommended", "Too complex."))
    rv = _review(client)
    assert rv.verdict == "not_recommended"
    assert rv.summary == "Too complex."
    assert rv.complexity and rv.memory and rv.performance
    # The reviewer saw the measurements, including peak memory and the diff.
    msg = str(client.messages.calls[0]["messages"][0])
    assert "peak memory" in msg and "+200.0%" in msg
    assert "+fast = True" in msg
    assert "Vectorized the loop." in msg


def test_review_prompt_says_whether_the_verdict_gates():
    for gating, expected, absent in (
        (True, "part of the gate", "advisory"),
        (False, "advisory", "part of the gate"),
    ):
        client = FakeProvider()
        client.messages.queue(*review_turns("neutral"))
        _review(client, gating=gating)
        system = str(client.messages.calls[0]["system"])
        assert expected in system and absent not in system
        assert "Measurement gate: passed" in str(client.messages.calls[0]["messages"])


def test_review_patch_without_submit_falls_back_to_text():
    client = FakeProvider()
    client.messages.queue(text_turn("Looks fine to me."), text_turn("Still fine."))
    rv = _review(client)
    assert rv.verdict == "unknown"
    assert rv.summary == "Still fine."
    # Asked once to call submit_review before giving up.
    assert "without calling `submit_review`" in str(
        client.messages.calls[1]["messages"]
    )


def test_review_that_forgets_to_submit_is_asked_once_more():
    client = FakeProvider()
    client.messages.queue(text_turn("Looks fine."), *review_turns("recommend"))
    assert _review(client).verdict == "recommend"


def test_review_patch_errors_are_recorded_not_raised():
    class Boom:
        name = "boom"

        def create_message(self, **kwargs):
            raise RuntimeError("provider down")

    rv = _review(Boom())
    assert rv.verdict == "error"
    assert "provider down" in (rv.error or "")


def test_review_extraction_captures_verdict():
    client = FakeProvider()
    client.messages.queue(
        tool_turn(
            "submit_extraction_review",
            {"verdict": "revise", "feedback": "Seed the RNG."},
            tool_id="x1",
        ),
        text_turn("done"),
    )
    rv = review.review_extraction(
        models=ModelRoles.same(client, "claude-test"),
        nodeid="tests/test_a.py::test_b",
        test_source="def test_b(): assert f() == 1",
        harness_source="def setup(): return {}",
        venv_python=PY,
        max_turns=4,
    )
    assert rv.verdict == "revise"
    assert rv.feedback == "Seed the RNG."


# ---------------------------------------------------------------------------
# Model roles
# ---------------------------------------------------------------------------


def _ns(**kw) -> argparse.Namespace:
    base = {"model": None, "supervisor_model": None, "worker_model": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_resolve_specs_precedence():
    cfg = cfg_mod.from_dict({"models": {"supervisor": "cfg/sup", "worker": "cfg/wrk"}})
    assert resolve_specs(_ns(), cfg) == ("cfg/sup", "cfg/wrk")
    assert resolve_specs(_ns(model="both/m"), cfg) == ("both/m", "both/m")
    assert resolve_specs(_ns(model="both/m", worker_model="flag/wrk"), cfg) == (
        "both/m",
        "flag/wrk",
    )
    assert resolve_specs(_ns(), cfg_mod.default()) == (
        cfg_mod.DEFAULT_SUPERVISOR_MODEL,
        cfg_mod.DEFAULT_WORKER_MODEL,
    )


def test_make_roles_builds_each_provider_and_shares_identical_specs():
    calls = []

    def fake_factory(spec):
        calls.append(spec)
        return object(), spec.split("/", 1)[1]

    roles = make_roles("anthropic/a", "ollama/b", factory=fake_factory)
    assert roles.specs == ("anthropic/a", "ollama/b")
    assert (roles.supervisor.model_id, roles.worker.model_id) == ("a", "b")
    assert calls == ["anthropic/a", "ollama/b"]
    same = make_roles("anthropic/a", "anthropic/a", factory=fake_factory)
    assert same.supervisor.provider is same.worker.provider


def test_make_roles_fails_if_worker_key_missing(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(factory.MissingAPIKeyError, match="OPENROUTER_API_KEY"):
        make_roles("anthropic/claude-x", "openrouter/openai/gpt-5-mini")


def test_review_reports_the_measurement_gate_separately_from_acceptance():
    client = FakeProvider()
    client.messages.queue(*review_turns("recommend"))
    review.review_patch(
        models=ModelRoles.same(client, "claude-test"),
        diff="diff --git a/x.py b/x.py\n+fast = True\n",
        baseline_wt=_wt(2e-6, 1000),
        candidate_wt=_wt(1e-6, 1000),
        baseline_cg=None,
        candidate_cg=None,
        gate_metric="walltime_median",
        threshold=0.2,
        accepted=False,
        focus_label=None,
        agent_summary="",
        venv_python=PY,
        max_turns=4,
        measurement_passed=True,
        outcome_note="Outcome: rejected by the pair's reviewer.",
    )
    msg = str(client.messages.calls[0]["messages"][0])
    assert "Measurement gate: passed" in msg
    assert "Outcome: rejected by the pair's reviewer." in msg
