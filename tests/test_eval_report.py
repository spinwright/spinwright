from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from spinwright.cli import main as cli_main
from spinwright.evals import report as report_mod


def cell(
    pair: str,
    case: str,
    repeat: int = 1,
    *,
    status: str = "ok",
    gain: float | None = 25.0,
    success: bool = True,
    judge: str = "recommend",
    sup=("ollama/glm-5.4", "ollama/glm-5.4"),
    tokens: int = 1_000_000,
    error_kind: str | None = None,
    suite_hash: str = "h1",
    case_hash: str | None = None,
    suite_name: str = "toy-1",
) -> dict:
    it = {
        "improvement_pct": gain,
        "callgrind_pct": gain,
        "walltime_pct": gain,
        "pair_review": "recommend",
        "judge": {"verdict": judge},
        "delegations": 2,
        "supervisor_rounds": 5,
    }
    d = {
        "suite": {
            "name": suite_name,
            "hash": suite_hash,
            "commit": "a" * 40,
            **({"case_hash": case_hash} if case_hash else {}),
        },
        "cell": {
            "id": f"{case}--{pair}--r{repeat}",
            "case": case,
            "pair": pair,
            "supervisor": sup[0],
            "worker": sup[1],
            "judge": "anthropic/claude-opus-5-5",
            "repeat": repeat,
        },
        "status": status,
        "error_kind": error_kind,
        "elapsed_seconds": 600,
    }
    if status == "ok":
        d.update(
            success=success,
            accepted=1 if success else 0,
            best=it if gain is not None else None,
            iterations=[it],
            tokens={
                "supervisor": {
                    "input": tokens,
                    "output": 1000,
                    "cache_read": 0,
                    "cache_create": 0,
                },
                "worker": {
                    "input": tokens // 2,
                    "output": 500,
                    "cache_read": 0,
                    "cache_create": 0,
                },
                "judge": {"input": 9, "output": 9, "cache_read": 0, "cache_create": 0},
            },
            regression={"passed": True, "dropped": 0, "fallback": "none"},
        )
    else:
        d.update(error="Error code: 400 - context length exceeded", stage="loop")
    return d


def test_report_tables_and_csv():
    cells = [
        cell("glm", "a", 1, gain=30.0),
        cell("glm", "a", 2, gain=10.0, success=False, judge="neutral"),
        cell("glm", "b", 1, status="error", error_kind="context_length"),
        cell(
            "ergo",
            "a",
            1,
            gain=50.0,
            judge="not_recommended",
            success=False,
            sup=("ollama/ergo", "ollama/ergo"),
        ),
    ]
    prices = {
        "ollama/glm-5.4": {"input": 1.40, "output": 4.40},
        "ollama/ergo": {"input": 1.10, "output": 3.30},
    }
    md, csv_text = report_mod.report(cells, prices=prices)
    assert "4 cells, 2 pairs × 2 cases" in md
    glm_row = next(line for line in md.splitlines() if line.startswith("| glm |"))
    assert "| 1/3 |" in glm_row  # success
    assert "20.0%" in glm_row  # median gain of the ok cells (30, 10)
    assert "1/1/0" in glm_row  # judge rec/neu/not
    assert "context_length×1" in glm_row
    # cost: glm sup 1M in @1.40 + 1000 out @4.40, wrk 0.5M @1.40 + 500 @4.40
    assert "2.11 $" in glm_row
    # glm (1 success) sorts above ergo (0 successes, judge veto)
    assert md.index("| glm |") < md.index("| ergo |")
    assert "1/2 · 30% · 20% · 1E" not in md  # case a has no errors
    assert "0/1 · – · – · 1E" in md  # glm × b: one errored run
    assert "## Errors" in md and "b--glm--r1" in md

    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 4
    first = rows[0]
    assert first["judge_verdict"] == "recommend"
    assert float(first["cost_usd"]) == pytest.approx(2.1066, abs=1e-3)
    assert rows[2]["status"] == "error" and rows[2]["cost_usd"] == ""


def test_report_refuses_mixed_suite_versions():
    cells = [cell("glm", "a"), cell("glm", "a", 2, suite_hash="h2")]
    with pytest.raises(report_mod.ReportError, match="different versions of a case"):
        report_mod.report(cells)
    md, _ = report_mod.report(cells, allow_mixed=True)
    assert "(h1)" in md and "(h2)" in md


def test_report_refuses_mixed_suites():
    cells = [cell("glm", "a"), cell("glm", "b", suite_name="other-1")]
    with pytest.raises(report_mod.ReportError, match="different suites"):
        report_mod.report(cells)


def test_report_accepts_an_accumulating_suite_with_unchanged_cases():
    # Case "a" ran before case "b" was appended (suite hash h1 -> h2), but its
    # own version is unchanged, so the results are comparable.
    cells = [
        cell("glm", "a", case_hash="ca"),
        cell("glm", "a", 2, suite_hash="h2", case_hash="ca"),
        cell("glm", "b", suite_hash="h2", case_hash="cb"),
    ]
    md, _ = report_mod.report(cells)
    assert "| glm" in md
    cells.append(cell("glm", "a", 3, suite_hash="h3", case_hash="ca2"))
    with pytest.raises(report_mod.ReportError, match="a: ca, ca2"):
        report_mod.report(cells)


def test_cost_needs_prices_for_both_roles():
    c = cell("glm", "a")
    assert report_mod.cell_cost(c, {}) is None
    assert report_mod.cell_cost(c, {"ollama/glm-5.4": {"input": 1, "output": 1}}) == (
        pytest.approx((1_000_000 + 1000 + 500_000 + 500) / 1e6)
    )


def test_report_cli(tmp_path: Path, capsys):
    for i, c in enumerate([cell("glm", "a"), cell("glm", "a", 2, gain=5.0)]):
        d = tmp_path / "results" / f"cell-{i}"
        d.mkdir(parents=True)
        (d / "cell.json").write_text(json.dumps(c))
    out = tmp_path / "out"
    assert (
        cli_main(["eval", "report", str(tmp_path / "results"), "--out", str(out)]) == 0
    )
    assert "| glm |" in capsys.readouterr().out
    assert (out / "report.md").exists() and (out / "cells.csv").exists()
    assert cli_main(["eval", "report", str(tmp_path / "nothing")]) == 2
