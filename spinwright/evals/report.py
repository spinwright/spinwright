"""Aggregate eval ``cell.json`` files into a markdown report and a CSV.

Scoring (per cell):
- **success**: a patch survived the gate and the regression check, and the
  judge didn't call it ``not_recommended``;
- **gain**: the best measured primary-metric improvement of any attempt
  (Callgrind instructions on Linux), whether or not it cleared the gate;
- **errors**: cells with ``status = "error"`` count toward the error rate
  (by ``error_kind``) and are excluded from gain and token statistics.

Cost uses an optional prices file (USD per 1M tokens per model spec):

    [models."ollama/glm-5.4"]
    input = 1.40
    output = 4.40
    cache_read = 0.14   # optional; defaults to the input price
"""

from __future__ import annotations

import csv
import io
import json
import statistics
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from .cell import CELL_FILE

VERDICTS = ("recommend", "neutral", "not_recommended")


class ReportError(ValueError):
    pass


def find_cells(paths: Iterable[str | Path]) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p).expanduser()
        if p.is_file() and p.name == CELL_FILE:
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(p.rglob(CELL_FILE)))
    return out


def load_cells(paths: Iterable[str | Path]) -> list[dict]:
    cells = []
    for f in find_cells(paths):
        try:
            cells.append(json.loads(f.read_text()))
        except (OSError, json.JSONDecodeError) as e:
            raise ReportError(f"{f}: {e}") from e
    return cells


def load_prices(path: str | Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    raw = tomllib.loads(Path(path).expanduser().read_text())
    return raw.get("models", {})


def cell_cost(cell: dict, prices: dict[str, dict]) -> float | None:
    """USD for the pair's tokens (the judge is excluded), or None if a
    model in the pair has no price."""
    spec = cell["cell"]
    total = 0.0
    for role in ("supervisor", "worker"):
        price = prices.get(spec[role])
        t = (cell.get("tokens") or {}).get(role)
        if t is None:
            return None
        if price is None:
            return None
        pin = float(price["input"])
        pout = float(price["output"])
        pcache = float(price.get("cache_read", pin))
        total += (
            (t["input"] + t["cache_create"]) * pin
            + t["cache_read"] * pcache
            + t["output"] * pout
        ) / 1e6
    return total


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _fmt(x: float | None, spec: str = ".1f", suffix: str = "") -> str:
    return "–" if x is None else f"{x:{spec}}{suffix}"


def _role_tokens(cell: dict, role: str) -> int | None:
    t = (cell.get("tokens") or {}).get(role)
    return None if t is None else t["input"] + t["output"] + t["cache_read"]


def _judge_verdicts(cell: dict) -> list[str]:
    return [
        (it.get("judge") or {}).get("verdict")
        for it in cell.get("iterations", [])
        if it.get("judge")
    ]


def _gain(cell: dict) -> float | None:
    best = cell.get("best") or {}
    return best.get("improvement_pct")


def _check_comparable(cells: list[dict]) -> None:
    """Cells must come from one suite, and each case from one version of it.
    A case's version is its ``case_hash`` (older cells: the suite hash), so
    an accumulating suite's results stay comparable as cases are appended."""
    names = sorted({c["suite"]["name"] for c in cells})
    if len(names) > 1:
        raise ReportError(
            f"cells come from different suites ({', '.join(names)}); "
            "pass --allow-mixed to report them together"
        )
    versions: dict[str, set[str]] = defaultdict(set)
    for c in cells:
        s = c["suite"]
        versions[c["cell"]["case"]].add(s.get("case_hash") or s["hash"])
    mixed = {case: v for case, v in versions.items() if len(v) > 1}
    if mixed:
        listed = "; ".join(
            f"{k}: {', '.join(sorted(v))}" for k, v in sorted(mixed.items())
        )
        raise ReportError(
            f"cells come from different versions of a case ({listed}); "
            "pass --allow-mixed to report them together"
        )


def report(
    cells: list[dict],
    *,
    prices: dict[str, dict] | None = None,
    allow_mixed: bool = False,
) -> tuple[str, str]:
    """(markdown, csv) for ``cells``."""
    if not cells:
        raise ReportError("no cell.json files found")
    prices = prices or {}
    suites = {(c["suite"]["name"], c["suite"]["hash"]) for c in cells}
    if not allow_mixed:
        _check_comparable(cells)
    by_pair: dict[str, list[dict]] = defaultdict(list)
    pair_specs: dict[str, tuple[str, str]] = {}
    cases: list[str] = []
    for c in cells:
        spec = c["cell"]
        by_pair[spec["pair"]].append(c)
        pair_specs[spec["pair"]] = (spec["supervisor"], spec["worker"])
        if spec["case"] not in cases:
            cases.append(spec["case"])
    judges = sorted({c["cell"]["judge"] for c in cells})

    md = io.StringIO()
    suite_label = ", ".join(f"`{n}` ({h})" for n, h in sorted(suites))
    md.write("# spinwright model-pair eval\n\n")
    md.write(
        f"Suite {suite_label}; judge {', '.join(f'`{j}`' for j in judges)}; "
        f"{len(cells)} cells, {len(by_pair)} pairs × {len(cases)} cases.\n\n"
    )

    md.write("## By pair\n\n")
    md.write(
        "| pair | supervisor | worker | cells | success | accepted | "
        "gain median | gain best | judge rec/neu/not | errors | "
        "sup tokens (med) | wrk tokens (med) | minutes (med) | cost (med) |\n"
    )
    md.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for pair in sorted(by_pair, key=lambda p: _sort_key(by_pair[p])):
        cs = by_pair[pair]
        ok = [c for c in cs if c.get("status") == "ok"]
        gains = [g for g in (_gain(c) for c in ok) if g is not None]
        verdicts = Counter(v for c in ok for v in _judge_verdicts(c))
        errors = Counter(
            c.get("error_kind") or "other" for c in cs if c.get("status") != "ok"
        )
        sup = [t for t in (_role_tokens(c, "supervisor") for c in ok) if t is not None]
        wrk = [t for t in (_role_tokens(c, "worker") for c in ok) if t is not None]
        mins = [c["elapsed_seconds"] / 60 for c in cs if c.get("elapsed_seconds")]
        costs = [x for x in (cell_cost(c, prices) for c in ok) if x is not None]
        sv, wk = pair_specs[pair]
        md.write(
            f"| {pair} | `{sv}` | `{wk}` | {len(cs)} | "
            f"{sum(1 for c in ok if c.get('success'))}/{len(cs)} | "
            f"{sum(1 for c in ok if c.get('accepted'))}/{len(cs)} | "
            f"{_fmt(_median(gains), '.1f', '%')} | "
            f"{_fmt(max(gains) if gains else None, '.1f', '%')} | "
            f"{verdicts['recommend']}/{verdicts['neutral']}/{verdicts['not_recommended']} | "
            f"{_fmt_errors(errors)} | "
            f"{_fmt(_median(sup), ',.0f')} | {_fmt(_median(wrk), ',.0f')} | "
            f"{_fmt(_median(mins), '.1f')} | {_fmt(_median(costs), '.2f', ' $') if costs else '–'} |\n"
        )

    md.write("\n## Pair × case\n\n")
    md.write(
        "Each cell: successes/runs · best gain · median gain (primary metric; "
        "`E` = errored runs).\n\n"
    )
    md.write("| pair | " + " | ".join(cases) + " |\n")
    md.write("|---|" + "---|" * len(cases) + "\n")
    for pair in sorted(by_pair, key=lambda p: _sort_key(by_pair[p])):
        row = []
        for case in cases:
            cs = [c for c in by_pair[pair] if c["cell"]["case"] == case]
            if not cs:
                row.append("")
                continue
            ok = [c for c in cs if c.get("status") == "ok"]
            gains = [g for g in (_gain(c) for c in ok) if g is not None]
            err = len(cs) - len(ok)
            row.append(
                f"{sum(1 for c in ok if c.get('success'))}/{len(cs)} · "
                f"{_fmt(max(gains) if gains else None, '.0f', '%')} · "
                f"{_fmt(_median(gains), '.0f', '%')}" + (f" · {err}E" if err else "")
            )
        md.write(f"| {pair} | " + " | ".join(row) + " |\n")

    failed = [c for c in cells if c.get("status") != "ok"]
    if failed:
        md.write("\n## Errors\n\n")
        for c in failed:
            first = (c.get("error") or "").strip().splitlines()[:1]
            md.write(
                f"- `{c['cell']['id']}` ({c.get('error_kind') or 'other'}, stage "
                f"{c.get('stage')}): {first[0][:200] if first else ''}\n"
            )

    return md.getvalue(), _csv(cells, prices)


def _sort_key(cs: list[dict]) -> tuple:
    succ = sum(1 for c in cs if c.get("success"))
    gains = [
        g for g in (_gain(c) for c in cs if c.get("status") == "ok") if g is not None
    ]
    return (-succ / len(cs), -(_median(gains) or -1e9))


def _fmt_errors(errors: Counter) -> str:
    if not errors:
        return "0"
    return ", ".join(f"{k}×{n}" for k, n in errors.most_common())


_CSV_COLUMNS = (
    "id", "case", "pair", "supervisor", "worker", "judge", "repeat", "status",
    "error_kind", "stop_reason", "success", "accepted", "gain_pct", "callgrind_pct",
    "walltime_pct", "pair_review", "judge_verdict", "regression_passed",
    "delegations", "supervisor_rounds", "sup_input", "sup_output", "sup_cache_read",
    "wrk_input", "wrk_output", "wrk_cache_read", "judge_input", "judge_output",
    "cost_usd", "elapsed_s", "suite", "suite_hash", "spinwright_sha",
)  # fmt: skip


def _csv(cells: list[dict], prices: dict[str, dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=_CSV_COLUMNS)
    w.writeheader()
    for c in cells:
        spec = c["cell"]
        best = c.get("best") or {}
        tok = c.get("tokens") or {}
        reg = c.get("regression") or {}
        cost = cell_cost(c, prices) if c.get("status") == "ok" else None
        w.writerow(
            {
                "id": spec["id"],
                "case": spec["case"],
                "pair": spec["pair"],
                "supervisor": spec["supervisor"],
                "worker": spec["worker"],
                "judge": spec["judge"],
                "repeat": spec["repeat"],
                "status": c.get("status"),
                "error_kind": c.get("error_kind") or "",
                "stop_reason": c.get("stop_reason") or "",
                "success": c.get("success", False),
                "accepted": c.get("accepted", 0),
                "gain_pct": best.get("improvement_pct"),
                "callgrind_pct": best.get("callgrind_pct"),
                "walltime_pct": best.get("walltime_pct"),
                "pair_review": best.get("pair_review") or "",
                "judge_verdict": (best.get("judge") or {}).get("verdict", ""),
                "regression_passed": reg.get("passed", ""),
                "delegations": best.get("delegations"),
                "supervisor_rounds": best.get("supervisor_rounds"),
                "sup_input": (tok.get("supervisor") or {}).get("input"),
                "sup_output": (tok.get("supervisor") or {}).get("output"),
                "sup_cache_read": (tok.get("supervisor") or {}).get("cache_read"),
                "wrk_input": (tok.get("worker") or {}).get("input"),
                "wrk_output": (tok.get("worker") or {}).get("output"),
                "wrk_cache_read": (tok.get("worker") or {}).get("cache_read"),
                "judge_input": (tok.get("judge") or {}).get("input"),
                "judge_output": (tok.get("judge") or {}).get("output"),
                "cost_usd": None if cost is None else round(cost, 4),
                "elapsed_s": c.get("elapsed_seconds"),
                "suite": c["suite"]["name"],
                "suite_hash": c["suite"]["hash"],
                "spinwright_sha": (c.get("spinwright") or {}).get("git_sha") or "",
            }
        )
    return buf.getvalue()
