"""The analysis battery: one fixed set of analytics, run automatically.

It runs whenever the optimization focus is assigned (attempt start, after
descent; the supervisor's ``refocus``) and whenever new code is tested
(after each delegation that changed the tree). The supervisor gets the same
picture every time without spending tool rounds on it (each round re-sends
the whole conversation). The on-demand profiling tools remain for detail the
battery doesn't cover.

A battery is three subprocess runs in the target venv, each time-budgeted:

1. ``drivers/battery_driver.py`` — ONE cProfile run giving the focus descent
   (formerly up to seven separate call-graph runs), the deep call tree below
   the final focus, and a whole-run table of the hottest functions;
2. ``analysis.line_profile`` — the focus's hottest lines and its source;
3. ``analysis.sampling_profile`` — a pyinstrument call tree (low overhead;
   charges C/NumPy time to the calling Python line).

Candidate snapshots add the gate's wall-time measurement (done by the
caller) and a before/after comparison of the hot-function tables
(``format_changes``). Parts that fail are omitted; if the cProfile run
fails, the snapshot carries only ``error``.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from spinwright.measurement.runner import DriverError, run_driver
from spinwright.profiling import analysis, drivers

if TYPE_CHECKING:
    from spinwright.optimization.optimize import FocusHint

_DRIVER = Path(drivers.__file__).parent / "battery_driver.py"

DESCEND_SHARE = 0.70
MAX_DESCENT = 6
CPROFILE_BUDGET_SECONDS = 0.75  # unprofiled run() time; profiled ~2x
LINE_BUDGET_SECONDS = 0.5
SAMPLING_SECONDS = 1.5
MAX_ITERATIONS = 200
TREE_MAX_NODES = 20
TREE_MAX_CHARS = 2_500
STATS_TOP = 40
TOP_LINES = 8
SOURCE_MAX_CHARS = 3_500
SAMPLING_MAX_CHARS = 2_500
FOCUS_MAX_CHARS = 10_000
CHANGES_TOP = 8


@dataclass
class Snapshot:
    focus: "FocusHint | None" = None
    chain: list[str] = field(default_factory=list)
    stopped_before: str | None = None
    focus_is_run: bool = False
    tree_text: str | None = None
    # Whole-run hottest functions, per run() call: key, short, label,
    # calls_per_run, self_ms, cum_ms, pct (of run()).
    stats: list[dict] = field(default_factory=list)
    run_ms: float | None = None  # cProfile'd ms per run() call
    lines: dict | None = None  # line_profile payload (with source)
    sampling_text: str | None = None
    error: str | None = None

    @property
    def source(self) -> str | None:
        return (self.lines or {}).get("function_source")

    @property
    def source_location(self) -> str | None:
        if not self.source:
            return None
        return f"{self.lines['file']}:{self.lines['first_line']}"


def location(focus: "FocusHint") -> str:
    """The ``file:line:funcname`` key cProfile uses for ``focus`` (also the
    loop's explored key)."""
    return f"{focus.filename}:{focus.lineno}:{focus.funcname}"


def snapshot(
    venv_python: Path,
    extraction_path: Path,
    target: str,
    *,
    cwd: Path,
    descend: bool = True,
    avoid: Collection[str] = (),
    sampling: bool = True,
) -> Snapshot:
    """Run the battery with ``target`` (a ``file:line:funcname`` location, a
    dotted qualname, or "" for run()) as the starting focus."""
    from spinwright.optimization.optimize import FocusHint  # import cycle

    try:
        payload = run_driver(
            venv_python,
            _DRIVER,
            [
                str(extraction_path),
                target,
                "1" if descend else "0",
                json.dumps(sorted(avoid)),
                str(CPROFILE_BUDGET_SECONDS),
                str(MAX_ITERATIONS),
                str(TREE_MAX_NODES),
                str(TREE_MAX_CHARS),
                str(STATS_TOP),
                str(DESCEND_SHARE),
                str(MAX_DESCENT),
            ],
            cwd=cwd,
            timeout_seconds=180.0,
        )
    except DriverError as e:
        return Snapshot(error=(e.stderr or e.stdout or str(e))[-1500:])
    except Exception as e:  # timeout etc.
        return Snapshot(error=str(e))
    if "error" in payload:
        return Snapshot(error=payload["error"])

    f = payload["focus"]
    focus = FocusHint(
        funcname=f["name"],
        filename=f["file"],
        lineno=f["line"],
        qualname=f.get("qualname"),
        cumtime_seconds=f["cum_ms"] / 1e3,
        explored_key=f"{f['file']}:{f['line']}:{f['name']}",
    )
    snap = Snapshot(
        focus=focus,
        chain=payload["chain"],
        stopped_before=payload.get("stopped_before"),
        focus_is_run=payload.get("focus_is_run", False),
        tree_text=payload.get("tree"),
        stats=payload.get("stats", []),
        run_ms=payload.get("run_ms"),
    )
    if not snap.focus_is_run and f["file"] != "~":
        lp = analysis.line_profile(
            venv_python,
            extraction_path,
            location(focus),
            cwd=cwd,
            iterations=MAX_ITERATIONS,
            max_lines=TOP_LINES,
            source_chars=SOURCE_MAX_CHARS,
            budget_seconds=LINE_BUDGET_SECONDS,
        )
        if "error" not in lp:
            snap.lines = lp
            if lp.get("qualname"):
                from dataclasses import replace

                snap.focus = replace(focus, qualname=lp["qualname"])
    if sampling:
        sp = analysis.sampling_profile(
            venv_python,
            extraction_path,
            cwd=cwd,
            seconds=SAMPLING_SECONDS,
            max_chars=SAMPLING_MAX_CHARS,
        )
        if "error" not in sp and sp.get("tree"):
            snap.sampling_text = sp["tree"]
    return snap


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def format_focus(s: Snapshot) -> str | None:
    """The focus battery as text: descent, call tree, hottest lines, source,
    sampling profile (the last is dropped first when over the cap)."""
    if s.error or s.focus is None:
        return None
    sections = []
    if len(s.chain) > 1:
        sections.append(
            "Focus descended (one in-repo callee dominated each step): "
            + " → ".join(s.chain)
            + ". The analysis below is for the final function."
        )
    if s.stopped_before is not None:
        sections.append(
            f"The descent stopped before {s.stopped_before}, which an earlier "
            "iteration of this run already worked on (it still dominates the "
            "time). Look for the remaining hot spots in the tree below, beyond "
            "what was already changed there."
        )
    sections += profile_sections(s, label=s.focus.funcname, source=True)
    return _cap("\n\n".join(sections), FOCUS_MAX_CHARS)


def profile_sections(s: Snapshot, *, label: str, source: bool) -> list[str]:
    out = []
    if s.tree_text:
        out.append(s.tree_text)
    if s.lines and s.lines.get("lines"):
        out.append(_format_lines(s.lines, label=label))
    if source and s.lines and s.lines.get("function_source"):
        out.append(_format_source(s.lines))
    if s.sampling_text:
        out.append(
            "Sampling profile of run() (pyinstrument; wall time, C/NumPy time "
            "charged to the calling line):\n" + s.sampling_text.rstrip()
        )
    return out


def format_changes(
    before: list[dict], after: list[dict], *, top: int = CHANGES_TOP
) -> str | None:
    """The hot functions whose time per run() call moved most, before → after
    (cProfile ms per call, so comparable across runs of different length)."""
    b = {r["key"]: r for r in before}
    a = {r["key"]: r for r in after}
    rows = []
    for key in b.keys() | a.keys():
        rb, ra = b.get(key), a.get(key)
        cb = rb["cum_ms"] if rb else None
        ca = ra["cum_ms"] if ra else None
        delta = (ca or 0.0) - (cb or 0.0)
        rows.append((abs(delta), key, rb, ra, cb, ca))
    rows.sort(key=lambda r: r[0], reverse=True)
    lines = []
    for _, key, rb, ra, cb, ca in rows[:top]:
        name = (ra or rb)["short"]
        if cb is None:
            lines.append(f"- {name}: new, {ca:.3f} ms/run ({ra['pct']:.0f}% of run)")
        elif ca is None:
            lines.append(
                f"- {name}: {cb:.3f} ms/run → gone from the top {STATS_TOP} "
                "(removed or now negligible)"
            )
        else:
            pct = (ca - cb) / cb * 100 if cb else 0.0
            lines.append(
                f"- {name}: {cb:.3f} → {ca:.3f} ms/run ({pct:+.0f}%); "
                f"calls/run {rb['calls_per_run']:g} → {ra['calls_per_run']:g}"
            )
    if not lines:
        return None
    return (
        "Hot-function changes vs the attempt's baseline (cProfile, cumulative "
        "ms per run() call, largest moves first):\n" + "\n".join(lines)
    )


def _format_lines(lp: dict, *, label: str) -> str:
    out = [
        f"Hottest lines of {label} ({lp['file']}:{lp['first_line']}, over "
        f"{lp['iterations']} run() calls; % of the function's time):"
    ]
    for ln in lp["lines"]:
        out.append(
            f"- L{ln['line']} {ln['percent']:5.1f}%  hits={ln['hits']:,}  "
            f"`{ln['source'].strip()}`"
        )
    return "\n".join(out)


def _format_source(lp: dict) -> str:
    note = " (truncated)" if lp.get("source_truncated") else ""
    return (
        f"Source of {lp['qualname']} ({lp['file']}:{lp['first_line']}){note}:\n"
        f"```python\n{lp['function_source'].rstrip()}\n```"
    )


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... (truncated)"
