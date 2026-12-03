"""Orchestrator-computed analysis of the optimization focus.

``analyze_focus`` builds a short text brief for the supervisor's first
message, so it can skip several opening analysis rounds (each round re-sends
the whole conversation). The brief contains:

* the **descent chain**: ranking by cumulative time tends to pick thin
  wrappers (e.g. ``to_frame`` spending 88% of its time in
  ``_prepare_items``). While one in-repo callee accounts for at least
  ``DESCEND_SHARE`` of the current function's time, the focus moves to that
  callee, up to ``MAX_DESCENT`` levels;
* the deep **call tree** below the final focus (``analysis.call_tree``,
  falling back to its direct callers / callees);
* its **hottest lines** (line_profiler);
* its **source**.

The supervisor's ``refocus`` tool reuses it (without descent) for a target it
picks itself. Any part that fails is omitted; if the call graph fails the
analysis has no text and no focus.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from spinwright.profiling import analysis

if TYPE_CHECKING:
    from spinwright.optimization.optimize import FocusHint

BRIEF_MAX_CHARS = 8_000
SOURCE_MAX_CHARS = 4_000
DESCEND_SHARE = 0.70
MAX_DESCENT = 6
TREE_MAX_NODES = 20
TREE_MAX_CHARS = 2_500
_TOP_EDGES = 5
_TOP_LINES = 8
_GRAPH_LIMIT = 10  # fetch more than we print, so in-repo callees aren't cut


@dataclass
class FocusAnalysis:
    text: str | None
    focus: "FocusHint | None"  # final focus (after any descent), exact qualname
    # Labels from the picked focus to the final one, e.g.
    # ["to_frame", "_prepare_items (88% of its caller's time)"].
    chain: list[str] = field(default_factory=list)
    # The final focus's source (≤ SOURCE_MAX_CHARS) and where it lives, so
    # worker delegations can carry it instead of the worker re-reading it.
    source: str | None = None
    source_location: str | None = None  # "path:first_line"


def location(focus: "FocusHint") -> str:
    """The ``file:line:funcname`` key cProfile uses for ``focus`` (also the
    loop's explored key)."""
    return f"{focus.filename}:{focus.lineno}:{focus.funcname}"


def analyze_focus(
    venv_python: Path,
    extraction_path: Path,
    target: str,
    *,
    cwd: Path,
    descend: bool = True,
    avoid: Collection[str] = (),
) -> FocusAnalysis:
    """Analyze ``target`` (a ``file:line:funcname`` location or a dotted
    qualname), descending into a dominant in-repo callee when ``descend``.
    The descent stops before any callee whose location is in ``avoid``
    (functions earlier loop iterations already worked on), so a new
    iteration doesn't land on the same function again."""
    graph = analysis.call_graph(
        venv_python, extraction_path, target, cwd=cwd, limit=_GRAPH_LIMIT
    )
    if "error" in graph:
        return FocusAnalysis(text=None, focus=None)
    chain = [_short_name(graph)]
    stopped_before: str | None = None
    for _ in range(MAX_DESCENT if descend else 0):
        callee = _dominant_in_repo_callee(graph)
        if callee is None:
            break
        if callee["location"] in avoid:
            stopped_before = callee["function"]
            break
        sub = analysis.call_graph(
            venv_python,
            extraction_path,
            callee["location"],
            cwd=cwd,
            limit=_GRAPH_LIMIT,
        )
        if "error" in sub:
            break
        share = callee["cumtime"] / graph["cumtime"]
        chain.append(f"{_short_name(sub)} ({share:.0%} of its caller's time)")
        graph = sub

    focus = _focus_from_graph(graph)
    lines = analysis.line_profile(
        venv_python,
        extraction_path,
        location(focus),
        cwd=cwd,
        max_lines=_TOP_LINES,
        source_chars=SOURCE_MAX_CHARS,
    )
    if "error" not in lines and lines.get("qualname"):
        focus = replace(focus, qualname=lines["qualname"])

    sections = []
    if len(chain) > 1:
        sections.append(
            "Focus descended (one in-repo callee dominated each step): "
            + " → ".join(chain)
            + ". The analysis below is for the final function."
        )
    if stopped_before is not None:
        sections.append(
            f"The descent stopped before {stopped_before}, which an earlier "
            "iteration of this run already worked on (it still dominates the "
            "time). Look for the remaining hot spots in the tree below, beyond "
            "what was already changed there."
        )
    # The deep call tree below the focus (gprof2dot-style); fall back to the
    # one-level callers/callees if it fails.
    tree = analysis.call_tree(
        venv_python,
        extraction_path,
        location(focus),
        cwd=cwd,
        max_nodes=TREE_MAX_NODES,
        max_chars=TREE_MAX_CHARS,
    )
    sections.append(tree["text"] if "error" not in tree else _format_graph(graph))
    if "error" not in lines and lines.get("lines"):
        sections.append(_format_lines(lines, label=focus.funcname))
    if "error" not in lines and lines.get("function_source"):
        sections.append(_format_source(lines))
    text = "\n\n".join(sections)
    if len(text) > BRIEF_MAX_CHARS:
        text = text[:BRIEF_MAX_CHARS] + "\n... (brief truncated)"
    src = lines.get("function_source") if "error" not in lines else None
    return FocusAnalysis(
        text=text,
        focus=focus,
        chain=chain,
        source=src,
        source_location=f"{lines['file']}:{lines['first_line']}" if src else None,
    )


def build_focus_brief(
    venv_python: Path,
    extraction_path: Path,
    focus: "FocusHint",
    *,
    cwd: Path,
) -> str | None:
    """Brief text for ``focus`` (with descent). Kept for callers that only
    need the text; see ``analyze_focus``."""
    return analyze_focus(venv_python, extraction_path, location(focus), cwd=cwd).text


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dominant_in_repo_callee(graph: dict) -> dict | None:
    total = graph.get("cumtime") or 0.0
    if total <= 0:
        return None
    in_repo = [c for c in graph.get("callees", []) if c.get("in_repo")]
    if not in_repo:
        return None
    top = max(in_repo, key=lambda c: c["cumtime"])
    if top["cumtime"] >= DESCEND_SHARE * total and top["location"] != location(
        _focus_from_graph(graph)
    ):
        return top
    return None


def _focus_from_graph(graph: dict) -> "FocusHint":
    from spinwright.optimization.optimize import FocusHint  # avoid import cycle

    t = graph["target"]
    return FocusHint(
        funcname=t["name"],
        filename=t["file"],
        lineno=t["line"],
        qualname=t.get("qualname"),
        cumtime_seconds=graph.get("cumtime"),
        explored_key=f"{t['file']}:{t['line']}:{t['name']}",
    )


def _short_name(graph: dict) -> str:
    t = graph["target"]
    return t.get("short") or t["name"]


def _format_graph(g: dict) -> str:
    out = [
        f"Call graph for {g['function']} over {g['iterations']} run() calls: "
        f"{g['calls']:,} calls, cumtime {g['cumtime'] * 1e3:.2f} ms "
        f"(self {g['tottime'] * 1e3:.2f} ms)."
    ]
    if g["callers"]:
        out.append("Callers (by calls):")
        out += [
            f"- {c['function']}: {c['calls']:,} calls, {c['cumtime'] * 1e3:.2f} ms"
            for c in g["callers"][:_TOP_EDGES]
        ]
    if g["callees"]:
        out.append("Callees (by cumtime):")
        out += [
            f"- {c['function']}: {c['calls']:,} calls, "
            f"{c['cumtime'] * 1e3:.2f} ms cum, {c['tottime'] * 1e3:.2f} ms self"
            for c in g["callees"][:_TOP_EDGES]
        ]
    return "\n".join(out)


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
