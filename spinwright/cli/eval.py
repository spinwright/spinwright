"""``spinwright eval …``: model-pair evals over a pinned benchmark suite.

eval preflight --pairs P.toml [--out preflight.json]
eval matrix    --suite DIR --pairs P.toml [--repeats N] [--cases a,b]
               [--only-pairs x,y] [--preflight preflight.json]
eval run-cell  --suite DIR --case ID --pair NAME --pairs P.toml
               [--repeat K] [--workspace WS] [--timeout-minutes M] --out DIR
               (or --supervisor-model/--worker-model/--judge-model)
eval report    RESULTS... [--prices FILE] [--out DIR] [--allow-mixed]
eval freeze    WORKSPACE --suite DIR --name NAME --case NODEID...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from spinwright.evals import suite as suite_mod
from spinwright.evals.suite import Cell, SuiteError


def add_parser(sub) -> None:
    p = sub.add_parser("eval", help="Model-pair evals over a pinned benchmark suite.")
    esub = p.add_subparsers(dest="eval_command", required=True)

    pf = esub.add_parser("preflight", help="One tool-call round trip per model.")
    pf.add_argument("--pairs", required=True, help="Pairs (roster) TOML file.")
    pf.add_argument("--out", help="Write results as JSON here.")

    m = esub.add_parser("matrix", help="Print the cell matrix as JSON.")
    m.add_argument("--suite", required=True)
    m.add_argument("--pairs", required=True)
    m.add_argument("--repeats", type=int, default=1)
    m.add_argument("--cases", default="", help="Comma-separated case ids.")
    m.add_argument("--only-pairs", default="", help="Comma-separated pair names.")
    m.add_argument(
        "--preflight",
        help="preflight JSON; pairs using a model that failed are dropped.",
    )
    m.add_argument(
        "--max-cells", type=int, default=256, help="Fail above this many cells."
    )

    rc = esub.add_parser("run-cell", help="Run one (case, pair, repeat) cell.")
    rc.add_argument("--suite", required=True)
    rc.add_argument("--case", required=True)
    rc.add_argument("--pairs", help="Roster TOML (with --pair).")
    rc.add_argument("--pair", help="Pair name in --pairs.")
    rc.add_argument("--supervisor-model")
    rc.add_argument("--worker-model")
    rc.add_argument("--judge-model")
    rc.add_argument("--repeat", type=int, default=1)
    rc.add_argument(
        "--workspace",
        help="Workspace dir: reused (reset to the suite commit) if prepped, "
        "else created there. Default: a new temp dir.",
    )
    rc.add_argument("--out", required=True, help="Output dir for cell.json etc.")
    rc.add_argument(
        "--timeout-minutes",
        type=float,
        default=0,
        help="Stop the cell after this long and record error_kind=timeout "
        "(0: no limit). Set it below any CI job timeout.",
    )

    rp = esub.add_parser("report", help="Aggregate cell.json files.")
    rp.add_argument("results", nargs="+", help="cell.json files or dirs to search.")
    rp.add_argument("--prices", help="Prices TOML (USD per 1M tokens).")
    rp.add_argument("--out", help="Write report.md and cells.csv here.")
    rp.add_argument("--allow-mixed", action="store_true")

    fz = esub.add_parser(
        "freeze",
        help="Freeze a new suite from a workspace, or --add cases to one.",
    )
    fz.add_argument("workspace")
    fz.add_argument(
        "--suite",
        required=True,
        help="New (empty) suite directory, or an existing one with --add.",
    )
    fz.add_argument(
        "--add",
        action="store_true",
        help=(
            "Append the cases to an existing accumulating suite; each pins the "
            "workspace's unchanged commit when it differs from the suite's."
        ),
    )
    fz.add_argument(
        "--note", default="", help="With --add: a comment above each new case."
    )
    fz.add_argument("--name", help="Suite name (required for a new suite).")
    fz.add_argument("--case", action="append", required=True, help="Test nodeid.")
    fz.add_argument("--repo", help="Public clone URL (default: origin).")
    fz.add_argument("--python", default="")
    fz.add_argument("-r", "--requirements", action="append", default=[])
    fz.add_argument("--extras", default="")
    fz.add_argument(
        "--config-file",
        help="TOML snippet copied verbatim into suite.toml (a [config] table).",
    )


def run(args: argparse.Namespace) -> int:
    try:
        return _COMMANDS[args.eval_command](args)
    except SuiteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def _split(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _preflight(args) -> int:
    from spinwright.evals import preflight as pf_mod

    roster = suite_mod.load_roster(args.pairs)
    results = pf_mod.preflight(roster.models())
    for r in results:
        mark = "ok  " if r.ok else "FAIL"
        print(f"{mark} {r.model}: {r.detail}", file=sys.stderr)
    payload = [r.to_dict() for r in results]
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload))
    judge_ok = next(r.ok for r in results if r.model == roster.judge)
    if not judge_ok:
        print("error: the judge model failed preflight", file=sys.stderr)
        return 1
    return 0


def _matrix(args) -> int:
    suite = suite_mod.load(args.suite)
    roster = suite_mod.load_roster(args.pairs)
    exclude: set[str] = set()
    if args.preflight:
        for r in json.loads(Path(args.preflight).read_text()):
            if not r["ok"]:
                exclude.add(r["model"])
        if roster.judge in exclude:
            raise SuiteError("the judge model failed preflight")
    cells = suite_mod.matrix(
        suite,
        roster,
        repeats=args.repeats,
        cases=_split(args.cases) or None,
        pairs=_split(args.only_pairs) or None,
        exclude_models=exclude,
    )
    if exclude:
        print(f"dropped pairs using: {', '.join(sorted(exclude))}", file=sys.stderr)
    if not cells:
        raise SuiteError("the matrix is empty")
    if len(cells) > args.max_cells:
        raise SuiteError(f"{len(cells)} cells exceeds --max-cells {args.max_cells}")
    print(f"{len(cells)} cells", file=sys.stderr)
    print(json.dumps({"include": [c.to_dict() for c in cells]}))
    return 0


def _run_cell(args) -> int:
    from spinwright.evals import cell as cell_mod

    suite = suite_mod.load(args.suite)
    suite.case(args.case)  # validate early
    if args.pair:
        if not args.pairs:
            raise SuiteError("--pair needs --pairs")
        roster = suite_mod.load_roster(args.pairs)
        pair = roster.pair(args.pair)
        sup, wrk, judge = pair.supervisor, pair.worker, roster.judge
        name = pair.name
    else:
        if not (args.supervisor_model and args.worker_model and args.judge_model):
            raise SuiteError(
                "give --pair/--pairs, or all of --supervisor-model, "
                "--worker-model and --judge-model"
            )
        sup, wrk, judge = args.supervisor_model, args.worker_model, args.judge_model
        name = "adhoc"
    cell = Cell(
        case=args.case,
        pair=name,
        supervisor=sup,
        worker=wrk,
        judge=judge,
        repeat=args.repeat,
        id=f"{args.case}--{name}--r{args.repeat}",
    )
    out = cell_mod.run_cell(
        suite,
        cell,
        Path(args.out).expanduser(),
        workspace=Path(args.workspace).expanduser().resolve()
        if args.workspace
        else None,
        timeout_minutes=args.timeout_minutes,
    )
    d = out.data
    best = d.get("best") or {}
    print(
        f"CELL={cell.id} STATUS={d['status']} SUCCESS={int(bool(d.get('success')))} "
        f"GAIN={best.get('improvement_pct')} ERROR_KIND={d.get('error_kind') or ''}"
    )
    print(f"CELL_JSON={out.path}")
    return 0


def _report(args) -> int:
    from spinwright.evals import report as report_mod

    try:
        cells = report_mod.load_cells(args.results)
        md, csv_text = report_mod.report(
            cells,
            prices=report_mod.load_prices(args.prices),
            allow_mixed=args.allow_mixed,
        )
    except report_mod.ReportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.out:
        out = Path(args.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(md)
        (out / "cells.csv").write_text(csv_text)
    print(md)
    return 0


def _freeze(args) -> int:
    from spinwright.evals import freeze as freeze_mod

    if args.add:
        ids = freeze_mod.add_cases(
            Path(args.workspace).expanduser().resolve(),
            Path(args.suite).expanduser().resolve(),
            nodeids=args.case,
            note=args.note,
            emit=lambda m: print(m, file=sys.stderr),
        )
        print("\n".join(ids))
        return 0
    if not args.name:
        raise SuiteError("--name is required for a new suite")
    config_toml = Path(args.config_file).read_text() if args.config_file else ""
    path = freeze_mod.freeze(
        Path(args.workspace).expanduser().resolve(),
        Path(args.suite).expanduser().resolve(),
        name=args.name,
        nodeids=args.case,
        repo_url=args.repo,
        python=args.python,
        requirements=tuple(args.requirements),
        extras=tuple(_split(args.extras)),
        config_toml=config_toml,
        emit=lambda m: print(m, file=sys.stderr),
    )
    print(path)
    return 0


_COMMANDS = {
    "preflight": _preflight,
    "matrix": _matrix,
    "run-cell": _run_cell,
    "report": _report,
    "freeze": _freeze,
}
