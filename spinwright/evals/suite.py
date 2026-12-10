"""Benchmark suites and model-pair rosters.

A suite is a directory (``evals/suites/<name>/``) holding ``suite.toml`` and
the frozen extraction harnesses it names. It pins the target repo to a
commit, so every pair optimizes identical code with identical harnesses.

Two kinds of suite:

- **Snapshot** suites (e.g. ``sf-2026-12``) pin every case to the suite
  commit and are never edited: when the target moves on, freeze a new one.
- **Accumulating** suites (e.g. ``sf-finds``) collect in-the-wild finds. A
  case may pin its own ``commit`` (the unchanged code a real run improved),
  and cases are only ever appended (``spinwright eval freeze --add``), never
  changed.

``suite_hash`` covers ``suite.toml`` and every harness file. Each case also
has its own ``hash`` (the shared settings plus its commit, nodeid, regression
paths, harness and NOTES), recorded in each result, so reports compare a
case's results across runs as long as that case is unchanged.

A pairs file (``evals/pairs/<name>.toml``) names the fixed judge model and
the (supervisor, worker) pairs under test.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from spinwright import config as cfg_mod

SUITE_FILE = "suite.toml"
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")


class SuiteError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    id: str
    nodeid: str
    harness: str  # path relative to the suite directory
    regression: tuple[str, ...] = ()  # pytest paths for the regression check
    commit: str = ""  # the target commit for this case (default: the suite's)
    hash: str = ""  # set by ``load``

    def harness_path(self, suite_dir: Path) -> Path:
        return suite_dir / self.harness

    def notes_path(self, suite_dir: Path) -> Path:
        p = self.harness_path(suite_dir)
        return p.with_name(p.stem + ".NOTES.md")


@dataclass(frozen=True)
class Suite:
    dir: Path
    name: str
    repo: str
    commit: str
    python: str
    requirements: tuple[str, ...]
    extras: tuple[str, ...]
    config: dict
    cases: tuple[Case, ...]
    hash: str

    def case(self, case_id: str) -> Case:
        for c in self.cases:
            if c.id == case_id:
                return c
        raise SuiteError(
            f"suite {self.name!r} has no case {case_id!r} "
            f"(cases: {', '.join(c.id for c in self.cases)})"
        )

    def commit_for(self, case: Case) -> str:
        return case.commit or self.commit

    def spinwright_config(self) -> cfg_mod.Config:
        return cfg_mod.from_dict(self.config)


@dataclass(frozen=True)
class Pair:
    name: str
    supervisor: str
    worker: str


@dataclass(frozen=True)
class Roster:
    judge: str
    pairs: tuple[Pair, ...]
    path: Path | None = None

    def pair(self, name: str) -> Pair:
        for p in self.pairs:
            if p.name == name:
                return p
        raise SuiteError(f"no pair {name!r} in the roster")

    def models(self) -> list[str]:
        """Every distinct model spec, judge first."""
        out = [self.judge]
        for p in self.pairs:
            for spec in (p.supervisor, p.worker):
                if spec not in out:
                    out.append(spec)
        return out


@dataclass(frozen=True)
class Cell:
    case: str
    pair: str
    supervisor: str
    worker: str
    judge: str
    repeat: int
    id: str = field(default="")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "case": self.case,
            "pair": self.pair,
            "supervisor": self.supervisor,
            "worker": self.worker,
            "judge": self.judge,
            "repeat": self.repeat,
        }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_SUITE_KEYS = {
    "name",
    "repo",
    "commit",
    "python",
    "requirements",
    "extras",
    "config",
    "case",
}
_CASE_KEYS = {"id", "nodeid", "harness", "regression", "commit"}
_SHA_RE = re.compile(r"[0-9a-f]{40}")


def load(suite_dir: str | Path) -> Suite:
    """Load and validate a suite directory (strict: unknown keys, missing
    harnesses, duplicate ids and bad config all raise ``SuiteError``)."""
    d = Path(suite_dir).expanduser().resolve()
    path = d / SUITE_FILE
    if not path.exists():
        raise SuiteError(f"{path} not found")
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise SuiteError(f"{path}: {e}") from e
    unknown = set(raw) - _SUITE_KEYS
    if unknown:
        raise SuiteError(f"{path}: unknown keys {sorted(unknown)}")
    for key in ("name", "repo", "commit"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise SuiteError(f"{path}: `{key}` is required")
    if not _SHA_RE.fullmatch(raw["commit"]):
        raise SuiteError(f"{path}: `commit` must be a full 40-hex commit SHA")
    config = raw.get("config", {})
    try:
        cfg_mod.from_dict(config)
    except Exception as e:
        raise SuiteError(f"{path}: bad [config]: {e}") from e

    cases = []
    seen = set()
    for i, rc in enumerate(raw.get("case", [])):
        unknown = set(rc) - _CASE_KEYS
        if unknown:
            raise SuiteError(f"{path}: case {i}: unknown keys {sorted(unknown)}")
        for key in ("id", "nodeid", "harness"):
            if not isinstance(rc.get(key), str) or not rc[key]:
                raise SuiteError(f"{path}: case {i}: `{key}` is required")
        if not _ID_RE.match(rc["id"]):
            raise SuiteError(f"{path}: case id {rc['id']!r} has invalid characters")
        if rc["id"] in seen:
            raise SuiteError(f"{path}: duplicate case id {rc['id']!r}")
        seen.add(rc["id"])
        commit = rc.get("commit", "")
        if commit and not (isinstance(commit, str) and _SHA_RE.fullmatch(commit)):
            raise SuiteError(
                f"{path}: case {rc['id']}: `commit` must be a full 40-hex commit SHA"
            )
        case = Case(
            id=rc["id"],
            nodeid=rc["nodeid"],
            harness=rc["harness"],
            regression=tuple(rc.get("regression", ())),
            commit=commit,
        )
        if not case.harness_path(d).is_file():
            raise SuiteError(f"{path}: case {case.id}: harness {case.harness} missing")
        cases.append(case)
    shared = {
        "repo": raw["repo"],
        "commit": raw["commit"],
        "python": str(raw.get("python", "")),
        "requirements": list(raw.get("requirements", ())),
        "extras": list(raw.get("extras", ())),
        "config": config,
    }
    cases = [replace(c, hash=case_hash(d, c, shared)) for c in cases]
    if not cases:
        raise SuiteError(f"{path}: no [[case]] entries")

    return Suite(
        dir=d,
        name=raw["name"],
        repo=raw["repo"],
        commit=raw["commit"],
        python=str(raw.get("python", "")),
        requirements=tuple(raw.get("requirements", ())),
        extras=tuple(raw.get("extras", ())),
        config=config,
        cases=tuple(cases),
        hash=suite_hash(d, cases),
    )


def case_hash(suite_dir: Path, case: Case, shared: dict) -> str:
    """sha256 (first 16 hex) over the settings every case shares, this case's
    resolved commit, nodeid and regression paths, and its harness + NOTES."""
    h = hashlib.sha256()
    meta = {
        **shared,
        "commit": case.commit or shared["commit"],
        "nodeid": case.nodeid,
        "regression": list(case.regression),
    }
    h.update(json.dumps(meta, sort_keys=True, default=str).encode())
    for f in (case.harness_path(suite_dir), case.notes_path(suite_dir)):
        if f.exists():
            h.update(b"\0")
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def suite_hash(suite_dir: Path, cases: list[Case] | tuple[Case, ...]) -> str:
    """sha256 (first 16 hex) over suite.toml and every harness + NOTES file."""
    h = hashlib.sha256()
    files = [suite_dir / SUITE_FILE]
    for c in cases:
        files.append(c.harness_path(suite_dir))
        notes = c.notes_path(suite_dir)
        if notes.exists():
            files.append(notes)
    for f in files:
        h.update(str(f.relative_to(suite_dir)).encode())
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


_ROSTER_KEYS = {"judge", "pair"}
_PAIR_KEYS = {"name", "supervisor", "worker"}


def load_roster(path: str | Path) -> Roster:
    p = Path(path).expanduser().resolve()
    try:
        raw = tomllib.loads(p.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SuiteError(f"{p}: {e}") from e
    unknown = set(raw) - _ROSTER_KEYS
    if unknown:
        raise SuiteError(f"{p}: unknown keys {sorted(unknown)}")
    judge = raw.get("judge")
    if not isinstance(judge, str) or not judge:
        raise SuiteError(f"{p}: `judge` is required")
    pairs = []
    seen = set()
    for i, rp in enumerate(raw.get("pair", [])):
        unknown = set(rp) - _PAIR_KEYS
        if unknown:
            raise SuiteError(f"{p}: pair {i}: unknown keys {sorted(unknown)}")
        for key in ("name", "supervisor", "worker"):
            if not isinstance(rp.get(key), str) or not rp[key]:
                raise SuiteError(f"{p}: pair {i}: `{key}` is required")
        if not _ID_RE.match(rp["name"]):
            raise SuiteError(f"{p}: pair name {rp['name']!r} has invalid characters")
        if rp["name"] in seen:
            raise SuiteError(f"{p}: duplicate pair name {rp['name']!r}")
        seen.add(rp["name"])
        if judge in (rp["supervisor"], rp["worker"]):
            raise SuiteError(
                f"{p}: pair {rp['name']!r} uses the judge model {judge!r}; "
                "the judge must not grade its own patches"
            )
        pairs.append(Pair(rp["name"], rp["supervisor"], rp["worker"]))
    if not pairs:
        raise SuiteError(f"{p}: no [[pair]] entries")
    return Roster(judge=judge, pairs=tuple(pairs), path=p)


# ---------------------------------------------------------------------------
# Matrix
# ---------------------------------------------------------------------------


def matrix(
    suite: Suite,
    roster: Roster,
    *,
    repeats: int = 1,
    cases: list[str] | None = None,
    pairs: list[str] | None = None,
    exclude_models: set[str] = frozenset(),
) -> list[Cell]:
    """Every (case, pair, repeat) cell, cases outermost. ``cases``/``pairs``
    filter by id/name; pairs using an ``exclude_models`` spec are dropped
    (e.g. models that failed preflight)."""
    if repeats < 1:
        raise SuiteError("repeats must be >= 1")
    case_list = [suite.case(c) for c in cases] if cases else list(suite.cases)
    pair_list = [roster.pair(p) for p in pairs] if pairs else list(roster.pairs)
    pair_list = [
        p
        for p in pair_list
        if p.supervisor not in exclude_models and p.worker not in exclude_models
    ]
    out = []
    for c in case_list:
        for p in pair_list:
            for r in range(1, repeats + 1):
                out.append(
                    Cell(
                        case=c.id,
                        pair=p.name,
                        supervisor=p.supervisor,
                        worker=p.worker,
                        judge=roster.judge,
                        repeat=r,
                        id=f"{c.id}--{p.name}--r{r}",
                    )
                )
    return out
