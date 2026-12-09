from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class TargetConfig:
    repo_url: str = ""
    # Empty default means "leave the clone on its remote-tracked default branch"
    # — important because repos disagree on whether that's `main` or `master`.
    # Set explicitly to pin a run to a specific ref for reproducibility.
    ref: str = ""


@dataclass(frozen=True)
class CorpusConfig:
    # Repo-rooted directory where extractions, NOTES.md, baselines.json, etc.
    # live. The contents are uniquely spinwright's (setup/run/verify harnesses
    # named after their source nodeid), so a bare `spinwright/` reads as
    # "spinwright's stuff" rather than disguising it under a generic name.
    dir: str = "spinwright"


@dataclass(frozen=True)
class TestSelectionConfig:
    slow_threshold_seconds: float = 0.001
    # "grouped": group slow tests by class/module, keep the top groups by
    # total time, profile a shortlist for time spent in the package, then
    # pick at random (seeded). "slowest": eligible tests, slowest first.
    strategy: str = "grouped"
    group_by: str = "class"  # "class" | "module"
    top_k_groups: int = 8
    profile: bool = True
    profile_max_tests: int = 200
    # Drop tests that spend less than this share of their time in calls into
    # the target package (test-side data building, I/O, sleeps).
    min_package_share: float = 0.3
    # Skip tests that already have a harness in the corpus dir.
    skip_extracted: bool = True
    top_k_candidates: int = 5  # deprecated, ignored
    explicit_nodeid: str = ""

    def __post_init__(self) -> None:
        if self.strategy not in ("grouped", "slowest"):
            raise ValueError(
                f"test_selection.strategy must be 'grouped' or 'slowest', "
                f"got {self.strategy!r}"
            )
        if self.group_by not in ("class", "module"):
            raise ValueError(
                f"test_selection.group_by must be 'class' or 'module', "
                f"got {self.group_by!r}"
            )


@dataclass(frozen=True)
class EligibilityConfig:
    allow_pure_conftest_imports: bool = False


@dataclass(frozen=True)
class MeasurementConfig:
    # Gate: the patched code must beat the UNCHANGED code (the workspace's
    # base commit) by ``improvement_threshold``; when earlier accepted patches
    # are stacked below this one, it must also improve on the state before it
    # by at least ``min_step_improvement`` (so a near-zero change can't ride
    # on earlier gains).
    improvement_threshold: float = 0.20
    min_step_improvement: float = 0.05
    # The supervisor's patch review is part of the gate: a candidate that
    # clears the thresholds is still rejected when the review says
    # `not_recommended` (e.g. a behavior change verify() didn't catch).
    # `neutral`, `recommend`, and failed reviews don't block.
    block_not_recommended: bool = True
    # Extraction sizing: one run() call must take at least this long, so
    # timings aren't dominated by call overhead and patches that help at
    # realistic sizes can show. The worker gets up to
    # ``budget.max_extraction_sizing_rounds`` rounds to enlarge a short one.
    min_run_seconds: float = 0.001
    walltime_repeats: int = 3
    callgrind_path: str = "valgrind"
    autoscale_min_instructions: int = 1_000_000_000
    # Candidate snapshots (after each code-changing delegation) also count
    # Callgrind instructions when that is the gate's metric, with this smaller
    # autoscale target so it stays quick; instruction counts are
    # deterministic, so few iterations suffice. Wall time alone can disagree
    # with the gate by several points. 0 disables (wall time only).
    snapshot_callgrind_min_instructions: int = 200_000_000


@dataclass(frozen=True)
class BudgetConfig:
    tokens_per_run: int = 2_000_000
    max_patches_proposed: int = 1  # was 10
    max_wall_clock_minutes: int = 15
    max_extraction_turns: int = 100  # turn cap per conversation (any role)
    # Hard time limit for one attempt's supervisor + worker conversations,
    # from the start of the attempt. When it passes, the conversation ends
    # and the orchestrator measures and gates the current tree (a wrap-up
    # note goes to the supervisor 5 minutes before). 0 disables.
    max_attempt_minutes: int = 0
    # Patch reviews (the pair's gate review, and the eval judge): a turn and
    # time cap, with a note to submit the verdict as either nears. A review
    # cut off without a verdict records "unknown" and doesn't block the gate.
    max_review_turns: int = 12
    max_review_minutes: int = 10
    max_worker_delegations: int = 4  # delegate_to_worker calls per attempt
    max_worker_turns: int = 20  # model rounds per delegated worker conversation
    # Deprecated and ignored: candidates are now measured automatically after
    # every code-changing delegation (bounded by max_worker_delegations).
    max_candidate_measures: int = 2
    max_extraction_revisions: int = 1  # worker revisions after supervisor review
    max_extraction_sizing_rounds: int = 2  # worker rounds to reach min_run_seconds
    max_lint_rounds: int = (
        1  # worker rounds fixing lint_command findings (per harness / attempt)
    )


DEFAULT_SUPERVISOR_MODEL = "anthropic/claude-opus-5-5"
DEFAULT_WORKER_MODEL = "anthropic/claude-haiku-5-5"


@dataclass(frozen=True)
class ModelConfig:
    # Two roles, each any ``provider/model`` spec:
    #   supervisor — analysis, delegation, and reviews (a strong model)
    #   worker     — writes code and runs tools (a cheap model)
    # ``model`` is shorthand that sets both. Precedence per role:
    # role key > model > built-in default. CLI flags override all of these.
    supervisor: str = ""
    worker: str = ""
    model: str = ""

    @property
    def supervisor_spec(self) -> str:
        return self.supervisor or self.model or DEFAULT_SUPERVISOR_MODEL

    @property
    def worker_spec(self) -> str:
        return self.worker or self.model or DEFAULT_WORKER_MODEL


@dataclass(frozen=True)
class PRConfig:
    mode: Literal["local", "github_action"] = "local"
    base_branch: str = "main"
    branch_prefix: str = "spinwright/"
    # Run after patches are integrated (and before the PR is built), in the
    # workspace repo with the workspace venv on PATH, e.g. "ruff format" (the
    # GitHub Action's default) or a repo entry point like "nox -s format".
    # Formatting of files spinwright changed is committed; empty = skip.
    format_command: str = ""
    # A check-only linter (it must not edit files), e.g.
    # "ruff check --output-format concise". It runs on the changed files
    # (appended, or substituted for a `{files}` placeholder); its findings go
    # back to the worker to fix, so lint is fixed by the model and then
    # measured, never by autofix after acceptance. Empty = skip.
    lint_command: str = ""


@dataclass(frozen=True)
class Config:
    target: TargetConfig = field(default_factory=TargetConfig)
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    test_selection: TestSelectionConfig = field(default_factory=TestSelectionConfig)
    eligibility: EligibilityConfig = field(default_factory=EligibilityConfig)
    measurement: MeasurementConfig = field(default_factory=MeasurementConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    pr: PRConfig = field(default_factory=PRConfig)


_SECTIONS: dict[str, type] = {
    "target": TargetConfig,
    "corpus": CorpusConfig,
    "test_selection": TestSelectionConfig,
    "eligibility": EligibilityConfig,
    "measurement": MeasurementConfig,
    "budget": BudgetConfig,
    "models": ModelConfig,
    "pr": PRConfig,
}


def from_dict(data: dict[str, Any]) -> Config:
    unknown_sections = set(data) - set(_SECTIONS)
    if unknown_sections:
        raise ValueError(f"unknown config sections: {sorted(unknown_sections)}")
    sections: dict[str, Any] = {}
    for key, cls in _SECTIONS.items():
        raw = data.get(key, {})
        if not isinstance(raw, dict):
            raise ValueError(
                f"config section [{key}] must be a table, got {type(raw).__name__}"
            )
        unknown = set(raw) - {f.name for f in cls.__dataclass_fields__.values()}
        if unknown:
            raise ValueError(f"unknown keys in [{key}]: {sorted(unknown)}")
        sections[key] = cls(**raw)
    return Config(**sections)


def load(path: str | Path) -> Config:
    p = Path(path)
    with p.open("rb") as f:
        data = tomllib.load(f)
    return from_dict(data)


def default() -> Config:
    return Config()
