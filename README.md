# spinwright

LLM-driven Python performance-optimization agent. Given a Python repo with a
test suite, spinwright picks a slow test, extracts it into a measurement
harness, drives LLM agents that profile + edit + measure, and opens a PR
with the surviving optimizations.

Two models share the work: a **supervisor** (a strong model, default
`anthropic/claude-opus-5-5`) analyzes, directs, and reviews; a **worker** (a
cheap model, default `anthropic/claude-haiku-5-5`) writes code and runs tools.
They can come from different providers.

## Install

Spinwright targets Python 3.11+ and is published on
[PyPI](https://pypi.org/project/spinwright/):

```sh
pip install spinwright
```

On Linux, install valgrind too so the optimization gate uses deterministic
Callgrind instruction counts (the macOS path falls back to wallclock):

```sh
sudo apt-get install -y valgrind   # or: brew, dnf, pacman, etc.
```

Set the API key for whatever LLM provider you'll use:

```sh
export ANTHROPIC_API_KEY=sk-ant-...   # for anthropic/claude-*
export OPENAI_API_KEY=sk-...          # for openai/gpt-* and openai/o[1-9]-*
export OPENROUTER_API_KEY=sk-or-v1-... # for openrouter/<org>/<model>
export OLLAMA_API_KEY=...             # for ollama/* against Ollama Cloud
```

Or put them in a `.env` file in the directory you run `spinwright` from.
Spinwright loads `./.env` at startup and never overrides variables already
set in the environment. It supports `KEY=value`, an optional `export` prefix,
`#` comments, and single- or double-quoted values; it does not support
`${VAR}` interpolation or multi-line values. Keep `.env` out of version
control.

```sh
# .env
ANTHROPIC_API_KEY=sk-ant-...
OPENROUTER_API_KEY=sk-or-v1-...
```

## How it fits together

Spinwright is six small commands that pipeline into each other. Each owns one
thing; they share a *workspace* (a temp directory holding a clone of the
target repo plus its own venv).

```
prep ──► candidates ──► extract ──► measure
                            │           │
                            ▼           ▼
                          run ──► optimize
                            │
                            ▼
                          PR.md + git commits
```

| Command | What it does | LLM? |
|---|---|---|
| `prep` | Clone target repo, build a venv, install it | no |
| `candidates` | Run `pytest --durations=0`, AST-filter for eligible slow tests, group + profile + random pick | no |
| `extract` | Worker rewrites one test as `setup()/run(state)/verify(state)`; supervisor reviews it | yes |
| `measure` | Wall-clock (timeit autorange), peak memory, + Callgrind on Linux | no |
| `optimize` | One round: supervisor analyzes → worker patches → measure → accept-or-revert → supervisor reviews | yes |
| `run` | Iterate `optimize` up to the budget, regression-check, write PR.md | yes |

## CLI

Each command takes the workspace path as a positional arg. `--help` on any
command prints the full flag set.

### `prep` — build a workspace

Clones the target repo into a temp dir (or a path you name), creates a fresh
venv, installs the target editable, plus any requirements file you point at.

```sh
spinwright prep <repo>                                  # URL or local path
spinwright prep <repo> --workspace ~/spinwright-sf      # stable path you'll reuse
spinwright prep <repo> -r requirements-test.txt         # repeatable
spinwright prep <repo> --extras dev,test                # optional [extras]
spinwright prep <repo> --ref v0.2                       # pin a git ref
```

Workspace path is printed on stdout (suitable for `WS=$(spinwright prep ...)`);
progress goes to stderr. Workspaces are always kept — you `rm -rf` them when
you're done.

### `candidates` — discover slow eligible tests

Runs the target's pytest suite once with `--durations=0`, filters by your
configured `slow_threshold_seconds` (default 0.001s; the GitHub Action uses
0.05s), then AST-filters for eligibility per
SPEC §5.2 (no fixtures except `tmp_path`, no parametrize/skip markers, no
hypothesis, no in-test network/subprocess/`open()`, seeded RNG).

```sh
spinwright candidates <workspace>
spinwright candidates <workspace> --test-path src/foo/tests   # subtree scope
spinwright candidates <workspace> --json                       # machine-readable
spinwright candidates <workspace> --nodeids                    # one nodeid/line
```

By default (`strategy = "grouped"`) candidates don't simply come out slowest
first. Slow tests are grouped by test class (or module with `--group-by module`),
the groups with the most total slow-test time are kept, and a shortlist from
them is profiled once to measure how much of each test's time is spent inside
the target package; tests that are mostly test-side work (building data, I/O,
sleeps) are dropped. The rest are listed in a seeded random order: a group
chosen uniformly, then a test within it weighted by package time. Tests that
already have a harness in the corpus are skipped. The seed is printed;
`--seed N` reproduces an order, `--no-profile` skips the profile pass, and
`--strategy slowest` restores the plain slowest-first list. See SPEC §5.1.

`--nodeids` is pipe-friendly: `spinwright candidates <ws> --nodeids | head -1`
gives you the pick in one line.

### `extract` — LLM-driven test extraction

The worker model rewrites the test into the measurement harness contract:
`setup() -> dict` builds the inputs, `run(state) -> None` is the hot path
(no assertions, no side-effects-on-state), `verify(state) -> None` checks
the result. Writes to `<repo>/<corpus_dir>/<sanitized_id>.py` (default
`<corpus_dir>` is `spinwright/`) plus a sibling `.NOTES.md` capturing the
source nodeid, commit SHA, and timestamp. Commits both on the working branch.

```sh
spinwright extract <workspace> --test 'tests/test_x.py::test_y'
```

Sanity-checks the extraction (one full `setup → run → verify`) before
committing. A broken extraction is reported and NOT committed. On success it
prints the harness stem to pass as `--extraction` to the later commands.
Harness names avoid pytest's default `test_*.py` / `*_test.py` patterns
(a root-level `test_foo.py::test_bar` becomes `sw_test_foo__test_bar`), so the
target's own test run won't collect them.

The harness must take at least `measurement.min_run_seconds` (default 1 ms)
per `run()` call: spinwright times it after the sanity check and, if it's
too fast, sends it back to the worker to enlarge the inputs (up to
`budget.max_extraction_sizing_rounds` rounds, default 2). The measured time is
recorded in `NOTES.md`.

After the sanity check, the supervisor reviews the harness for fidelity to
the original test (same code paths, original assertions kept, deterministic
setup, sensible scale-up). If it asks for changes, the worker revises, up to
`budget.max_extraction_revisions` rounds (default 1); a revision that breaks
the sanity check is rolled back. The review is advisory: a harness that passes
the sanity check is committed either way, with the final verdict and feedback
in `NOTES.md`.

Every conversation is capped at `budget.max_extraction_turns` (default
100), except delegated optimization-worker conversations, which get
`budget.max_worker_turns` (default 20).

### `measure` — benchmark an extracted harness

```sh
spinwright measure <workspace> --extraction <stem>      # default 3 repeats
spinwright measure <workspace> --extraction <stem> --repeats 10
spinwright measure <workspace> --extraction <stem> --json
```

`<stem>` is the sanitized test id (the bare filename without `.py`); pasting
the longer form `spinwright/<stem>.py` also works. Each repeat times
`run(state)` over a `timeit` autorange batch. Reports best/median/stddev
wallclock, peak memory allocated during one `run(state)` call (via
`tracemalloc`), and (on Linux with valgrind) Callgrind instructions per call. Hints
the next step on success.

### `optimize` — one round of LLM optimization

Picks a focus (the hottest in-repo function, as `run` does; `--no-focus`
skips this) and measures the baseline. If one in-repo callee dominates the
focus (≥ 70% of its time), the focus moves down to it, repeatedly, so thin
wrappers are skipped. It then runs a fixed **analysis battery** on
the final function: the deep call tree below it (time per call edge, like
gprof2dot), its hottest lines and source, and a pyinstrument sampling
profile. The same battery runs on `refocus` and, together with spinwright's
own wall-time measurement and a list of the hot functions whose time moved,
after every delegation that changes code. So the supervisor sees the effect
of each change without spending tool calls; the profiling tools
(`profile_cprofile`, `profile_lines`, `call_graph`, `profile_sampling`)
remain for deep dives. It decides on ONE optimization, and hands the implementation
to the worker with `delegate_to_worker`. The worker edits files (existing or
new modules) and sanity-checks, and the supervisor inspects the returned diff,
delegating fixes if needed (at most `budget.max_worker_delegations`, default
4). Spinwright then remeasures and accepts if `verify()` still passes and the
code is at least `improvement_threshold` (default 20%) faster than the
*unchanged* code, i.e. before any spinwright patch. When earlier accepted
patches are already applied, the new patch must also add at least
`min_step_improvement` (default 5%) on its own, so stacked patches count
together but a near-zero change can't ride on earlier gains. Otherwise it
reverts everything.

Whenever the candidate was measured with `verify()` passing, the supervisor
also writes a **review**: `recommend`, `neutral`, or `not_recommended`, with
short assessments of performance (is the gain general?), complexity, and
memory (using the measured peak memory). For a patch that cleared the
threshold the review is part of the gate: `not_recommended` (e.g. a behavior
change `verify()` didn't catch) rejects and reverts it
(`measurement.block_not_recommended`, default true). The review is shown in
the output and the PR.

```sh
spinwright optimize <workspace> --extraction <stem>
spinwright optimize <workspace> --extraction <stem> --worker-model ollama/glm-5.2
```

On accept: commits to the working branch. On reject: prints the rejection
reason + a truncated diff of what was tried.

### `run` — full agent loop

Iterates `optimize` up to `budget.max_patches_proposed` times (default **1**,
i.e. single-shot), each time focusing the agent on the hottest function not yet
attempted. Also bounded by `budget.tokens_per_run` (2M) and
`budget.max_wall_clock_minutes` (15). Then runs the target's pytest
suite as a regression check and drops any patch that breaks it
(linear-revert; falls back to drop-all if no single revert restores green).
Finally builds `PR.md` + `run_summary.json` under `./spinwright-runs/<run_id>/`
(override with `--runs-dir`).

```sh
spinwright run <workspace> --extraction <stem>
spinwright run <workspace> --extraction <stem> --test-path src/foo/tests
spinwright run <workspace> --extraction <stem> --skip-regression
spinwright run <workspace> --extraction <stem> --no-pr
spinwright run <workspace> --extraction <stem> --always-publish
```

`--test-path` constrains the regression check to a subtree of the test suite.
Use it to keep CI runtime sane when the full suite is large.

`--always-publish` builds a review PR even when no patch clears the gate: the
most-improved unaccepted attempt is committed so you can see what the model
tried (handy when comparing models).

`--lint-command 'ruff check --output-format concise'` (or `[pr] lint_command`)
runs a check-only linter on the changed files; its findings go back to the
worker to fix (the harness at extraction, the patch before it is measured),
rather than being autofixed after acceptance.

`--format-command 'ruff format'` (or `[pr] format_command`) runs a
formatter on each candidate *before* it is measured (so `verify()`, the gate
and the review judge the formatted code, and lint autofixes that change
behavior are caught), and once more after the loop for the extraction
harness (dropped if the harness's sanity check then fails). It runs through
a shell with the workspace venv on `PATH` (use the repo's own entry point if it has one; steps can be
chained, e.g. `ruff check --fix --exit-zero && nox -s format`). It covers the
run's patches and its extraction harness. The
GitHub Action defaults to `ruff format`; local runs opt in. Formatting of the files spinwright changed is committed; anything
else the formatter touches is reverted, and a failure doesn't block the PR.

`run` prints `RUN_DIR=`, `SURVIVING_PATCHES=` and `PUBLISH=` lines at the end
for scripts. It exits 0 when a patch survives or an `--always-publish` review
commit was made, and 1 when nothing survives or the regression check fails.

## Model selection

Spinwright uses two model roles, each any provider:

| Role | Does | Flag | Config | Default |
|---|---|---|---|---|
| supervisor | analysis, delegation, harness and patch reviews | `--supervisor-model` | `[models] supervisor` | `anthropic/claude-opus-5-5` |
| worker | writes harnesses and patches, runs tools | `--worker-model` | `[models] worker` | `anthropic/claude-haiku-5-5` |

`--model` (or `[models] model`) sets both roles at once; the role-specific
flags and keys take precedence. Tokens are reported per role.

Four providers; explicit `provider/model_id` always works, bare names are
auto-routed via heuristics.

| Spec | Provider | Heuristic for bare names |
|---|---|---|
| `anthropic/claude-opus-5-5`, `anthropic/claude-haiku-5-5` | Anthropic API | bare `claude-*` |
| `openai/gpt-5-mini`, `openai/gpt-4o` | OpenAI API | bare `gpt-*`, `o[1-9]-*` |
| `ollama/glm-5.2` | Ollama Cloud (default) or self-hosted | none — always prefix |
| `openrouter/anthropic/claude-sonnet-4.6` | [OpenRouter](https://openrouter.ai) | none — always prefix |

OpenRouter model ids are its own `<org>/<model>` ids (see
[openrouter.ai/models](https://openrouter.ai/models)); everything after
`openrouter/` is passed through unchanged, including `~…-latest` aliases.
Spinwright's agents depend on tool calling, so pick a model listed with tool
support ([filter](https://openrouter.ai/models?supported_parameters=tools)).

Each provider reads one env var:
- `ANTHROPIC_API_KEY` for Anthropic
- `OPENAI_API_KEY` for OpenAI
- `OPENROUTER_API_KEY` for OpenRouter (never falls back to `OPENAI_API_KEY`)
- `OLLAMA_API_KEY` for Ollama Cloud (the default). Set `OLLAMA_HOST` to a
  self-hosted endpoint (e.g. `http://localhost:11434`) to bypass the key
  check — local servers don't authenticate.

## Configuration

Most flags can be persisted in `spinwright.toml` (referenced via `--config`;
there is no automatic discovery). The full schema lives in
[`SPEC.md`](./SPEC.md) §9; the useful subset, shown with its defaults:

```toml
[corpus]
dir = "spinwright"           # where extracted harnesses live in the target repo

[test_selection]
slow_threshold_seconds = 0.001
strategy = "grouped"         # or "slowest"
group_by = "class"           # or "module"
top_k_groups = 8
profile = true               # package-time profile pass over the shortlist
profile_max_tests = 200
min_package_share = 0.3
skip_extracted = true

[measurement]
improvement_threshold = 0.20   # vs the unchanged code
min_step_improvement = 0.05    # each stacked patch's own step
min_run_seconds = 0.001        # extraction: minimum time per run() call
block_not_recommended = true   # a not_recommended patch review rejects
walltime_repeats = 3

[budget]
max_patches_proposed = 1     # optimization iterations per `run`
max_extraction_turns = 100   # turn cap per LLM conversation (any role)
max_worker_delegations = 4   # delegate_to_worker calls per attempt
max_worker_turns = 20        # model rounds per delegated worker conversation
max_candidate_measures = 2   # deprecated, ignored (candidates are measured after each delegation)
max_extraction_revisions = 1 # worker revisions after the supervisor's harness review
max_extraction_sizing_rounds = 2 # worker rounds to reach min_run_seconds
max_wall_clock_minutes = 15  # checked between iterations
max_attempt_minutes = 0      # hard limit on one attempt's supervisor + worker conversations (0: none)
max_review_turns = 12        # patch review turn cap
max_review_minutes = 10      # patch review time cap
tokens_per_run = 2_000_000

[models]
supervisor = "anthropic/claude-opus-5-5"
worker = "anthropic/claude-haiku-5-5"   # e.g. "ollama/glm-5.2", "openrouter/openai/gpt-5-mini"
# model = "..."                          # shorthand: one spec for both roles
```

## End-to-end local recipe

```sh
WS=$(spinwright prep https://github.com/static-frame/static-frame \
       --workspace ~/sf-ws \
       -r requirements-test.txt)

NID=$(spinwright candidates "$WS" --test-path static_frame/test/unit --nodeids | head -1)
spinwright extract "$WS" --test "$NID"

STEM=$(python -c "from spinwright.extraction.extract import sanitize_test_id; print(sanitize_test_id('$NID'))")
spinwright measure  "$WS" --extraction "$STEM"
spinwright run      "$WS" --extraction "$STEM" --test-path static_frame/test/unit
cat ./spinwright-runs/run_*/PR.md
```

## Evaluating models

`spinwright eval` compares (supervisor, worker) model pairs on a fixed benchmark. See SPEC §20 for the details.

- **A suite** (`evals/suites/<name>/`) pins a target repo commit and carries frozen extraction harnesses, so every pair optimizes identical code.
- **A roster** (`evals/pairs/<name>.toml`) lists the pairs and a fixed judge model, which re-reviews every patch so verdicts are comparable.

```bash
spinwright eval preflight --pairs evals/pairs/ollama-2026-12.toml     # one tool call per model
spinwright eval run-cell --suite evals/suites/sf-2026-12 --case pivot_core_b \
    --pairs evals/pairs/ollama-2026-12.toml --pair glm --out results/pivot_core_b--glm--r1
spinwright eval report results --prices evals/prices.toml --out report
```

The full matrix runs in GitHub Actions. Trigger the **spinwright eval** workflow (`.github/workflows/eval.yml`) with a suite, a roster and a number of repeats. It needs `OLLAMA_API_KEY`, plus `ANTHROPIC_API_KEY` for a Claude judge. To build a new suite when the target moves on, use `spinwright eval freeze <workspace> --suite evals/suites/<new> --name <new> --case NODEID...`. To add an in-the-wild find to an accumulating suite such as `evals/suites/sf-finds`, prep a workspace at the find's extraction commit and run `spinwright eval freeze <workspace> --suite evals/suites/sf-finds --add --case NODEID --note "..."`. Each case pins its own target commit (SPEC §20.1).

## Development

```sh
pip install -e '.[dev]'
pytest                 # fast suite (~30 s); slow tests are deselected
pytest -m slow         # end-to-end pipeline tests with a fake LLM (~65 s)
pytest -m ""           # everything
ruff check && ruff format --check
```

No test calls a real LLM or needs API keys. Run `pytest -m slow` before a
release.

## GitHub Action

Spinwright ships a **reusable workflow**. The
pipeline lives in spinwright; the target repo only needs a ~30-line caller
stub.

### Setup (one-time, in the target repo)

1. Add the API key as a repository secret:
   - `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or
     `OLLAMA_API_KEY` — whichever
     matches the models you'll use (both, if the roles use different providers).
2. Drop the caller stub from
   [`examples/github-action.yml`](./examples/github-action.yml) at
   `.github/workflows/spinwright.yml` in the target repo.
3. The stub's `uses:` is pinned to a release tag (e.g. `@v1.1.0`). The
   workflow at that tag installs the matching spinwright version from PyPI,
   so workflow and package always agree; bump the tag to upgrade.

### Triggering

The workflow is `workflow_dispatch`-only (manual trigger from the Actions
tab). Useful inputs:

| Input | Default | Effect |
|---|---|---|
| `test` | blank | Specific pytest nodeid; blank ⇒ auto-pick (grouped, profiled, random; SPEC §5.1) |
| `test_path` | blank | Repo-relative subtree; scopes BOTH auto-select AND the regression check |
| `requirements` | blank | Repo-relative path to a requirements file, forwarded to `prep -r` |
| `extras` | blank | Comma-separated `[project.optional-dependencies]` extras |
| `supervisor_model` | blank ⇒ config default | e.g. `anthropic/claude-opus-5-5` |
| `worker_model` | blank ⇒ config default | e.g. `anthropic/claude-haiku-5-5`, `ollama/glm-5.2` |
| `model` | blank | one spec for both roles (the two above take precedence) |
| `always_publish` | false | Open a review PR even when no patch clears the gate |
| `format_command` | `ruff format` | Formatter run on spinwright's changes before the PR; use the repo's own entry point if it has one (e.g. `nox -s format`), or `''` to skip |
| `lint_command` | blank | Check-only linter on spinwright's changes (e.g. `ruff check --output-format concise`); findings go to the worker to fix before measuring |

The reusable workflow also accepts `skip_regression` (default **true**, since
full suites are slow and flaky in CI), `ollama_host` (self-hosted Ollama URL;
blank ⇒ Ollama Cloud), `python_version` (default 3.14) and
`spinwright_install_spec`; pass them from the stub's `with:` block if needed.
The Action uses `slow_threshold_seconds = 0.05` for auto-selection.

The workflow runs on `ubuntu-latest` with valgrind, picks up the right API
keys based on the model specs, runs the pipeline, opens a PR via `gh pr create`
when there is a surviving patch (or an `always_publish` review commit), and uploads the per-run artifacts (`PR.md` + `run_summary.json`)
either way.

### Caveats

- **Reusable-workflow secrets aren't conditionally required.** All four
  API-key secrets are declared `required: false`; if the wrong one is set
  for a chosen model, spinwright raises a clear `MissingAPIKeyError` early.
- **`gh pr create` runs from the checkout, not from spinwright.** The
  workflow fetches commits from spinwright's working branch into the
  actions/checkout-authenticated copy, then pushes from there. This keeps
  spinwright out of CI git-auth handling.
- **Running a fork or unreleased code.** Point `uses:` at your fork or ref
  and pass `spinwright_install_spec:
  'git+https://github.com/<owner>/spinwright.git@<ref>'` so the installed
  package matches the workflow. Mixing a newer workflow with an older PyPI
  release breaks: e.g. the `@main` workflow relies on `--always-publish`
  and the `PUBLISH=` line, which 1.0.0 lacks.
