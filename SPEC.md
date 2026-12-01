# Spinwright — SPEC

> A specialized agent that uses an LLM to find performance bottlenecks in Python code and propose targeted improvements as pull requests.

This document describes Spinwright **as built** (v1.1.0, last code change 2026-11-30; this revision 2026-11-30). Design that was planned but not implemented is collected in §18 (Deferred Design) rather than described inline. §19 (Picking This Up) summarizes current status and next steps.

## 1. Overview

Spinwright is a small, purpose-built coding agent. Given a Python repository, it discovers slow pytest tests (or is given one), uses an LLM to extract a test into a clean repeatable `setup/run/verify` harness, measures a baseline, profiles with cProfile, and runs a bounded loop in which an LLM proposes a single edit targeted at a hot function. The orchestrator measures each edit, accepts it if it clears an improvement gate, optionally checks the test suite for regressions, and writes a PR (title + body) bundling the surviving patches.

The orchestrator is plain Python (`spinwright/optimization/`, `spinwright/cli/run.py`, `spinwright/pr/`). It owns the outer loop, budgets, measurement, commits, regression checking and PR assembly. The LLM is used for exactly two kinds of conversation — test extraction and patch proposal — each with a small curated tool set. The LLM can be Anthropic, OpenAI, or Ollama (§4.2).

The motivating target is the static-frame repository, but Spinwright works against any pip-installable pure-Python repository with a pytest-runnable suite. Both `unittest`-style and plain `pytest`-style tests are supported; pytest is the discovery and execution runner.

**Platform:** Linux and macOS. Windows is out of scope. The Callgrind gate is Linux-only (§6.4).

## 2. Goals and Non-Goals

### 2.1 Goals

- Reproduce, in automated form, the manual performance-analysis workflow the author has refined over years.
- Find real performance improvements (≥ 20% reduction in the gate metric for the targeted test — Callgrind instructions on Linux with valgrind, otherwise median wall time) with no correctness regressions in the test suite.
- Produce reviewable, well-documented PRs that a human maintainer can evaluate quickly.
- Accumulate extracted harnesses in a configurable in-repo corpus directory (§13). *(Harnesses are committed, but not yet reused across runs — see §18.)*
- Be runnable both locally and as a GitHub Action.

### 2.2 Non-Goals (v1)

- Multi-language support; Python only.
- Windows support.
- Optimizations requiring new C extensions, Cython, or Rust modules. Pure-Python edits only. Swapping a pure-Python implementation for an already-available stdlib/NumPy/SciPy equivalent is allowed.
- Algorithmic refactors that change public APIs.
- Memory profiling and memory-focused optimization.
- Cross-version Python testing within a single run.
- GPU-related work.
- Multi-test parallel optimization; one test per pipeline run.
- Tests using pytest fixtures (other than `tmp_path`), parametrization, Hypothesis, or unittest `setUp`/`tearDown` with non-trivial state (§5.2).

## 3. High-Level Workflow

Spinwright is a set of CLI commands sharing a *workspace* (a directory holding a clone of the target repo plus its own venv). The full pipeline, as run by the GitHub Action (§12) or by hand:

```
1. spinwright prep <repo>            Clone into <ws>/repo, create <ws>/.venv,
                                     pip install -e the repo (+ extras, + -r files,
                                     + pytest). Create branch spinwright/prep.
2. spinwright candidates <ws>        Run the suite once with --durations=0,
                                     keep tests ≥ slow threshold, AST eligibility
                                     filter, list slowest first. (No LLM.)
3. spinwright extract <ws> --test N  LLM writes <corpus_dir>/<sanitized_id>.py
                                     (setup/run/verify). Orchestrator sanity-runs
                                     it once, writes .NOTES.md, commits.
4. spinwright measure <ws> ...       (optional) Wall time + Callgrind of the harness.
5. spinwright run <ws> --extraction  Optimization loop (§7): measure baseline,
                                     repeat {cProfile → pick focus → LLM proposes
                                     ONE edit → measure → accept+commit or revert}
                                     until a budget stops it. Then optional
                                     regression check (§7.5), then build PR.md and
                                     run_summary.json in the run directory.
6. Publish                           Local mode: PR.md only. github_action mode:
                                     git push + gh pr create. In CI the workflow
                                     itself pushes and opens the PR.
```

If no patch survives, the run reports "no improvements". With `--always-publish`, the best rejected attempt is committed and published as a clearly labeled *review* PR instead (§10.3).

There is no implicit cloning in `extract`/`run`/`measure`/`optimize`; they require a workspace from `prep`. Extractions are always regenerated (no reuse check).

## 4. Architecture

```
spinwright/
├── __init__.py            # __version__
├── config.py              # spinwright.toml schema + loader (§9)
├── platform.py            # Linux/macOS detection
├── run_log.py             # run id, run dir, PR.md + run_summary.json (§14)
├── cli/                   # argparse entrypoint; one module per subcommand
│                          #   prep, candidates, extract, measure, optimize, run
├── extraction/
│   ├── discovery.py       # pytest --durations=0 runner + parser
│   ├── eligibility.py     # AST eligibility rules (§5.2)
│   └── extract.py         # LLM extraction conversation, sanity check, NOTES, commit
├── llm/
│   ├── dispatch.py        # provider-agnostic tool-use conversation loop
│   ├── factory.py         # model-spec routing + API-key resolution
│   └── providers/         # base, anthropic, openai, ollama, openrouter
├── measurement/
│   ├── walltime.py        # timeit autorange driver wrapper
│   ├── callgrind.py       # valgrind two-run subtraction
│   ├── auto_scale.py      # choose N for Callgrind
│   ├── runner.py          # subprocess execution in the target venv
│   └── drivers/           # scripts executed inside the target venv
├── optimization/
│   ├── loop.py            # multi-iteration loop, focus selection, budgets
│   ├── optimize.py        # one iteration: LLM conversation + measure + gate
│   └── regression.py      # post-loop pytest + linear revert / drop-all
├── pr/
│   ├── builder.py         # PR title + body rendering (§10)
│   └── publish.py         # local / github_action publish; review-attempt commit
├── profiling/
│   ├── cprofile.py        # cProfile wrapper + structured summary
│   └── drivers/
├── repo/
│   ├── workspace.py       # workspace create/reuse, git branch, commit identity
│   └── venv.py            # venv creation + installs
└── tools/                 # functions exposed to the LLM (§8)
    ├── registry.py        # tool schemas + bindings per conversation type
    ├── edit.py            # edit_file / write_file, workspace-confined
    ├── source.py          # read_source (qualname → source), test source
    ├── git.py             # diff / revert / commit helpers
    └── process.py         # run_python in the target venv
```

### 4.1 Control Flow

- The **orchestrator** (plain Python) owns the workspace, budgets, baselines, measurement, git commits, regression check, and PR construction. None of these are LLM tools.
- The **LLM** is invoked at two decision points, each a self-contained tool-use conversation driven by `llm.dispatch.run_conversation`:
  1. **Extraction** (`extraction/extract.py`) — rewrite one test as a harness.
  2. **Optimization** (`optimization/optimize.py`) — given a focus function, propose one edit.
- Tool results are sent back to the model as JSON (`json.dumps(indent=2)`), unsummarized. Tool exceptions are returned to the model as `is_error` results rather than aborting.
- Per-conversation turn cap is `budget.max_extraction_turns` (default 100) for both conversation types; `max_tokens` per response is 8192.
- Budgets (tokens, wall clock, iterations) are checked by the loop **between** optimization iterations; an in-flight conversation is not interrupted.

### 4.2 Model Selection

- A single model spec serves all LLM work (extraction + optimization). Default: `claude-opus-4-7`. Override per invocation with `--model` (on `extract`, `optimize`, `run`) or the workflow `model` input; persist in `spinwright.toml` as `[models] model = "..."`.
- **Routing** (`llm/factory.py`):

  | Spec form | Provider | Example |
  |---|---|---|
  | `anthropic/<model_id>` | Anthropic SDK | `anthropic/claude-opus-4-7` |
  | `openai/<model_id>` | OpenAI Chat Completions API | `openai/gpt-4o` |
  | `ollama/<model_id>` | Ollama via OpenAI-compat (`$OLLAMA_HOST/v1`; default Ollama Cloud `https://ollama.com`) | `ollama/kimi-k2.7-code` |
  | `openrouter/<org>/<model>` | OpenRouter via OpenAI-compat (`https://openrouter.ai/api/v1`); everything after the first `/` is the OpenRouter model id | `openrouter/anthropic/claude-sonnet-4.6` |
  | bare `claude-*` / `claude_*` | anthropic (heuristic) | `claude-opus-4-7` |
  | bare `gpt-*` / `o[1-9]…` | openai (heuristic) | `gpt-4o`, `o4-mini` |
  | anything else | `AmbiguousModelSpecError` — use `provider/model` | — |

- **API key resolution** (eager, in `make_provider`):

  | Provider | Env var | Required? |
  |---|---|---|
  | anthropic | `ANTHROPIC_API_KEY` | yes |
  | openai | `OPENAI_API_KEY` | yes |
  | openrouter | `OPENROUTER_API_KEY` (passed explicitly; never falls back to `OPENAI_API_KEY`). Requests carry OpenRouter's optional app-attribution headers (`HTTP-Referer` = spinwright repo URL, `X-OpenRouter-Title: spinwright`). | yes |
  | ollama | `OLLAMA_API_KEY` for Ollama Cloud (default). Setting a non-empty `OLLAMA_HOST` targets a self-hosted server and no key is required (a placeholder is sent). | cloud: yes |

- **Provider abstraction.** All providers normalize to Anthropic-style content blocks (`text` / `tool_use`), Anthropic `stop_reason` vocabulary, and `input_tokens`/`output_tokens` usage. The dispatch loop is provider-agnostic.
- **Caching.** A `cache_control: ephemeral` marker is placed on the system block (which, given Anthropic's prefix ordering, also covers the tool definitions). The OpenAI/Ollama/OpenRouter providers flatten the system prompt and drop the marker.
- **Token accounting.** Per conversation, input/output/cache-read/cache-write tokens are accumulated. Only `input_tokens + output_tokens` of *optimization* conversations count toward `budget.tokens_per_run`; extraction tokens are not counted.

### 4.3 Implementation Language

Spinwright is implemented in **Python 3.11+** (CI tests 3.11–3.14). The load-bearing complexity — AST-level eligibility analysis, driving profilers inside the target interpreter, and editing Python source — is most natural in Python. Pure orchestration (git, valgrind, GitHub) would be equally easy elsewhere, so it does not drive the choice. Supporting non-Python targets would mean making extraction and measurement pluggable; out of scope for v1.

## 5. Test Selection and Extraction

### 5.1 Candidate Selection (`spinwright candidates`)

1. Run the suite once in the workspace venv:
   `python -m pytest --durations=0 -p no:randomly --tb=no -q [<test_path> ...]`
   (`--test-path` values are passed as positional pytest arguments to scope discovery). One invocation both enumerates and times every test that ran. Tests that fail to collect or are skipped don't appear; they can still be targeted explicitly with `extract --test`.
2. Keep call-phase durations ≥ `test_selection.slow_threshold_seconds` (default **0.001 s**; the GitHub Action sets 0.05).
3. Drop tests whose file doesn't exist, then apply the AST eligibility check (§5.2).
4. Print the eligible tests **slowest first** (human table, `--json`, or `--nodeids`; `--limit` default 50). There is no LLM ranking.

Callers pick the test: the GitHub Action takes the first nodeid (`| head -1`). Spinwright does not iterate over multiple candidates within one run.

### 5.2 Eligibility (AST-only)

`extraction/eligibility.py` deterministically rejects a test if any rule fires. There is no LLM second pass; the extraction prompt does allow the LLM to give up if it discovers a hidden blocker.

| Rule | As implemented |
|---|---|
| Fixtures | Any function parameter other than `self`, `cls`, `tmp_path` (even with a default). `*args`/`**kwargs` not checked. |
| Markers | `<x>.mark.<name>` decorators with name in `{parametrize, skip, skipif, skipunless, xfail}`. Other markers (e.g. `usefixtures`) and `from pytest import mark` forms pass. |
| Hypothesis | Module-level `import hypothesis` / `from hypothesis… import`, or a bare `@given` / `@given(...)` decorator. |
| conftest | Module-level `from conftest import …`, `from <pkg>.conftest import …`, or relative `from . import conftest`. Disabled by `eligibility.allow_pure_conftest_imports = true`. |
| Network / subprocess / filesystem | **Call-site, test body only** (helpers not followed). Network: calls resolving under `socket, urllib, urllib3, http, requests, httpx, aiohttp, ftplib, smtplib`. Subprocess: `subprocess.*`. Filesystem: bare `open(...)` only. Module-level imports alone never disqualify. |
| Randomness | Use of `random.*` (incl. `random.Random(...)`) without a `random.seed` call anywhere in the body; any name containing `.random.` (NumPy style) without `np.random.seed` anywhere in the body. |
| unittest lifecycle | `setUp`/`tearDown`/`setUpClass`/`tearDownClass` defined on the test's class are trivial only if every statement is `pass`, `super().<same>()`, or `self.attr = <literal>`. Anything else (including a docstring) → ineligible. Inherited lifecycle methods and `setUpModule` are not inspected. |
| Resolution | Only top-level functions and `Class::method` nodeids resolve; nested classes → `not_found`. |

### 5.3 Extraction (`spinwright extract`)

The extraction conversation (tools: `list_tests`, `get_test_source`, `read_source`, `write_file`, `edit_file`, `run_python` — §8.1) produces:

```
<repo>/<corpus_dir>/<sanitized_id>.py
<repo>/<corpus_dir>/<sanitized_id>.NOTES.md
<repo>/<corpus_dir>/__init__.py           (empty; always ensured)
```

`corpus_dir` defaults to `spinwright` (`[corpus] dir`). `sanitized_id` drops `.py`, strips `[...]` parametrize suffixes, replaces each run of non-alphanumerics with `_`, and joins path and `::` parts with `__`:
`tests/test_foo.py::TestThing::test_bar` → `tests_test_foo__TestThing__test_bar`. So the target's pytest never collects a harness under its default `python_files` patterns, a leading `test_` gets an `sw_` prefix and a trailing `_test` an `_sw` suffix (`test_foo.py::test_bar` → `sw_test_foo__test_bar`). A target with a custom `python_files` (e.g. `*.py`) that collects the corpus dir is not guarded against.

The harness module exposes:

```python
def setup() -> dict:
    """Build inputs and state for run(). Called once per measurement
    session. May seed RNGs. Must be deterministic."""

def run(state: dict) -> None:
    """The hot path under measurement. Called N times. Must not mutate
    `state` in a way that affects subsequent calls. No assertions."""

def verify(state: dict) -> None:
    """Correctness check, called once after the measurement loop.
    Contains the original test's assertions adapted to read from state."""
```

The prompt explicitly encourages the LLM to **scale up input sizes** where obvious, so `run()` spends its time in the target package rather than in harness overhead.

After the conversation, the orchestrator:
1. **Sanity-checks** the harness: `setup → run → verify` once in a subprocess of the target venv (30 s timeout), expecting a `SANITY_OK` marker. On failure nothing is committed (the `.py` is left on disk) and the error is reported. There is no automatic retry.
2. Writes `<sanitized_id>.NOTES.md` with: source nodeid, repo-relative source path, test kind, source commit SHA (workspace HEAD), UTC extraction timestamp, Spinwright version. (`run` parses this back to label the PR.)
3. Commits all three files as `spinwright: extract {nodeid}` with author `spinwright <spinwright@localhost>`.

### 5.4 Reusing Extractions

Not implemented: `extract` always runs the LLM and overwrites. See §18.

## 6. Measurement

Both measurements run the same harness in a **fresh subprocess** of the target venv's Python (no in-process reuse), isolating import/GC state and containing crashes.

### 6.1 Wall Time

`timeit.Timer.autorange` picks N so one repeat takes ≥ 0.2 s, then runs `measurement.walltime_repeats` repeats (default **3**; `measure --repeats` overrides). Reports best, median and stddev (0 when one repeat). `verify(state)` runs once after all repeats.

### 6.2 Callgrind Instructions (Linux)

Valgrind client-request macros need inline assembly, so instead of toggling instrumentation Spinwright uses **two-run subtraction** with `--instr-atstart=yes`:

- Run A: `setup()`, `run(state)` × (N+1), `verify(state)`.
- Run B: `setup()`, `run(state)` × 1, `verify(state)`.
- Per-call instructions = `max((A − B) // N, 0)`. Setup, verify and interpreter start-up cancel out.

**Auto-scaling:** N is chosen so total instructions ≈ `measurement.autoscale_min_instructions` (default 1×10⁹). N is estimated from a one-repeat wall-time probe assuming ~1×10⁹ instructions/second, clamped to [1, 10,000,000]. Each valgrind run has an 1800 s timeout. Only the `summary:` line of the callgrind output is read.

### 6.3 Improvement Gate

`improvement = (baseline − candidate) / baseline` on the gate metric:
- **Callgrind per-call instructions** when the baseline Callgrind measurement succeeded;
- otherwise **median wall time**.

A patch is accepted if `improvement ≥ measurement.improvement_threshold` (default 0.20). Each patch is gated **individually** against a freshly measured baseline of the current HEAD (which includes earlier accepted patches). The PR reports the total from the loop's original baseline to the final state. There is no soft-accept.

### 6.4 Non-Linux and Missing Valgrind

Callgrind is skipped on any non-Linux platform, and on Linux when valgrind is not found (`CallgrindUnavailable`). In both cases the gate silently becomes median wall time at the same threshold. Wall time is noisy (especially in CI), so Linux + valgrind is the authoritative configuration; macOS is for local development and extraction.

### 6.5 Verification of Correctness

If `verify` raises in any measurement run, that measurement is invalid. On the baseline this aborts the loop (`baseline_verify_failed`); on a candidate the patch is rejected and reverted. A driver crash on a candidate is likewise a reject + revert. If Callgrind fails on a candidate after a successful Callgrind baseline, the improvement is uncomputable and the patch is rejected.

### 6.6 Baseline Caching

Not implemented; baselines are re-measured at loop start and at the start of every iteration. See §18.

## 7. The Optimization Loop

`optimization/loop.py` drives repeated single-edit attempts. Search is **breadth-first over hot functions**: each iteration re-profiles and picks the hottest not-yet-explored function. There is no depth-first descent or line-level profiling (§18).

### 7.1 Loop State

- `baseline` wall time and Callgrind result for the original HEAD (for reporting).
- `iterations`: per-iteration records (focus, conversation, diff, measurements, improvement, accepted/rejected reason, commit SHA).
- `explored`: list of `"{filename}:{lineno}:{funcname}"` keys. Every attempted focus is added, accepted or rejected, so no function is selected twice in a run.
- Token and wall-clock spend.

### 7.2 One Iteration

1. Run cProfile on the harness (200 iterations) and select the **focus**: the top-cumtime entry whose file is inside the repo, not in the corpus dir, not a `<module>`/`<lambda>`/comprehension/genexpr frame, and not in `explored`. No candidate → stop (`no_remaining_bottlenecks`).
2. `optimize_once`: measure the current baseline (wall time + Callgrind), then start one LLM conversation with the harness source, baseline numbers, and a `FocusHint` for the chosen function. The prompt is single-shot: the model may profile and read source, then makes **one** edit and ends its turn.
3. The orchestrator takes `git diff` vs HEAD. Untracked files are snapshotted before the conversation; new untracked source files (`.py`, `.pyi`, `.pyx`, `.pxd`, not under `__pycache__` or gitignored) created during it are marked intent-to-add so they appear in the diff as new files. Other stray files (profiler dumps, build output) are ignored. Empty diff → reject.
4. Measure the candidate. Verify failure, crash, uncomputable or below-threshold improvement → reject, `git checkout` all tracked changes, and delete the new files.
5. Otherwise accept: commit the changed and new paths on the workspace branch as `spinwright: optimize {harness}.py (-{X}% {metric})` and record the SHA.

### 7.3 Stopping Conditions

Checked before each iteration (a non-positive limit disables that check):

| `stop_reason` | Trigger | Default |
|---|---|---|
| `max_iterations` | `budget.max_patches_proposed` iterations completed | **1** (single-shot) |
| `token_budget_exhausted` | optimization tokens ≥ `budget.tokens_per_run` | 2,000,000 |
| `wall_clock_exhausted` | elapsed ≥ `budget.max_wall_clock_minutes` (an in-flight iteration may overshoot) | 15 |
| `no_remaining_bottlenecks` | focus selector finds no eligible function | — |
| `infrastructure_error` | cProfile driver fails | — |
| `baseline_verify_failed` | initial baseline `verify` fails | — |

### 7.4 Single-Pass Command

`spinwright optimize` runs exactly one `optimize_once` without a focus hint, loop, regression check or PR. Exit 0 iff the patch was accepted. Useful for iterating on prompts and models.

### 7.5 Suite Regression Check

Runs after the loop in `spinwright run` only when at least one patch was accepted and `--skip-regression` is not given (the GitHub Action skips by default):

1. Run `python -m pytest -p no:randomly --tb=short -q [<test_path> ...]` (1800 s timeout). Green → done.
2. Red → **linear revert**: for each accepted commit, rebuild the branch from the base SHA with every other commit cherry-picked; the first subset that is green wins (one commit dropped).
3. If no single removal restores green → **drop all** accepted commits and reset to base.

Cherry-pick conflicts silently skip that commit. Dropped commits are listed in the PR body.

## 8. Tool Surface

Tools are bound per conversation in `tools/registry.py`. Paths are confined to the workspace. The harness path is closed over by the tools, not passed as a parameter. Results are JSON.

### 8.1 Extraction Conversation

| Tool | Parameters | Purpose |
|---|---|---|
| `list_tests` | `pattern?` (pytest `-k` expr) | List collected tests |
| `get_test_source` | `nodeid` | Test function/method source + location |
| `read_source` | `qualname` | Resolve a qualname (in the target venv) to source + path + line |
| `write_file` | `path`, `content` | Create/overwrite a file |
| `edit_file` | `path`, `old_string`, `new_string` | Exact-match replacement; `old_string` must be unique |
| `run_python` | `code`, `timeout_seconds?` (30) | Run a snippet in the target venv |

### 8.2 Optimization Conversation

| Tool | Parameters | Purpose |
|---|---|---|
| `profile_cprofile` | `iterations?` (default `walltime_repeats × 200`), `include_external?` (false), `exclude_paths?`, `sort_by?` (`tottime`/`cumtime`/`tottime_per_call`/`cumtime_per_call`; default `cumtime`), `limit?` (25) | Profile the harness; structured entries |
| `read_source` | `qualname` | As above |
| `edit_file` | `path`, `old_string`, `new_string` | As above |
| `write_file` | `path`, `content` | As above |
| `run_python` | `code`, `timeout_seconds?` | As above |
| `git_diff` | — | Diff of tracked files vs HEAD (the orchestrator's own diff also includes new source files; §7.2) |
| `git_revert_path` | `path` | `git checkout HEAD -- path` |
| `git_revert_all` | — | Revert all tracked changes |

Edits are not syntax-checked (`compile()`) before measurement; a broken edit surfaces as a driver crash and is rejected. Measurement, commit, regression and PR operations are orchestrator-only.

## 9. Configuration

Configured via a TOML file passed with `--config` (no automatic discovery) plus CLI flags. Unknown sections or keys raise `ValueError`. All keys and their defaults (`spinwright/config.py`):

```toml
[target]
repo_url = ""                  # unused
ref = ""                       # git ref for prep; "" = clone's default HEAD

[corpus]
dir = "spinwright"             # repo-relative harness directory

[test_selection]
slow_threshold_seconds = 0.001
top_k_candidates = 5           # unused
explicit_nodeid = ""           # unused

[eligibility]
allow_pure_conftest_imports = false

[measurement]
improvement_threshold = 0.20
walltime_repeats = 3
callgrind_path = "valgrind"
autoscale_min_instructions = 1_000_000_000

[budget]
tokens_per_run = 2_000_000     # optimization tokens only; <= 0 disables
max_patches_proposed = 1       # optimization iterations; <= 0 disables
max_wall_clock_minutes = 15    # <= 0 disables
max_extraction_turns = 100     # per-conversation turn cap (extraction AND optimization)

[models]
model = "claude-opus-4-7"      # provider/model or bare claude-*/gpt-*/o[1-9]*

[pr]
mode = "local"                 # or "github_action"
base_branch = "main"           # used by github_action mode
branch_prefix = "spinwright/"  # workspace branch is <prefix>prep
```

## 10. PR Format

`pr/builder.py` renders a title and Markdown body; `run` writes `PR.md` as `# {title}\n\n{body}` into the run directory.

### 10.1 Title

```
spinwright / {test_name} / {±delta} / {model_short}
```

`test_name` is the last `::` segment of the source nodeid (or the extraction stem); `delta` is the total gate-metric change rounded to a whole percent (e.g. `-51%`); `model_short` is the model spec without its `provider/` prefix. Variants:

- review attempt: `spinwright / {test} / review {±delta} / {model}`, or `… / review (no measurable change) / …`
- nothing to publish: `spinwright / {test} / no improvements / {model}`

### 10.2 Body

1. `## Summary` — number of patches, affected modules (derived from diff paths), total improvement and which metric gated ("Callgrind instruction count" or "median wallclock"). Notes any patches dropped by the regression check.
2. `## Measurements` — `| Metric | Baseline | After | Δ |` with rows: Callgrind instructions (per call), Wallclock median (µs), Wallclock best (µs), Wallclock stddev (µs).
3. `## Test` — harness path, derived-from nodeid, source commit, and (if the regression check ran) whether the suite was green.
4. `## Bottlenecks and Changes` — per patch: `### Patch {i}: \`{first changed path}\``, the model's final summary, local impact on the gate metric (with wall-time/Callgrind sub-bullets), commit SHA, and a `diff` block truncated to 60 lines.
5. `## Dropped patches` — only when the regression check dropped commits.
6. `## Notes` — `Generated by Spinwright v{version} using {model spec}.` and `Run ID: {run_id}.`

### 10.3 Review PRs (`--always-publish`)

When no patch survives and `--always-publish` is set (and not `--no-pr`), `pick_review_attempt` chooses the rejected iteration with a non-empty diff and the highest improvement, re-applies its diff, and commits it as `spinwright: unaccepted attempt for review ({reason})`. The body is rendered in review form ("tested-but-unaccepted … **Not for merge as-is**", "After (reverted attempt)" column, `**Not accepted:** {reason}` per patch). If no attempt can be applied, only the report is written.

### 10.4 Publish Modes

- `local` (default): no-op beyond writing `PR.md`.
- `github_action`: requires `gh`; `git push -u origin <workspace branch>` then `gh pr create --title … --body-file PR.md --base {pr.base_branch} --head <branch>`. If `gh` is missing or the push fails, falls back to local with a recorded reason.

The reusable GitHub workflow uses `local` mode and does the push/PR itself (§12.3).

## 11. CLI

```
spinwright <command> ...

spinwright prep <repo> [-w PATH] [--ref REF] [--extras A,B] [-r FILE]... [--config F]
spinwright candidates <ws> [--test-path P]... [--json | --nodeids] [--limit 50] [--config F]
spinwright extract <ws> --test NODEID [--model SPEC] [--config F]
spinwright measure <ws> --extraction NAME [--repeats K] [--json] [--config F]
spinwright optimize <ws> --extraction NAME [--model SPEC] [--config F]
spinwright run <ws> --extraction NAME [--model SPEC] [--config F]
               [--skip-regression] [--test-path P]... [--no-pr] [--always-publish]
               [--runs-dir ./spinwright-runs]
```

- `<repo>` is a local path or git URL. `prep` prints only the workspace path on stdout (progress on stderr), suitable for `WS=$(spinwright prep …)`. Without `-w` a `mkdtemp` directory is used; with `-w` the directory must be empty or absent. Workspaces are never deleted by Spinwright.
- `<ws>` must be an existing prep'd workspace (`<ws>/repo/.git` and `<ws>/.venv`); other commands never clone implicitly.
- `--extraction NAME` accepts the stem (`tests_test_foo__test_bar`), `NAME.py`, or `<corpus_dir>/NAME.py`.
- `run` prints machine-readable trailers on stdout for CI:
  - `RUN_DIR=<path>`
  - `SURVIVING_PATCHES=<n>`
  - `PUBLISH=1|0` — 1 if there are surviving patches or a review attempt was committed.
- Exit codes: `run` returns 1 when no patches survive and no `--always-publish` review commit was made, or when the regression check failed; else 0 (a published review PR is a success). `optimize` returns 0 iff the patch was accepted.

## 12. GitHub Action

| File | Purpose |
|---|---|
| `.github/workflows/optimize.yml` | Reusable pipeline (`workflow_call`). |
| `examples/github-action.yml` | Caller stub for target repos (`workflow_dispatch`), calling `uses: <owner>/spinwright/.github/workflows/optimize.yml@<ref>`. |
| `.github/workflows/ci.yml` | Spinwright's own CI (below). |

Target repos copy the stub to `.github/workflows/spinwright.yml` and pin `@ref`; the pipeline itself is versioned with Spinwright.

### 12.1 Secrets

`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY` (all optional; supply the one the model spec needs — `make_provider` names any missing variable). `GITHUB_TOKEN` is used as `GH_TOKEN` for `gh pr create`. Job permissions: `contents: write`, `pull-requests: write`; `ubuntu-latest`, 90-minute timeout.

### 12.2 Inputs (`optimize.yml`)

| Input | Default | Purpose |
|---|---|---|
| `test` | `""` | Explicit nodeid; skips auto-selection. |
| `test_path` | `""` | Scopes both candidate discovery and the regression check. |
| `requirements` | `""` | Repo-relative requirements file for `prep -r`. |
| `extras` | `""` | Extras for the editable install. |
| `skip_regression` | `true` | Skip the post-loop suite run (CI suites are slow/flaky). |
| `always_publish` | `false` | Publish a review PR when nothing is accepted (§10.3). |
| `model` | `""` | Model spec; blank ⇒ Spinwright default. |
| `ollama_host` | `""` | Self-hosted Ollama base URL; blank ⇒ Ollama Cloud. |
| `python_version` | `"3.14"` | Python for the job. |
| `spinwright_install_spec` | `"spinwright==<version>"` | `pip install` argument. Defaults to the PyPI release matching the workflow's version (kept equal to `spinwright.__version__` by a test); override with `git+https://…@ref` for forks or unreleased code. |

The example stub exposes `test`, `test_path`, `requirements`, `extras`, `model`, `always_publish`, and pins the install spec to a git URL.

### 12.3 Pipeline

1. Checkout target repo (`fetch-depth: 0`).
2. Set up Python (`python_version`).
3. `apt-get install valgrind` (so the gate is Callgrind, not noisy wall time).
4. `pip install <spinwright_install_spec>`.
5. Write `/tmp/spinwright.toml`: `[pr] mode="local"`, `base_branch=<repo default branch>`, `branch_prefix="spinwright/"`; `[corpus] dir="spinwright"`; `[test_selection] slow_threshold_seconds=0.05`.
6. `spinwright prep $GITHUB_WORKSPACE --workspace /tmp/sw-ws` (+ requirements/extras).
7. Choose nodeid: `test` input, else `spinwright candidates … --nodeids | head -1`; fail if none.
8. `spinwright extract`.
9. Compute the extraction stem with `sanitize_test_id`.
10. `spinwright run --runs-dir $GITHUB_WORKSPACE/spinwright-runs` (+ model, test_path, skip_regression, always_publish), teeing output and grepping `RUN_DIR`, `SURVIVING_PATCHES`, `PUBLISH`. Never fails the job.
11. If `PUBLISH == 1`: fetch `spinwright/prep` from the workspace into the checkout as `spinwright/auto-${{ github.run_id }}`, push, and `gh pr create` with the title taken from PR.md's H1 and `--body-file PR.md`.
12. Upload the run directory as artifact `spinwright-run-${{ github.run_id }}` (always, if a run dir exists).
13. Report status.

### 12.4 Spinwright CI (`ci.yml`)

On PRs, pushes to `main`, and releases: pytest on ubuntu-22.04 and macos-15 × Python 3.11/3.12/3.13/3.14; `ruff check` + `ruff format --check` and `python -m build` on ubuntu/3.14; publish to PyPI on release (`PYPI_TOKEN`).

## 13. Persistent Artifacts in the Target Repo

Committed under `{corpus_dir}` on the workspace branch:

```
{corpus_dir}/
├── __init__.py                 # empty
├── <sanitized_id>.py           # harness
└── <sanitized_id>.NOTES.md     # provenance metadata
```

Accepted optimization patches are committed on the same branch. Harnesses are meant to be invoked only by Spinwright's drivers; their names avoid pytest's default collection patterns (§5).

## 14. Logging and Observability

Each `run` creates `<runs_dir>/<run_id>/` (default `./spinwright-runs/`), with `run_id = run_YYYYMMDDTHHMMSS_<microseconds>`, containing:

- `PR.md` — title + body (written whenever a PR draft is built, i.e. unless `--no-pr`).
- `run_summary.json` — `spinwright_version`, `run_id`, the full loop result (baseline, iterations with embedded LLM conversations, stop reason, tokens spent, explored), regression result, `pr {title, accepted_count, dropped_count}`, and metadata (workspace, extraction, branch, base SHA).

Progress is logged to stderr. Raw profiler and callgrind outputs are written to temp directories and not retained.

## 15. Failure Modes and Recovery

| Failure | Behavior |
|---|---|
| Repo install failure | `CalledProcessError` propagates; pip output is captured, so the message is terse. |
| No eligible candidates | `candidates` prints none; the Action fails at "choose nodeid". |
| Extraction fails sanity check | Not committed; error reported; no retry. |
| Baseline `verify` fails | Loop stops (`baseline_verify_failed`); no PR content. |
| Candidate crash / verify failure | Patch rejected and reverted; loop continues. |
| Callgrind unavailable | Falls back to wall-time gate. |
| cProfile driver failure | Loop stops (`infrastructure_error`). |
| Suite regression | Linear revert, else drop all (§7.5). |
| Budget exhaustion | Loop stops; accepted patches proceed to regression + PR. |
| `gh` missing / push fails (github_action mode) | Falls back to local; PR.md remains in the run dir. |

## 16. Open Questions

1. `slow_threshold_seconds` needs per-repo tuning (code default 0.001, Action 0.05); consider top-P% by duration instead of an absolute threshold.
2. Should the agent read `git log` / `git blame` on hot functions to inform reasoning?
3. Is `max_patches_proposed = 1` (single-shot) the intended default, or a cost-saving setting from model evaluation? It makes `explored` and multi-patch stacking effectively unused.
4. Should extraction tokens count against `tokens_per_run`?
5. Should the wall-time fallback gate use the same 20% threshold as Callgrind, given its noise?

## 17. Milestones

1. **M1 — Extraction & measurement. ✅** Workspace/venv, AST eligibility, LLM extraction with sanity check, wall-time measurement; `prep`, `candidates`, `extract`, `measure`.
2. **M2 — Single-shot optimization. ✅** Callgrind via two-run subtraction with auto-scaling, wired into the gate (Callgrind when available, else median wall time); cProfile tool; `optimize`.
3. **M3 — Loop + regression check. ✅ (BFS)** Multi-iteration loop with focus hints and `explored`, token / wall-clock / iteration budgets, linear-revert-or-drop-all regression check; `run`.
4. **M4 — PR assembly. ✅** Title/body rendering, run directory with `PR.md` + `run_summary.json`, local and github_action publish modes, `--no-pr`, `--runs-dir`, `--always-publish` review PRs.
5. **M5 — GitHub Action. ✅** Reusable workflow + caller stub, CLI trailers, multi-provider model selection (Anthropic / OpenAI / Ollama Cloud; OpenRouter added in 1.1.0), PyPI publishing via CI.
6. **M6 — Hardening. Not started.** Structured per-turn logging, per-model token accounting, extraction reuse and baseline caching, failure-mode polish (install errors, retries), restoring integration tests.

## 18. Deferred Design

Designed at the outset but not built. Retained as direction, not commitment.

- **Depth-first descent.** Use `line_profiler` on the focus function; if the hottest line calls into the target package, descend (push a focus stack); if plain Python, propose a patch; else pop. Needs `profile_line`, and possibly `profile_pyinstrument` and a Callgrind call-graph tool (`profile_callgrind_graph`).
- **LLM candidate ranking.** Pass eligible tests (name, docstring, source) to the LLM to rank likely-hot candidates; iterate through the top K (`test_selection.top_k_candidates`) until one yields an accepted patch.
- **LLM eligibility pass.** Second-pass check for issues AST can't judge (randomness in helpers, borderline setUp methods); also extend AST rules to follow helpers and cover `pathlib`/`os`/`shutil` I/O.
- **Extraction reuse.** Skip re-extraction when `<sanitized_id>.py` exists and the recorded source SHA (per test file, not repo HEAD) matches.
- **Baseline caching.** `{corpus_dir}/.spinwright/baselines.json` keyed by `(extraction_blob_sha, target_source_sha)`.
- **Bottleneck history.** `{corpus_dir}/.spinwright/bottleneck_history.json` to skip previously optimized/failed functions whose source hasn't changed; also record repeatedly failing extractions.
- **Corpus README.** Generated `{corpus_dir}/README.md` explaining the directory.
- **Regression bisect.** Binary search over accepted patches when no single revert restores green (currently drop-all).
- **Model tiering & summarization.** Separate models for classification and reasoning; a small model summarizing large tool outputs.
- **Observability.** JSONL log of every LLM turn, tool call and measurement; per-model token usage; retain raw profiler output in the run dir; a `spinwright report <run_id>` command.
- **Additional tools.** `list_callers(qualname)`; syntax-checking edits with `compile()` before measuring.
- **Soft-accept** (stacking sub-threshold patches until they jointly cross 20%) — considered and **rejected**; each patch must clear the gate alone.

## 19. Picking This Up

*Written 2026-11-30, after ~5 months away.*

### Where things stand

- **Version 1.1.0** (1.0.0 was released to PyPI 2026-06-18) with M1–M5 complete. The pipeline works end to end locally and as a reusable GitHub Action against static-frame.
- **Tests:** 247 passed, 1 skipped (`pytest -q`, ~80 s). Thirteen slow/LLM-calling tests in `tests/test_optimize.py`, `tests/test_cli_optimize.py`, `tests/test_cli_run.py` and `tests/test_loop.py` are commented out, so the LLM paths have no automated coverage.
- **Effective behavior is single-shot:** `max_patches_proposed = 1` (previously 10) and a 15-minute wall clock mean a typical `run` is one focus → one edit → one gate decision. The multi-iteration machinery exists but isn't exercised by default.
- **Recent work was model evaluation** (see `notes.txt`): running the pipeline on static-frame tests with `anthropic/claude-opus-4-8` and Ollama Cloud models (`kimi-k2.7-code`, `glm-5.2`, `minimax-m3`; `nemotron-3-super` failed on context length). One result integrated (`test_type_blocks_group_d`), several tests still being evaluated, and one (`test_frame_assign_apply_element_a`) where repeated attempts found nothing. These results live only in notes and PRs; there is no structured record.
- The default model string (`claude-opus-4-7`) predates the models now being evaluated.

### Suggested next steps

1. ~~**Fix issues found while reconciling this SPEC.**~~ Done 2026-11-30:
   - Harness names avoid pytest's default `test_*.py` / `*_test.py` patterns (`sw_` prefix / `_sw` suffix; §5).
   - New source files created by the agent are included in the gated diff and commit, and deleted on reject (§7.2).
   - `explored` records every attempted focus, accepted or not (§7.1).
   - `run` exits 0 after publishing an `--always-publish` review PR; the unused `--verbose`/`--quiet` flags were removed (§11).
   - `examples/github-action.yml` and `optimize.yml` now describe Ollama Cloud as the default (`OLLAMA_API_KEY` required) and show `ollama_host` for self-hosted servers.
2. ~~**Reconcile README with the code.**~~ Done 2026-11-30: defaults (slow threshold, patches, extraction turns, wall-time repeats, budgets), `--always-publish`/`--runs-dir`/exit codes, Action inputs, the stem recipe, and the stale `OWNER` placeholder (also in the example stub).
3. **Restore the LLM/integration tests** behind a pytest marker (e.g. `-m llm`, excluded by default) instead of commented-out code, so they can be run deliberately before releases.
4. **Make model evaluation systematic** (M6 logging): per-turn JSONL logs, per-model token and cost accounting, retained profiler output, and a small script or `report` command that tabulates runs by model × test. This turns the `notes.txt` experiments into comparable data and informs the default model.
5. **Reduce cost per run:** extraction reuse keyed on the test file's SHA, baseline caching, and counting extraction tokens against the budget.
6. **Revisit loop defaults** once per-model data exists: `max_patches_proposed`, wall clock, and whether the wall-time fallback should use a stricter threshold.
7. **Improve search quality:** line_profiler-driven depth-first descent (§18), then LLM candidate ranking with iteration over the top K candidates.
8. ~~**Release hygiene.**~~ Done 2026-11-30: 1.0.0 was already on PyPI, but the `@main` workflow needs features added after it (`--always-publish`, `PUBLISH=`). Bumped to 1.1.0; the workflow's default install spec is pinned to `spinwright==1.1.0` (a test keeps it equal to `__version__`), and the example stub pins `uses: …@v1.1.0` with no git-URL install. Releasing 1.1.0 (tag `v1.1.0` + GitHub release, which triggers the PyPI publish) completes it.
