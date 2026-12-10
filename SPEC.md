# Spinwright — SPEC

> A specialized agent that uses an LLM to find performance bottlenecks in Python code and propose targeted improvements as pull requests.

This document describes Spinwright **as built** (v1.1.0, last code change 2026-11-30; this revision 2026-11-30). Design that was planned but not implemented is collected in §18 (Deferred Design) rather than described inline. §19 (Picking This Up) summarizes current status and next steps.

## 1. Overview

Spinwright is a small, purpose-built coding agent. Given a Python repository, it discovers slow pytest tests (or is given one), uses LLMs to extract a test into a clean repeatable `setup/run/verify` harness, measures a baseline, profiles with cProfile, and runs a bounded loop in which a supervisor model directs a worker model to make a single edit targeted at a hot function. The orchestrator measures each edit, accepts it if it clears an improvement gate, has the supervisor write an advisory review of its trade-offs, optionally checks the test suite for regressions, and writes a PR (title + body) bundling the surviving patches.

The orchestrator is plain Python (`spinwright/optimization/`, `spinwright/cli/run.py`, `spinwright/pr/`). It owns the outer loop, budgets, measurement, commits, regression checking and PR assembly. LLMs play two roles (§4.2): a **supervisor** (strong model) that analyzes, directs, and reviews, and a **worker** (cheap model) that writes code and runs tools. They take part in four kinds of conversation — harness writing (worker), harness review (supervisor), optimization (supervisor delegating to worker conversations), and patch review (supervisor) — each with a small curated tool set. Each role can use Anthropic, OpenAI, OpenRouter, or Ollama.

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
- Memory-focused optimization. (Peak memory per `run()` call is *measured* and weighed by the supervisor's review, §6.1/§7.6, but is not a gate.)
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
                                     filter, group by class, profile the top
                                     groups for package time, random order. (No LLM.)
3. spinwright extract <ws> --test N  Worker writes <corpus_dir>/<sanitized_id>.py
                                     (setup/run/verify). Orchestrator sanity-runs
                                     it; supervisor reviews it (worker revises if
                                     asked); writes .NOTES.md, commits.
4. spinwright measure <ws> ...       (optional) Wall time + Callgrind of the harness.
5. spinwright run <ws> --extraction  Optimization loop (§7): measure baseline,
                                     repeat {cProfile → pick focus → supervisor
                                     delegates ONE edit to the worker → measure →
                                     supervisor review → accept+commit or revert}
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
├── envfile.py             # built-in ./.env loader (§4.2)
├── platform.py            # Linux/macOS detection
├── run_log.py             # run id, run dir, PR.md + run_summary.json (§14)
├── cli/                   # argparse entrypoint; one module per subcommand;
│                          #   _models.py resolves --supervisor/--worker/--model
│                          #   prep, candidates, extract, measure, optimize, run
├── extraction/
│   ├── discovery.py       # pytest --durations=0 runner + parser
│   ├── eligibility.py     # AST eligibility rules (§5.2)
│   └── extract.py         # worker extraction, sanity check, supervisor review, NOTES, commit
├── llm/
│   ├── dispatch.py        # provider-agnostic tool-use conversation loop
│   ├── factory.py         # model-spec routing, API-key resolution, ModelRoles
│   └── providers/         # base, anthropic, openai, ollama, openrouter
├── measurement/
│   ├── walltime.py        # timeit autorange driver wrapper
│   ├── callgrind.py       # valgrind two-run subtraction
│   ├── auto_scale.py      # choose N for Callgrind
│   ├── runner.py          # subprocess execution in the target venv
│   └── drivers/           # scripts executed inside the target venv
├── optimization/
│   ├── loop.py            # multi-iteration loop, focus selection, budgets
│   ├── optimize.py        # one iteration: supervisor + delegated workers, measure, gate
│   ├── review.py          # advisory supervisor reviews (patch, harness)
│   └── regression.py      # post-loop pytest + linear revert / drop-all
├── pr/
│   ├── builder.py         # PR title + body rendering (§10)
│   └── publish.py         # local / github_action publish; review-attempt commit
├── evals/               # model-pair evals: suite, cell, report, freeze, preflight (§20)
├── profiling/
│   ├── cprofile.py        # cProfile wrapper + structured summary
│   ├── analysis.py        # line_profile / call_graph / sampling_profile (supervisor tools)
│   ├── battery.py         # the analysis battery (focus + candidate snapshots)
│   └── drivers/           # run in the target venv; _sw_common.py shared helpers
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
- **LLMs** are invoked at these points, each a self-contained tool-use conversation driven by `llm.dispatch.run_conversation`:
  1. **Extraction** (`extraction/extract.py`) — the worker rewrites one test as a harness; after the sanity check the supervisor reviews it (`optimization/review.py`), and the worker may revise (§5.3).
  2. **Optimization** (`optimization/optimize.py`) — given a focus function, the supervisor analyzes and calls `delegate_to_worker`; each call runs a separate worker conversation that edits and sanity-checks (§7.2).
  3. **Patch review** (`optimization/review.py`) — the supervisor judges a measured patch (§7.6).
- Tool results are sent back to the model as JSON (`json.dumps(indent=2)`), unsummarized. Tool exceptions are returned to the model as `is_error` results rather than aborting.
- Per-conversation turn cap is `budget.max_extraction_turns` (default 100), except delegated optimization-worker conversations, which are capped at `budget.max_worker_turns` (default 20) model rounds; `max_tokens` per response starts at 8192. A reply that hits the cap is dropped (never replayed) and the turn is retried with the cap doubled, up to 32,768 (`run_conversation(max_tokens_ceiling=…)`). Reasoning models count hidden thinking inside the cap: on 2026-12-04, `glm-5.4` spent a whole 8,192-token reply on reasoning with no visible output, and the supervisor conversation ended before delegating anything. A reply truncated at the ceiling is retried once more at the ceiling, with an orchestrator note (in the last tool result or text block) to keep reasoning short and reply directly; a second truncation ends the conversation. On 2026-12-07, 3 of the 6 glm-5.4-supervised eval cells ended this way at 32,768; in the next run the note rescued 3 of 5 truncations. Retries don't count against `max_turns` (they once used up a 12-turn review's last two turns, so it never submitted). With `require_tool` (patch reviews: `submit_review`), a model that ends its turn without calling that tool is asked once more. Patch reviews are capped at `budget.max_review_turns` (default 12) and `max_review_minutes` (10). `run_conversation` also takes a `deadline` (no request is sent after it; `stop_reason = "deadline"`) and a `wrap_up_note`, appended once to the last tool result when at most `wrap_up_turns` requests or `wrap_up_seconds` remain (§20.4, Time limits).
- Budgets (tokens, wall clock, iterations) are checked by the loop **between** optimization iterations; an in-flight conversation is not interrupted.

### 4.2 Model Selection

- **Two roles**, each any model spec (`ModelConfig` in `config.py`; `ModelRoles` in `llm/factory.py`):

  | Role | Used for | Default |
  |---|---|---|
  | supervisor | optimization analysis + delegation, harness review, patch review | `anthropic/claude-opus-5-5` |
  | worker | harness writing/revision, delegated optimization tasks (edits, `run_python`, profiling) | `anthropic/claude-haiku-5-5` |

  Resolution per role: `--supervisor-model` / `--worker-model` > `--model` (both roles) > `[models] supervisor` / `worker` > `[models] model` (both) > default. The same precedence applies to the workflow inputs `supervisor_model`, `worker_model`, `model`. `make_roles` builds both providers eagerly (one shared instance when the specs match), so a missing key for either role fails before any work.
- **Routing** (`llm/factory.py`):

  | Spec form | Provider | Example |
  |---|---|---|
  | `anthropic/<model_id>` | Anthropic SDK | `anthropic/claude-opus-5-5` |
  | `openai/<model_id>` | OpenAI Chat Completions API | `openai/gpt-5-mini` |
  | `ollama/<model_id>` | Ollama via OpenAI-compat (`$OLLAMA_HOST/v1`; default Ollama Cloud `https://ollama.com`) | `ollama/kimi-k2.7-code` |
  | `openrouter/<org>/<model>` | OpenRouter via OpenAI-compat (`https://openrouter.ai/api/v1`); everything after the first `/` is the OpenRouter model id | `openrouter/anthropic/claude-sonnet-4.6` |
  | bare `claude-*` / `claude_*` | anthropic (heuristic) | `claude-haiku-5-5` |
  | bare `gpt-*` / `o[1-9]…` | openai (heuristic) | `gpt-5-mini`, `gpt-4o` |
  | anything else | `AmbiguousModelSpecError` — use `provider/model` | — |

- **API key resolution** (eager, in `make_provider`). Keys come from the process environment. At CLI startup, `spinwright/envfile.py` loads `./.env` (current directory) with a built-in parser, setting only variables not already present (so real env vars and CI secrets win) and logging the loaded key names, never values, to stderr. Syntax: `KEY=value`, optional `export`, `#` comments, single quotes (verbatim) and double quotes (`\n \t \" \\` escapes); no interpolation or multi-line values; unparseable lines are skipped with a warning naming only their line numbers.

  | Provider | Env var | Required? |
  |---|---|---|
  | anthropic | `ANTHROPIC_API_KEY` | yes |
  | openai | `OPENAI_API_KEY` | yes |
  | openrouter | `OPENROUTER_API_KEY` (passed explicitly; never falls back to `OPENAI_API_KEY`). Requests carry OpenRouter's optional app-attribution headers (`HTTP-Referer` = spinwright repo URL, `X-OpenRouter-Title: spinwright`). | yes |
  | ollama | `OLLAMA_API_KEY` for Ollama Cloud (default). Setting a non-empty `OLLAMA_HOST` targets a self-hosted server and no key is required (a placeholder is sent). | cloud: yes |

- **Provider abstraction.** All providers normalize to Anthropic-style content blocks (`text` / `tool_use`), Anthropic `stop_reason` vocabulary, and `input_tokens`/`output_tokens` usage. The dispatch loop is provider-agnostic. The OpenAI provider sends the output cap as `max_completion_tokens` (OpenAI's reasoning models — gpt-5*, o-series — reject `max_tokens`); the Ollama and OpenRouter subclasses send `max_tokens`. A truncated reply (`finish_reason="length"`) maps to `max_tokens` even if it carries a (possibly half-written) tool call, so it is never executed.
- **Caching.** A `cache_control: ephemeral` marker is placed on the system block (which, given Anthropic's prefix ordering, also covers the tool definitions). The OpenAI/Ollama/OpenRouter providers flatten the system prompt and drop the marker.
- **Token accounting.** Per conversation, input/output/cache-read/cache-write tokens are accumulated. `input_tokens + output_tokens` of every *optimization-phase* conversation — supervisor, each worker delegation, and the patch review — count toward `budget.tokens_per_run`; `LoopResult` also reports `supervisor_tokens` (incl. reviews) and `worker_tokens`. Extraction tokens are not counted.

### 4.3 Implementation Language

Spinwright is implemented in **Python 3.11+** (CI tests 3.11–3.14). The load-bearing complexity — AST-level eligibility analysis, driving profilers inside the target interpreter, and editing Python source — is most natural in Python. Pure orchestration (git, valgrind, GitHub) would be equally easy elsewhere, so it does not drive the choice. Supporting non-Python targets would mean making extraction and measurement pluggable; out of scope for v1.

## 5. Test Selection and Extraction

### 5.1 Candidate Selection (`spinwright candidates`)

1. Run the suite once in the workspace venv:
   `python -m pytest --durations=0 -p no:randomly --tb=no -q [<test_path> ...]`
   (`--test-path` values are passed as positional pytest arguments to scope discovery). One invocation both enumerates and times every test that ran. Tests that fail to collect or are skipped don't appear; they can still be targeted explicitly with `extract --test`.
2. Keep call-phase durations ≥ `test_selection.slow_threshold_seconds` (default **0.001 s**; the GitHub Action sets 0.05).
3. Drop tests whose file doesn't exist, then apply the AST eligibility check (§5.2).
4. Order the eligible tests by `test_selection.strategy` (`--strategy`):
   - **`grouped` (default).** The slowest single tests are often slow for reasons unrelated to library performance (building test data, I/O, sleeps), and always picking them re-targets the same few tests. Instead:
     1. Skip tests that already have a harness in the corpus (`skip_extracted`, default true).
     2. Group the rest by test class (`group_by = "class"`; module-level tests by file) or by module (`"module"`). A group's score is its total slow-test time, so it marks a slow *area*, not one outlier. Keep the top `top_k_groups` (8).
     3. Shortlist up to `profile_max_tests` (200) tests from those groups, round-robin, slowest first within each group.
     4. **Profile pass** (`profile`, default true; `--no-profile`). Run the shortlist once under a spinwright pytest plugin (`extraction/drivers/sw_package_time.py`, loaded with `-p`, stdlib + pytest only) that wraps each test's call phase in `cProfile`. A test's *package time* is the cumulative time of calls into package code made from outside it, so C and third-party code the package calls counts too. The profiler's timer is process CPU time and the share divides by wall time, so time blocked on I/O, sleeps or worker processes counts against a test. Package code is a `.py` file under the repo that is not in site-packages, a test file (`test_*.py`, `*_test.py`, `conftest.py`, or under a `test`/`tests`/`testing` dir) or the corpus. Drop tests whose package share is below `min_package_share` (0.3). If none pass, the filter is ignored; if the pass fails, the shortlist is ordered without profile data (a warning, never an abort).
     5. **Random order:** pick a group uniformly among those with tests left, then a test within it weighted by package time (duration when unprofiled); repeat. The seed is printed to stderr and in `--json`; `--seed N` reproduces an order.
   - **`slowest`:** eligible tests, slowest first (the original behavior).
5. Print (human table, `--json`, or `--nodeids`; `--limit` default 50). The human table shows the top groups, the ordered picks with package share, and what was dropped. There is no LLM ranking.

Callers pick the test: the GitHub Action takes the first nodeid (`| head -1`), so with `grouped` each auto run lands on a different slow area. Spinwright does not iterate over multiple candidates within one run.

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

The **worker** model's extraction conversation (tools: `list_tests`, `get_test_source`, `read_source`, `write_file`, `edit_file`, `run_python` — §8.1) produces:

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

**Minimum size.** One `run()` call must take at least `measurement.min_run_seconds`. The default is 0.001 (1 ms); the prompt asks for roughly 1–20 ms and well under a second.
- **Why:** below that, timings are dominated by call overhead, and patches that help at realistic sizes can't show. Example: static-frame's first CI review PR was on a ~0.16 ms harness.
- **How the worker is told to reach it:** enlarge the inputs the test builds, keeping the data's shape and dtypes. Looping over several distinct inputs is acceptable only for inherently small operations. The worker also times a few `run()` calls itself during its sanity check.

After the conversation, the orchestrator:
1. **Sanity-checks** the harness: `setup → run → verify` once in a subprocess of the target venv (30 s timeout), expecting a `SANITY_OK` marker. On failure nothing is committed (the `.py` is left on disk) and the error is reported. There is no automatic retry.
2. **Sizing.**
   - **Measurement:** the orchestrator times `run()` with the gate's timeit driver (`walltime.measure`, one repeat).
   - **Too short:** the worker gets a sizing conversation (same tools) with the measured time and a suggested scale factor, then a new sanity check and timing. That repeats up to `budget.max_extraction_sizing_rounds` rounds (default 2).
   - **Rollback:** a sizing round that fails the sanity check is rolled back to the last passing harness.
   - **Still too short after the limit:** the harness is committed anyway.
   - **Recording:** the per-call time is recorded on `ExtractionResult.run_seconds` and in `NOTES.md` ("run() per call: … (minimum 1 ms; sizing rounds: N)", flagged when it's still below the minimum).
3. **Supervisor review** (advisory; `review.review_extraction`): the supervisor sees the original test source and the harness (it may `read_source`) and calls `submit_extraction_review` with `approve` or `revise` + feedback, checking fidelity (same code paths, real work in `run()`, original assertions kept in `verify()`, deterministic `setup()`, sensible scale-up, no state mutation across calls). On `revise`, the worker gets a revision conversation with the feedback (same tools), followed by a new sanity check and review, up to `budget.max_extraction_revisions` rounds (default 1). A revision that fails the sanity check (or deletes the file) is rolled back to the last passing harness and the loop stops. The final verdict does not block the commit. A review that errors or never calls the submit tool is recorded as `error` / `unknown`.
4. Writes `<sanitized_id>.NOTES.md` with: source nodeid, repo-relative source path, test kind, source commit SHA (workspace HEAD), UTC extraction timestamp, Spinwright version, worker and supervisor specs, and a "Supervisor review" section (final verdict, revision rounds, feedback). (`run` parses the nodeid back to label the PR.)
5. Commits all three files as `spinwright: extract {nodeid}` with author `spinwright <spinwright@localhost>`.

### 5.4 Reusing Extractions

Not implemented: `extract` always runs the LLMs and overwrites. See §18.

## 6. Measurement

Both measurements run the same harness in a **fresh subprocess** of the target venv's Python (no in-process reuse), isolating import/GC state and containing crashes.

### 6.1 Wall Time

`timeit.Timer.autorange` picks N so one repeat takes ≥ 0.2 s, then runs `measurement.walltime_repeats` repeats (default **3**; `measure --repeats` overrides). Reports best, median and stddev (0 when one repeat). After the timed repeats, one more `run(state)` call runs under `tracemalloc` to record **peak memory per call** (`peak_memory_bytes`: peak bytes allocated during the call; Python and NumPy allocations are traced). It is reported in the CLI, the PR measurements table, and to the patch reviewer, but is not part of the gate. `verify(state)` runs once at the end.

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

The reference is the **unchanged code**, so stacked patches count together (decided 2026-12-02). The rule depends on whether earlier accepted patches are already applied:
- **Nothing stacked** (the usual case, e.g. the first patch of a run): accept if `improvement ≥ measurement.improvement_threshold` (default 0.20) against this attempt's baseline, which *is* the unchanged code.
- **Stacked** (earlier accepted patches are applied), both must hold:
  - **Total:** the improvement against the unchanged code is `≥ improvement_threshold`.
  - **Step:** this patch's own improvement against the state before it is `≥ measurement.min_step_improvement` (default 0.05).

  The step floor stops a near-zero change riding on earlier gains. Complementary patches still count: e.g. a −17% patch on top of an accepted −21% one.

**What "unchanged code" means** (`optimization/reference.py`): the newest commit on HEAD's first-parent history not authored by spinwright. All spinwright commits use `spinwright@localhost`. In CI that's the checked-out commit. In a workspace reused across runs, it's the commit below every accepted patch, extraction commit and revert.
- **When it's measured separately:** only if HEAD has code changes since that commit, outside the corpus dir. The extraction is then measured once per `optimize` / `run` invocation, in a temporary `git worktree` of that commit, with the corpus dir copied in.
- **Fallback:** if that fails (e.g. the old code can't import, or `verify` fails), the gate falls back to the attempt's baseline and says so in the progress log.
- **Within a `run` loop that started on unchanged code:** the loop's initial baseline is the reference once a patch has been accepted.

**What gets reported:**
- `OptimizationResult.total_improvement` and `reference_label`, set when stacked.
- Candidate snapshots (§7.2) include a `vs_unchanged_code` block and the step floor.
- The supervisor prompt explains the stacked rule.
- Commit messages add `; -Y% vs unchanged code`.

The PR still reports the total from the loop's original baseline to the final state.

**Where stacking happens:**
- **In the GitHub Action:** every run starts from a fresh clone of the default branch, so the loop's first baseline *is* the unchanged code. Stacking only happens within one run's loop, which is the intended case.
- **In a local workspace reused across runs:** earlier runs' accepted patches, including ones made for *other* tests, stay in place underneath, and they count toward the total. For example, in the scratch workspace `frame_group_c`'s sort patch alone took `reduce_to_frame_a1` from 5,624 µs to 2,139 µs (−62%), so later reduce patches only had to clear the 5% step.
- **For evals that should behave like the Action:** reset the workspace's code to the unchanged commit between runs. See §19 for how.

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
- `iterations`: per-iteration records (final focus and focus chain, supervisor conversation, worker conversations, diff, measurements incl. peak memory, improvement, accepted/rejected reason, commit SHA, advisory review).
- `explored`: list of `"{filename}:{lineno}:{funcname}"` keys. Every attempted focus is added, accepted or rejected, so no function is selected twice in a run. Both the picked focus and the attempt's final focus (after descent or refocus) are added.
- Token spend (total and per role) and wall-clock spend.

### 7.2 One Iteration

1. Run cProfile on the harness (up to 1,000 iterations, cut to a 1.5 s time budget) and select the **focus**: the top-cumtime entry whose file is inside the repo, not in the corpus dir, not a `<module>`/`<lambda>`/comprehension/genexpr frame, and not in `explored`. No candidate → stop (`no_remaining_bottlenecks`).
2. `optimize_once`: measure the current baseline (wall time + Callgrind + peak memory), then run the **analysis battery** on the focus (`profiling/battery.py`; with no focus, on `run()` itself):
   - **What the battery is:** three time-budgeted subprocess runs.
     1. `drivers/battery_driver.py`: **one** cProfile run giving the descent, the deep call tree below the final focus, and a whole-run table of the top 40 functions (calls, self and cumulative ms per `run()` call).
     2. `analysis.line_profile` on the final focus: hottest 8 lines and source (≤ 3,500 chars).
     3. `analysis.sampling_profile`: pyinstrument, 1.5 s, ≤ 2,500 chars.

     About 4 s on static-frame. It replaces the former `brief.analyze_focus`, which needed up to 7 separate call-graph runs for the descent.
   - **When it runs:** automatically whenever the focus is assigned (here, and on `refocus`) and whenever new code is tested (candidate snapshots, below). The supervisor gets the same picture each time without tool calls.
   - **Automatic descent.** Ranking by cumulative time tends to pick thin wrappers. While one *in-repo* callee accounts for ≥ 70% (`DESCEND_SHARE`) of the current function's cumulative time, the focus moves to that callee, up to 6 levels (`MAX_DESCENT`). Example: `to_frame → _prepare_items (88%) → __iter__ → _axis_group_loc_items → _axis_group_iloc_items`, which stops where 89% of the time is one `blocks.sort(...)` line.
   - **Focus battery text** (`format_focus`), in the supervisor's first message: the descent chain (and any stop before an explored function), the deep call tree below the final focus (≤ 20 functions / 2,500 chars), hottest lines, source, and the sampling profile. ≤ 10,000 chars, sampling dropped first; omitted on failure.
   - **Addressing:** by cProfile `file:line:func` location, carrying the exact `module.Class.method` qualname.
   - **Candidate snapshots.** After each `delegate_to_worker` whose diff is non-empty and differs from the last snapshotted diff, the orchestrator adds a `candidate` to the delegation result:
     - its measurement: wall time (`walltime.measure`, the gate's repeats), `verify`, peak memory, plus `vs_unchanged_code` and the step floor when stacked (§6.3);
     - when Callgrind is the gate's metric, a quick Callgrind count too (`measure_callgrind` with `measurement.snapshot_callgrind_min_instructions`, default 2×10⁸, instead of 1×10⁹; 0 disables). `improvement` (and `vs_unchanged_code`) are then in Callgrind instructions, named under `metric`, with `wall_time_improvement` beside it. If the count fails, `improvement` is wall time with a note not to stop on a candidate that only just clears the threshold;
     - when verify passes, the battery on the new code: rooted at the current focus by qualname (line numbers may have shifted) or at `run()` if it's gone; no descent;
     - **hot-function changes** against the first battery's table (`format_changes`): the top 8 movers by ms per `run()` call, new functions, and functions gone from the top 40;
     - capped at 7,000 chars.

     Measurements are recorded on `OptimizationResult.candidate_measures`. This replaced the supervisor's `measure_candidate` tool (2026-12-03). When the last delegation is used, its result adds a `next_step` telling the supervisor to end its turn.

   The final focus replaces the picked one for the rest of the attempt. Then start the **supervisor** conversation with the harness path, baseline numbers, the `FocusHint` and the brief. During the conversation the supervisor can move the focus itself with `refocus(qualname)` (§8.2), e.g. back up the chain to a caller where a batched fix belongs. The prompt says the analysis arrives automatically (focus battery, candidate snapshots), to decide from the snapshots and never estimate a gain with the profilers, to use the profiling tools only for detail the battery lacks, and to end the turn once a candidate clears the gate or further work is unlikely to. The supervisor has read-only tools plus `delegate_to_worker` (§8.2). It analyzes, decides on **one** optimization, and delegates its implementation with self-contained instructions. The supervisor prompt asks for a complete first delegation (exact files/functions, the concrete new code or algorithm, edge cases and required fallbacks, and "run `sanity_check` once, don't benchmark"), reserving later delegations for fixing a specific diff problem, and asks for minimal patches that avoid private-attribute coupling and extra code paths. Each `delegate_to_worker(task)` call runs a separate **worker** conversation, whose first message carries the current focus function's source from the focus analysis (noted as possibly stale from the second delegation on) (worker tool set, worker prompt: pure-Python, don't touch the harness or `verify`, call `sanity_check` once after editing, never time/benchmark/profile, `run_python` only for specific behavior checks; at most `budget.max_worker_turns` rounds, default 20), and returns `{worker_summary, stop_reason, rounds_used, round_limit, diff, delegations_remaining}` (+ a `warning` if the worker hit its round limit, a `candidate` snapshot when the tree changed, and a `next_step` on the last delegation) to the supervisor, with the diff capped at 20,000 chars. The supervisor may delegate fixes or a revert, up to `budget.max_worker_delegations` (default 4) calls per attempt; further calls return an error. It ends its turn with a one-sentence summary (used in the PR).
3. The orchestrator takes `git diff` vs HEAD. Untracked files are snapshotted before the conversation; new untracked source files (`.py`, `.pyi`, `.pyx`, `.pxd`, not under `__pycache__` or gitignored) created during it are marked intent-to-add so they appear in the diff as new files. Every new path seen during the attempt is tracked, since intent-to-add files no longer list as untracked; ones deleted again are dropped from the index. Other stray files (profiler dumps, build output) are ignored. Empty diff → reject.
4. Measure the candidate. Verify failure, crash or uncomputable improvement → reject, `git checkout` all tracked changes, and delete the new files.
5. If the candidate was measured and `verify` passed, the supervisor writes a **patch review** (§7.6) before any revert, so `read_source` still sees the patched code.
6. Reject and revert as in step 4 when either:
   - the measurement gate fails (§6.3: threshold vs the unchanged code, plus the minimum step when stacked); or
   - the review says `not_recommended` (`measurement.block_not_recommended`, default true). The reason is `supervisor review: not_recommended — <first sentence of its summary>`.

    Otherwise accept: commit the changed and new paths on the workspace branch as `spinwright: optimize {harness}.py (-{X}% {metric})` and record the SHA.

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

`spinwright optimize` runs exactly one `optimize_once`, without the loop, regression check or PR. Like an iteration of `run`, it first picks a focus (one cProfile pass + `loop.select_focus`), so it also gets the focus brief; `--no-focus` skips both. Exit 0 iff the patch was accepted. Useful for iterating on prompts and models.

### 7.5 Suite Regression Check

Runs after the loop in `spinwright run` only when at least one patch was accepted and `--skip-regression` is not given (the GitHub Action skips by default):

1. Run `python -m pytest -p no:randomly --tb=short -q [<test_path> ...]` (1800 s timeout). Green → done.
2. Red → **linear revert**: for each accepted commit, rebuild the branch from the base SHA with every other commit cherry-picked; the first subset that is green wins (one commit dropped).
3. If no single removal restores green → **drop all** accepted commits and reset to base.

Cherry-pick conflicts silently skip that commit. Dropped commits are listed in the PR body.

### 7.6 Supervisor Patch Review (part of the gate)

`review.review_patch` runs a supervisor conversation for every candidate that was measured with `verify` passing, whether accepted or below threshold (so `--always-publish` review attempts carry one too). Input: gate outcome, metric and threshold, focus, baseline → candidate median wall time, peak memory and Callgrind instructions (with % deltas), the supervisor's own summary, and the diff (capped at 40,000 chars). Tools: `read_source` and `submit_review`. The supervisor weighs the gain (general across input sizes, or benchmark-tuned?) against added complexity/risk and memory, and submits `verdict` ∈ {`recommend`, `neutral`, `not_recommended`} plus short `performance`, `complexity`, `memory` assessments and a `summary`. **It is part of the gate** for patches that passed the measurement gate (decided 2026-12-03):
- **Blocks:** `not_recommended` rejects and reverts the patch (`measurement.block_not_recommended`, default true; false makes the review advisory again).
- **Doesn't block:** `neutral`, `recommend`, `unknown` and `error`.
- **What the reviewer is told:** its verdict gates. It should reserve `not_recommended` for patches that are incorrect or risky for real callers (behavior or dtype changes, precision loss, edge cases `verify()` doesn't cover) or whose costs clearly outweigh the gain, and use `neutral` for reasonable trade-offs.
- **Below the threshold:** the review is advisory and says so.
- **Motivating case:** a −54% stacked reduce patch that `verify()` passed, but whose fast path cast group keys to the frame's shared dtype. That changed label types, and int64 keys above 2**53 merged distinct groups. A review that never calls `submit_review` keeps its final text as the summary with verdict `unknown`; an exception is recorded as verdict `error`. The review is stored on `OptimizationResult.review`, printed by `optimize`/`run`, serialized to `run_summary.json`, and rendered in the PR (§10.2).

## 8. Tool Surface

Tools are bound per conversation in `tools/registry.py` (review tools in `optimization/review.py`). Paths are confined to the workspace. The harness path is closed over by the tools, not passed as a parameter. Results are JSON.

### 8.1 Extraction Conversation (worker)

| Tool | Parameters | Purpose |
|---|---|---|
| `list_tests` | `pattern?` (pytest `-k` expr) | List collected tests |
| `get_test_source` | `nodeid` | Test function/method source + location |
| `read_source` | `qualname` | Resolve a qualname (in the target venv) to source + path + line |
| `write_file` | `path`, `content` | Create/overwrite a file |
| `edit_file` | `path`, `old_string`, `new_string` | Exact-match replacement; `old_string` must be unique |
| `run_python` | `code`, `timeout_seconds?` (30) | Run a snippet in the target venv |

### 8.2 Optimization Conversations

`build_worker_tools` builds the full set below. The optimization **worker** gets all of it except `profile_cprofile` (profiling is the supervisor's job). The **supervisor** (`build_supervisor_tools`) gets the read-only `profile_cprofile`, `read_source`, `read_lines`, `git_diff`, the analysis tools below, and `delegate_to_worker(task)` (§7.2); it cannot edit files or run code.

Supervisor-only analysis tools, for deep dives the automatic battery (§7.2) doesn't cover (`profiling/analysis.py`; drivers in `profiling/drivers/`, run in the target venv; output compact: paths shortened to repo-relative / `site-packages`-relative, floats rounded, lists capped; failures return `{error}`):

| Tool | Parameters | Purpose |
|---|---|---|
| `refocus` | `qualname` (dotted name or `file:LINE:func`) | Make that function the attempt's focus and return the analysis battery for it (call tree, hottest lines, source, sampling profile; no automatic descent) in one call. Later candidate snapshots follow the new focus. |
| `profile_lines` | `qualname` (dotted name or `file:LINE:func`), `iterations?` (50) | line_profiler on one function while `run()` executes: per-line hits, time, % of the function (top 40 lines, source order) |
| `call_graph` | `qualname?` (same forms; omitted = `run()`), `min_percent?` (0.5) | The deep cProfile call graph as an indented text tree, like gprof2dot: every function reachable through edges ≥ 0.1% whose total is ≥ `min_percent`% of `run()`'s time, up to 50 functions / 6,000 chars. Each line gives % of `run()`'s time through that call edge, calls on it, `[id]` function (short path:line, usable as a `file:LINE:func` location) and self %. A shared function is expanded once, under its largest caller; other edges print `→ [id]`. Ends with the top 8 by self time. The one-level callers/callees JSON (`analysis.call_graph`) remains internal, for the focus descent. |
| `profile_sampling` | `seconds?` (2; clamped 0.5–10) | pyinstrument wall-time call tree of `run()` (text, ≤ 6,000 chars); low overhead, attributes C time to the calling line |

`file:LINE:func` targets are resolved by finding the loaded function object whose code starts there (works for methods and nested functions, unlike the loop's best-effort qualname guess). `line_profiler==5.1.0` and `pyinstrument==5.1.4` are installed into the target venv by `prep`. For older workspaces, `venv.ensure_packages` pip-installs them on first use, cached per process, and only when the target interpreter is a virtual environment; it never installs into a system Python. For both, `git_diff` includes new source files (the orchestrator's new-file tracker, §7.2).

| Tool | Parameters | Purpose |
|---|---|---|
| `sanity_check` | — | Run the harness's setup → run → verify once against the working tree (`process.sanity_check`, also used after extraction); returns `{passed, error}`. No timing. |
| `profile_cprofile` | `iterations?` (default `walltime_repeats × 200`), `include_external?` (false), `exclude_paths?`, `sort_by?` (`tottime`/`cumtime`/`tottime_per_call`/`cumtime_per_call`; default `cumtime`), `limit?` (25) | Profile the harness; structured entries |
| `read_source` | `qualname` | As above, but output capped at 8,000 chars (cut at a line boundary, with a hint naming the lines shown and suggesting `read_lines` or a narrower qualname) |
| `read_lines` | `path`, `start`, `end` | Lines start..end (1-based, ≤ 200) of a workspace file; for part of a large class/module |
| `edit_file` | `path`, `old_string`, `new_string` | As above |
| `write_file` | `path`, `content` | As above |
| `run_python` | `code`, `timeout_seconds?` | As above |
| `git_diff` | — | Diff vs HEAD, including new source files |
| `git_revert_path` | `path` | `git checkout HEAD -- path` |
| `git_revert_all` | — | Revert all tracked changes |

### 8.3 Review Conversations (supervisor)

Harness review: `read_source`, `submit_extraction_review(verdict: approve|revise, feedback)`. Patch review: `read_source`, `submit_review(verdict, performance, complexity, memory, summary)`. The submit handler captures its input; the conversation then ends.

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
strategy = "grouped"           # or "slowest" (§5.1)
group_by = "class"             # or "module"
top_k_groups = 8
profile = true                 # package-time profile pass over the shortlist
profile_max_tests = 200
min_package_share = 0.3
skip_extracted = true          # skip tests already in the corpus
top_k_candidates = 5           # deprecated, ignored
explicit_nodeid = ""           # unused

[eligibility]
allow_pure_conftest_imports = false

[measurement]
improvement_threshold = 0.20   # vs the unchanged code (§6.3)
min_step_improvement = 0.05    # each stacked patch's own step
min_run_seconds = 0.001        # extraction: minimum time per run() call (§5.3)
block_not_recommended = true   # a not_recommended patch review rejects (§7.6)
walltime_repeats = 3
callgrind_path = "valgrind"
autoscale_min_instructions = 1_000_000_000
snapshot_callgrind_min_instructions = 200_000_000  # candidate snapshots; 0 = wall time only

[budget]
tokens_per_run = 2_000_000     # optimization tokens only; <= 0 disables
max_patches_proposed = 1       # optimization iterations; <= 0 disables
max_wall_clock_minutes = 15    # <= 0 disables
max_extraction_turns = 100     # per-conversation turn cap (every conversation, any role)
max_worker_delegations = 4     # delegate_to_worker calls per optimization attempt
max_worker_turns = 20          # model rounds per delegated worker conversation
max_candidate_measures = 2     # deprecated, ignored (candidates are measured after each delegation)
max_extraction_revisions = 1   # worker revisions after a "revise" harness review
max_extraction_sizing_rounds = 2  # worker rounds to reach min_run_seconds
max_lint_rounds = 1               # worker rounds fixing lint_command findings
max_attempt_minutes = 0        # hard limit on one attempt's supervisor + worker conversations; 0 disables
max_review_turns = 12          # patch review (gate review and eval judge) turn cap
max_review_minutes = 10        # patch review time cap; 0 disables

[models]
supervisor = ""                # "" ⇒ model, else "anthropic/claude-opus-5-5"
worker = ""                    # "" ⇒ model, else "anthropic/claude-haiku-5-5"
model = ""                     # shorthand for both roles
# each: provider/model or bare claude-*/gpt-*/o[1-9]*

[pr]
mode = "local"                 # or "github_action"
base_branch = "main"           # used by github_action mode
branch_prefix = "spinwright/"  # workspace branch is <prefix>prep
format_command = ""            # e.g. "ruff format"; formats candidates and the harness (§10.5)
lint_command = ""              # check-only, e.g. "ruff check --output-format concise" (§10.5)
```

## 10. PR Format

`pr/builder.py` renders a title and Markdown body; `run` writes `PR.md` as `# {title}\n\n{body}` into the run directory.

### 10.1 Title

```
spinwright / {test_name} / {±delta} / {model_short}
```

`test_name` is the last `::` segment of the source nodeid (or the extraction stem); `delta` is the total gate-metric change rounded to a whole percent (e.g. `-51%`); `model_short` is the supervisor's spec without its `provider/` prefix, or `{supervisor}+{worker}` (both short) when the roles use different models. Variants:

- review attempt: `spinwright / {test} / review {±delta} / {model}`, or `… / review (no measurable change) / …`
- nothing to publish: `spinwright / {test} / no improvements / {model}`

### 10.2 Body

1. `## Summary` — number of patches, affected modules (derived from diff paths), total improvement and which metric gated ("Callgrind instruction count" or "median wallclock"). Notes any patches dropped by the regression check.
2. `## Measurements` — `| Metric | Baseline | After | Δ |` with rows: Callgrind instructions (per call), Wallclock median (µs), Wallclock best (µs), Wallclock stddev (µs), Peak memory per call (bytes).
3. `## Test` — harness path, derived-from nodeid, source commit, and (if the regression check ran) whether the suite was green.
4. `## Bottlenecks and Changes` — per patch: `### Patch {i}: \`{first changed path}\``, the supervisor's final summary, local impact on the gate metric (with wall-time/Callgrind sub-bullets), commit SHA, the advisory **Supervisor review** (verdict badge — ✅ recommend / ➖ neutral / ⚠️ not recommended — performance/complexity/memory bullets and summary), and a `diff` block truncated to 60 lines.
5. `## Dropped patches` — only when the regression check dropped commits.
6. `## Notes` — `Generated by Spinwright v{version} using supervisor {spec} and worker {spec}.` and `Run ID: {run_id}.`

### 10.3 Review PRs (`--always-publish`)

When no patch survives and `--always-publish` is set (and not `--no-pr`), `pick_review_attempt` chooses the rejected iteration with a non-empty diff and the highest improvement, re-applies its diff, and commits it as `spinwright: unaccepted attempt for review ({reason})`. The body is rendered in review form ("tested-but-unaccepted … **Not for merge as-is**", "After (reverted attempt)" column, `**Not accepted:** {reason}` per patch). If no attempt can be applied, only the report is written.

### 10.4 Publish Modes

- `local` (default): no-op beyond writing `PR.md`.
- `github_action`: requires `gh`; `git push -u origin <workspace branch>` then `gh pr create --title … --body-file PR.md --base {pr.base_branch} --head <branch>`. If `gh` is missing or the push fails, falls back to local with a recorded reason.

The reusable GitHub workflow uses `local` mode and does the push/PR itself (§12.3).

### 10.5 Formatting (`--format-command`)

`--format-command` (or `[pr] format_command`) runs the repo's formatter at three points:
1. **In each candidate snapshot (§7.2)**, before measuring. The supervisor sees the formatted code's measurement and `verify()`, plus a `formatted` note, and can delegate a fix if a lint autofix broke something.
2. **Before the final candidate measurement in `optimize_once`.** So the gate, `verify()` and the review judge exactly the code that will be committed. In both 1 and 2, `format.format_working_tree` formats the uncommitted candidate in place. It keeps changes only to the candidate's changed files, restores everything else, restores the candidate if the command fails, and commits nothing.
3. **After the loop, in `spinwright run`**, when there is something to publish. This pass mainly covers the extraction harness (committed before the run). It isn't measured, so afterwards the harness's sanity check (`setup → run → verify`) must still pass, or the `spinwright: format (...)` commit is dropped (`format.drop_commit`) and the step reports why.

**Why it moved earlier (2026-12-03):** static-frame PR #1214 shipped a lint autofix that was applied only after acceptance. ruff's `PLC1802` "safe" fix rewrote `if len(fill_ilocs):` as `if fill_ilocs:`, which raises on the NumPy array that the patch's fast path produces. `test_frame_pivot_y1` failed in CI, and the PR's own harness crashes on the formatted code too. Formatting before measuring would have caught it.
- **Defaults:** the generic choice is `ruff format`, which is the GitHub Action's default. Repos with their own entry point should use it instead (static-frame: `nox -s format`). The CLI and config default is empty: local runs opt in.
- **Where it runs:** in the workspace repo, with the workspace venv's `bin` first on `PATH` and `VIRTUAL_ENV` set, so project tools installed by `prep` (`requirements`, `extras`) resolve.
- **How it runs:** through a shell, so steps can be chained (`ruff check --fix --exit-zero && nox -s format`).
- **What the post-loop pass keeps:** only changes to files spinwright's commits touched since the unchanged code (§6.3): this run's patches *and* the extraction harness, which is committed before the run starts. That is `git diff --name-only <unchanged>..HEAD`. Changes the formatter makes elsewhere are reverted, so an unformatted repo doesn't bloat the PR. The kept changes are committed as `spinwright: format (<command>)`.
- **Failures:** a non-zero exit, a missing command or a timeout (600 s) reverts any partial changes and is reported in the log and `run_summary.json` (`metadata.format`). It never blocks the PR.
- **Lint (`[pr] lint_command`, `--lint-command`, Action input `lint_command`; default empty).** A **check-only** linter, e.g. `ruff check --output-format concise`, run on the changed files (appended, or substituted for `{files}`) by `format.run_lint`.
  - **It never edits:** any file it modifies is restored. A non-zero exit means findings; exit 126/127 or a failure to run is a skip.
  - **Who fixes findings:** the worker, never an autofix after acceptance.
    - **Candidates:** each snapshot shows findings under `lint`. Findings left when the supervisor finishes go to a worker lint-fix round (`budget.max_lint_rounds`, default 1, via `format.lint_fix_task`; it warns about `if a:` on arrays and asks for no `noqa`). The result is formatted again and then measured, verified and reviewed. Leftover findings are recorded on `OptimizationResult.lint_output`; they don't block.
    - **Harness:** at extraction, after sizing and before review, it is formatted and linted, then gets the same fix rounds. A fix that breaks the sanity check is rolled back. The result (`clean` / findings) is recorded in `NOTES.md`.
  - **Why:** an autofix applied after acceptance shipped the `PLC1802` bug in PR #1214, and some findings (`S311`) can't be autofixed at all. A model fixing them, then measurement, handles both.
- **Action:** writes `format_command` and `lint_command` into `[pr]` of its generated config, so `extract` and `run` both use them.
- **Static-frame's stub:** `format_command: 'nox -s format'` (isort + `ruff format`) and `lint_command: 'ruff check --output-format concise'`. That's the lint check its CI `nox -s quality` runs. History: #1213 failed that check on two auto-fixable errors; the autofix workaround then broke #1214.

## 11. CLI

```
spinwright <command> ...

spinwright prep <repo> [-w PATH] [--ref REF] [--extras A,B] [-r FILE]... [--config F]
spinwright candidates <ws> [--test-path P]... [--json | --nodeids] [--limit 50]
                      [--strategy grouped|slowest] [--group-by class|module] [--seed N] [--no-profile] [--config F]
spinwright extract <ws> --test NODEID [MODEL FLAGS] [--config F]
spinwright measure <ws> --extraction NAME [--repeats K] [--json] [--config F]
spinwright optimize <ws> --extraction NAME [--no-focus] [MODEL FLAGS] [--config F]
spinwright run <ws> --extraction NAME [MODEL FLAGS] [--config F]
               [--skip-regression] [--test-path P]... [--no-pr] [--always-publish]
               [--runs-dir ./spinwright-runs]
spinwright eval preflight|matrix|run-cell|report|freeze ...   (§20)

MODEL FLAGS: [--supervisor-model SPEC] [--worker-model SPEC] [--model SPEC]
```

- Model flags: `--model` sets both roles; the role flags take precedence (§4.2). The LLM commands print the resolved roles to stderr, stream per-role progress (`supervisor:`, `worker:`, `reviewer:` prefixes), and report per-role tokens and the review verdict.

- `<repo>` is a local path or git URL. `prep` prints only the workspace path on stdout (progress on stderr), suitable for `WS=$(spinwright prep …)`. Without `-w` a `mkdtemp` directory is used; with `-w` the directory must be empty or absent. Workspaces are never deleted by Spinwright.
- `<ws>` must be an existing prep'd workspace (`<ws>/repo/.git` and `<ws>/.venv`); other commands never clone implicitly.
- `--extraction NAME` accepts the stem (`tests_test_foo__test_bar`), `NAME.py`, or `<corpus_dir>/NAME.py`.
- `run` prints machine-readable trailers on stdout for CI:
  - `RUN_DIR=<path>`
  - `SURVIVING_PATCHES=<n>`
  - `PUBLISH=1|0` — 1 if there are surviving patches or a review attempt was committed.
- Every command loads `./.env` before running (§4.2).
- Exit codes: `run` returns 1 when no patches survive and no `--always-publish` review commit was made, or when the regression check failed; else 0 (a published review PR is a success). `optimize` returns 0 iff the patch was accepted.

## 12. GitHub Action

| File | Purpose |
|---|---|
| `.github/workflows/optimize.yml` | Reusable pipeline (`workflow_call`). |
| `examples/github-action.yml` | Caller stub for target repos (`workflow_dispatch`), calling `uses: <owner>/spinwright/.github/workflows/optimize.yml@<ref>`. |
| `.github/workflows/ci.yml` | Spinwright's own CI (below). |

Target repos copy the stub to `.github/workflows/spinwright.yml` and pin `@ref`; the pipeline itself is versioned with Spinwright.

### 12.1 Secrets

`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_API_KEY` (all optional; supply the ones the supervisor and worker specs need — `make_roles` names any missing variable). `GITHUB_TOKEN` is used as `GH_TOKEN` for `gh pr create`. Job permissions: `contents: write`, `pull-requests: write`; `ubuntu-latest`, 90-minute timeout.

### 12.2 Inputs (`optimize.yml`)

| Input | Default | Purpose |
|---|---|---|
| `test` | `""` | Explicit nodeid; skips auto-selection. |
| `test_path` | `""` | Scopes both candidate discovery and the regression check. |
| `requirements` | `""` | Repo-relative requirements file for `prep -r`. |
| `extras` | `""` | Extras for the editable install. |
| `skip_regression` | `true` | Skip the post-loop suite run (CI suites are slow/flaky). |
| `always_publish` | `false` | Publish a review PR when nothing is accepted (§10.3). |
| `format_command` | `"ruff format"` | Formatter run on spinwright's changes before the PR; `""` skips. The workflow installs `ruff==0.17.6`, but a ruff in the workspace venv (from the target's requirements) takes precedence (§10.5). |
| `lint_command` | `""` | Check-only linter on spinwright's changes; findings go to the worker to fix before measuring (§10.5). |
| `supervisor_model` | `""` | Supervisor spec (`--supervisor-model`). |
| `worker_model` | `""` | Worker spec (`--worker-model`). |
| `model` | `""` | One spec for both roles (`--model`); role inputs take precedence; all blank ⇒ config/defaults. |
| `ollama_host` | `""` | Self-hosted Ollama base URL; blank ⇒ Ollama Cloud. |
| `python_version` | `"3.14"` | Python for the job. |
| `spinwright_install_spec` | `"spinwright==<version>"` | `pip install` argument. Defaults to the PyPI release matching the workflow's version (kept equal to `spinwright.__version__` by a test); override with `git+https://…@ref` for forks or unreleased code. |

The example stub exposes `test`, `test_path`, `requirements`, `extras`, `supervisor_model`, `worker_model`, `model`, `always_publish`, pins `uses: …@v<version>`, and relies on the workflow's default (PyPI) install spec.

### 12.3 Pipeline

1. Checkout target repo (`fetch-depth: 0`).
2. Set up Python (`python_version`).
3. Install valgrind, so the gate is Callgrind rather than noisy wall time.
   - **Cached:** valgrind's `.deb`s are cached with `actions/cache/restore` and `actions/cache/save` (v6). A warm run installs them with `dpkg -i`, skipping `apt-get update` and the mirror downloads.
   - **Cache key:** OS, architecture, `ImageOS`, and the runner's exact `libc6` version, because valgrind's `libc6-dbg` dependency must match it.
   - **Fallback:** a miss, or a `dpkg` failure, falls back to `apt-get install --no-install-recommends valgrind`, which skips `gdb`, and repopulates the cache.
   - **Saved right after install**, not in the job's post step, which only runs when the whole job succeeds.
   - **Speed-up:** the man-db trigger is disabled.
4. `pip install <spinwright_install_spec>`.
   - **pip cache:** `~/.cache/pip` is restored before this step and saved right after `prep` (step 6), so it serves both installs. It holds only downloads and built wheels, not the venv, so a stale cache can be slower but never wrong.
   - **Cache key:** OS, architecture, the exact Python version, a hash of the target's `requirements*.txt` / `pyproject.toml` / `setup.py` / `setup.cfg`, and the install spec. `restore-keys` fall back to the newest cache for the same Python.
5. Write `/tmp/spinwright.toml`: `[pr] mode="local"`, `base_branch=<repo default branch>`, `branch_prefix="spinwright/"`; `[corpus] dir="spinwright"`; `[test_selection] slow_threshold_seconds=0.05`.
6. `spinwright prep $GITHUB_WORKSPACE --workspace /tmp/sw-ws` (+ requirements/extras).
7. Choose nodeid: `test` input, else `spinwright candidates … --nodeids | head -1`; fail if none.
8. `spinwright extract` (+ model flags).
9. Compute the extraction stem with `sanitize_test_id`.
10. `spinwright run --runs-dir $GITHUB_WORKSPACE/spinwright-runs` (+ model flags, test_path, skip_regression, always_publish), teeing output and grepping `RUN_DIR`, `SURVIVING_PATCHES`, `PUBLISH`. Never fails the job.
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
6. ~~Should the patch review gate?~~ *Decided 2026-12-03: `not_recommended` blocks acceptance (§7.6).* Open: should it instead trigger a revision round, like the harness review, so a fixable problem gets fixed rather than reverted? The harness review stays advisory.
7. Should the supervisor be allowed to run several worker delegations in parallel (alternative candidates), measuring each and keeping the best?

## 17. Milestones

1. **M1 — Extraction & measurement. ✅** Workspace/venv, AST eligibility, LLM extraction with sanity check, wall-time measurement; `prep`, `candidates`, `extract`, `measure`.
2. **M2 — Single-shot optimization. ✅** Callgrind via two-run subtraction with auto-scaling, wired into the gate (Callgrind when available, else median wall time); cProfile tool; `optimize`.
3. **M3 — Loop + regression check. ✅ (BFS)** Multi-iteration loop with focus hints and `explored`, token / wall-clock / iteration budgets, linear-revert-or-drop-all regression check; `run`.
4. **M4 — PR assembly. ✅** Title/body rendering, run directory with `PR.md` + `run_summary.json`, local and github_action publish modes, `--no-pr`, `--runs-dir`, `--always-publish` review PRs.
5. **M5 — GitHub Action. ✅** Reusable workflow + caller stub, CLI trailers, multi-provider model selection (Anthropic / OpenAI / Ollama Cloud; OpenRouter added in 1.1.0), PyPI publishing via CI.
6. **M6 — Hardening. Not started.** Structured per-turn logging, per-model token accounting, extraction reuse and baseline caching, failure-mode polish (install errors, retries), restoring integration tests.

## 18. Deferred Design

Designed at the outset but not built. Retained as direction, not commitment.

- **Depth-first descent.** Use `line_profiler` on the focus function; if the hottest line calls into the target package, descend (push a focus stack); if plain Python, propose a patch; else pop. *The analysis pieces now exist as supervisor tools (`profile_lines`, `call_graph`, `profile_sampling`, §8.2), so the supervisor can descend on its own; an orchestrator-driven focus stack is still not built.* Still deferred: a Callgrind call-graph tool (`profile_callgrind_graph`) for deterministic, C-inclusive costs on Linux, and allocation hotspots (tracemalloc top sites).
- **LLM candidate ranking.** *The non-LLM part is built: grouped selection with a package-time profile pass (§5.1).* Pass eligible tests (name, docstring, source) to the LLM to rank likely-hot candidates; iterate through the top K (`test_selection.top_k_candidates`) until one yields an accepted patch.
- **LLM eligibility pass.** Second-pass check for issues AST can't judge (randomness in helpers, borderline setUp methods); also extend AST rules to follow helpers and cover `pathlib`/`os`/`shutil` I/O.
- **Extraction reuse.** Skip re-extraction when `<sanitized_id>.py` exists and the recorded source SHA (per test file, not repo HEAD) matches.
- **Baseline caching.** `{corpus_dir}/.spinwright/baselines.json` keyed by `(extraction_blob_sha, target_source_sha)`.
- **Bottleneck history.** `{corpus_dir}/.spinwright/bottleneck_history.json` to skip previously optimized/failed functions whose source hasn't changed; also record repeatedly failing extractions.
- **Corpus README.** Generated `{corpus_dir}/README.md` explaining the directory.
- **Regression bisect.** Binary search over accepted patches when no single revert restores green (currently drop-all).
- **Model tiering & summarization.** *Partly built in 1.1.0 as the supervisor/worker split (§4.2).* Still deferred: a small model summarizing large tool outputs before they reach the supervisor.
- **Observability.** JSONL log of every LLM turn, tool call and measurement; per-model token usage; retain raw profiler output in the run dir; a `spinwright report <run_id>` command.
- **Additional tools.** `list_callers(qualname)`; syntax-checking edits with `compile()` before measuring.
- **Soft-accept** (stacking sub-threshold patches until they jointly cross 20%): rejected. A sub-threshold patch on unchanged code is still reverted. Since 2026-12-02, though, a patch stacked on accepted ones is judged by the stack's total against the unchanged code, plus a 5% minimum step (§6.3).

## 19. Picking This Up

*Updated 2026-12-01, at the end of a two-day working session after ~5 months away. All of the work below is committed and pushed to `main` (through `a682158`).*

### Where things stand

- **Version 1.1.0, unreleased.** 1.0.0 was released to PyPI on 2026-06-18. 1.1.0 adds everything in "Done this session" below. The pipeline works end to end locally, and as a reusable GitHub Action against static-frame (verified with 1.0.0-era code; not yet re-run in CI with 1.1.0).
- **Tests:** 307 passed, 1 skipped by default (`pytest`, ~45 s). There are also 18 `slow` tests (`pytest -m slow`, ~115 s) that drive the real measure/gate/commit/regression pipeline on a toy repo with a scripted fake LLM (`tests/agent_script.py` builds supervisor → worker → review sequences). No test calls a real LLM. CI runs only the default set.
- **Two model roles.** A supervisor (default `anthropic/claude-opus-5-5`) analyzes, delegates to, and reviews a worker (default `anthropic/claude-haiku-5-5`). §4.2, §5.3, §7.2, §7.6.
- **Single-shot by default:** `max_patches_proposed = 1` and a 15-minute wall clock, so a typical `run` is one focus → one delegated patch → one gate decision → one review.
- **First live run with the two roles** (2026-11-30, `optimize` on `test_index_hierarchy_union` in `../spinwright-sf`, Opus supervisor + Haiku worker):
  - **Accepted:** wall time −39.6% (4.03 → 2.43 ms). Peak memory 1.80 → 1.85 MB.
  - **Review:** `recommend`. It correctly flagged ~70 added lines, a fallback branch, and reliance on private `_indices`/`_indexers`.
  - **Delegations:** 3 of 4 used.
  - **Tokens:** supervisor ~165k in / ~7k out, including the review. Worker ~737k in / ~38k out. The first worker conversation alone ran 22 rounds and used ~531k input tokens, mostly repeated `run_python` benchmarking.
  - **Where to find it:** the commit `ae72f13` is kept on branch `sw-live-run-1` in `../spinwright-sf/repo` (scratch).
- **Second live run after prompt tuning** (2026-12-01; same test, same starting code; see "Prompt tuning" below):
  - **Accepted:** −24.2% (3.88 → 2.94 ms). Peak memory +21% (1.80 → 2.19 MB). Review `recommend`.
  - **Delegations:** 1 (was 3). Worker rounds: 6 in total (was 40).
  - **Tokens:** worker ~76k in / ~6k out (was ~737k / ~38k, about −90%). Supervisor about unchanged, ~168k in incl. review.
  - **Caveats:** the supervisor chose a different, less aggressive batching than in run 1, so the gain was smaller and memory rose more. With one sample per prompt version, this could be run-to-run variance rather than an effect of the prompts. The review recommended a patch that raised memory 21%, which supports calibrating its verdicts.
  - **Where to find it:** commit `2120d53` on `spinwright/prep`.
- **Three more live runs with the tuned prompts** (2026-12-01, Opus supervisor + Haiku worker; each test extracted live, which also exercised the harness review):

  | Test | Harness review | Outcome | Patch review | Supervisor tokens (in) | Worker tokens (in) | Delegations |
  |---|---|---|---|---|---|---|
  | `test_pivot_core_a` | approve | rejected, −6.4% | neutral | 61k | 36k | 1 |
  | `test_frame_group_c` | approve | **accepted, −59.3%**, memory flat (commit `cf92497`) | recommend | 145k | 43k | 1 |
  | `test_reduce_to_frame_a1` | approve | rejected, −4.3%, memory +10% | not_recommended | **673k** | 54k | 4 |

  - **Worker cost** is now consistently low (36–54k input tokens).
  - **Review verdicts** look well calibrated on these: neutral for a small gain, not_recommended when memory and complexity outweighed the gain. The accepted patch was a clean NumPy radix-sort trick, and the review explained exactly why it's correct.
  - **Not yet exercised live:** the harness revision path; all three harnesses were approved first time.
  - **New cost driver: supervisor exploration.** In run 3 the supervisor spent 10 opening rounds on `profile_cprofile` and `read_source`. It then re-profiled after each of 4 delegations as a stand-in benchmark: 21 rounds in all, with the whole context re-sent each round. This motivated the analysis toolkit and focus brief (below).
- **Broader analysis toolkit** (2026-12-01): supervisor-only `profile_lines` (line_profiler), `call_graph` (cProfile callers/callees) and `profile_sampling` (pyinstrument), plus an orchestrator-computed **focus brief** (call graph + hottest lines) in the supervisor's first message. `optimize` now picks a focus like `run` does (§7.2, §7.4, §8.2). This also fixed a pre-existing focus-selection bug: `select_focus` rejected every file when the workspace path contained the corpus name (e.g. `~/src/spinwright-sf/`), so `run` would have stopped with `no_remaining_bottlenecks` there. Re-runs on the two rejected tests:

  | Test | Version | Supervisor rounds | Supervisor tokens (in) | Worker tokens (in) | Delegations | Result |
  |---|---|---|---|---|---|---|
  | `reduce_to_frame_a1` | cProfile only | 21 | 673k | 54k | 4 | −4.3% |
  | | new tools, no brief (bug) | 12 | 212k | 105k | 1 | −1.5% |
  | | new tools + brief | 13 | 155k | 148k | 1 | −13.1% |
  | `pivot_core_a` | cProfile only | 6 | 61k | 36k | 1 | −6.4% |
  | | new tools, no brief (bug) | 6 | 59k | 59k | 1 | −8.4% |
  | | new tools + brief | 7 | 68k | 49k | 1 | −7.5% |

  - **Cost:** on the expensive case, total tokens fell from 727k to ~303k (−58%) and supervisor tokens from 673k to 155k, with one delegation instead of four. Most of that came from the "don't re-profile to benchmark" guidance and the tools themselves. The brief added a further cut, mainly through smaller context per round.
  - **Quality:** the brief run found the best candidate on `reduce_to_frame_a1` (−13.1%, though still below the gate). `pivot_core_a` looks like it has no 20% opportunity: all four attempts found the same ~7% idea.
  - **Tool use:** the supervisor used the tools sensibly. `profile_sampling` came early in both brief runs; `profile_lines` and `call_graph` were used for drill-down.
  - **Remaining cost:** the supervisor still opens with several rounds of `read_source` of the focus and its callees, even with the brief.
- **Moving focus** (2026-12-01): automatic descent, the function source in the brief, and the `refocus` tool. Same two tests:

  | Test | Version | Supervisor rounds | Supervisor tokens (in) | Worker tokens (in) | Delegations | Result |
  |---|---|---|---|---|---|---|
  | `reduce_to_frame_a1` | brief, no descent | 13 | 155k | 148k | 1 | −13.1% |
  | | descent + refocus | 12 | 144k | 136k | 2 | −1.5% (peak memory −32%) |
  | `pivot_core_a` | brief, no descent | 7 | 68k | 49k | 1 | −7.5% |
  | | descent + refocus | 6 | **45k** | 153k | 1 | −9.1% |

  - **Descent works as intended.**
    - `Frame.pivot → pivot_core (96%) → pivot_records_items_to_frame (87%)` landed on the function every pivot attempt has patched.
    - `to_frame` descended five levels to `Frame._axis_group_iloc_items`. The supervisor then immediately used `refocus` twice (`TypeBlocks.sort` → `TypeBlocks._extract`): exactly the drill-down the tool is for, at one round each.
  - **Supervisor tokens** fell modestly (−7% and −34%).
  - **Quality** on `reduce_to_frame_a1` varied (−13.1% → −1.5%, though memory −32%). With one sample per version this is within run-to-run variance; a single test can't rank versions.
  - **New observation: worker `read_source` cost.** In the pivot run, one worker `read_source` returned a whole large class/module (~14k tokens), which every later worker round re-sent; that's 153k worker input over 10 rounds. Options:
    - cap `read_source` output, or add a `read_lines(path, start, end)` tool;
    - pass the brief (focus source) into each delegation so the worker needn't read it;
    - tell the worker to read only the function it edits.
- **Bounded worker reads** (2026-12-01; `read_source` cap, `read_lines`, focus source in delegations). Same two tests:

  | Test | Version | Supervisor rounds | Supervisor tokens (in) | Worker tokens (in) | Delegations | Result |
  |---|---|---|---|---|---|---|
  | `pivot_core_a` | descent + refocus | 6 | 45k | 153k | 1 | −9.1% |
  | | + bounded reads | 8 | 73k | **91k** | 1 | **−10.2%** |
  | `reduce_to_frame_a1` | descent + refocus | 12 | 144k | 136k | 2 | −1.5% |
  | | + bounded reads | 21 | **439k** | 92k (4 delegations) | 4 | −10.7% |

  - **Worker cost:** the fix works. Worker reads now use `read_lines` and the attached source. The largest worker round fell from ~22k to ~9–14k input tokens; pivot worker input is −40%.
  - **Supervisor regression on the hard target:** on `reduce_to_frame_a1` (no ≥20% patch has been found in 7 attempts) the supervisor fell back into try → measure → retry. It ran `profile_sampling` after each of 4 delegations to check progress, despite the prompt's "don't re-profile to benchmark". With rounds re-sending the whole context, that cost 439k tokens. The behavior appears when the first patch looks insufficient, so prompting alone doesn't stop it. See next step 5c.
- **`measure_candidate`** (2026-12-01; the supervisor can measure the working tree with the orchestrator's wall-time check, ≤ 2 times per attempt). Same two tests:

  | Test | Version | Supervisor rounds | Supervisor tokens (in) | Worker tokens (in) | Delegations | Measures | Result |
  |---|---|---|---|---|---|---|---|
  | `pivot_core_a` | bounded reads | 8 | 73k | 91k | 1 | — | −10.2% |
  | | + measure_candidate | 11 | 146k | 85k | 2 | +6.7% → +35.4% | **accepted, −36.6%** (review: recommend) |
  | `reduce_to_frame_a1` | bounded reads | 21 | 439k | 92k | 4 | — | −10.7% |
  | | + measure_candidate | 13 | 179k | 41k | 2 | +2.6% → +25.5% | **accepted, −22.6%** (review: not_recommended) |

  - **First accepted patches on both tests.** Every one of the 10+ earlier attempts was rejected; pivot never passed ~10%.
  - **The loop the supervisor wanted, made cheap and directed.** Each run went: delegate → measure (the first idea gave only +2.6% / +6.7%) → one profile to see why → a second, better delegation → measure (+25–35%) → stop. The measurement budget was used exactly; reduce's supervisor tokens fell 59% (439k → 179k).
  - **Pivot patch** (`de3eed3`): sums integer/bool columns per group with one `np.add.reduceat` instead of `np.nansum` per group. The review called it correct and worth merging, noted that grouping logic is copied from `TypeBlocks.group()`, and suggested a targeted test.
  - **Reduce patch** (`2872852`): a one-line change making the consolidated 2D array Fortran-ordered. It clears the gate. The review said `not_recommended`: it changes `Frame.values` layout library-wide, likely slows row-wise operations, and makes `view_2d_as_1d` copy, none of which was measured. **This is the advisory review earning its place:** the gate alone would have shipped a risky global change. It's a data point for §16 Q6 (should a `not_recommended` verdict gate?).
  - Both patches are committed on the scratch workspace's `spinwright/prep` branch.
- **Earlier model evaluation** (see `notes.txt`) used the single-model design: `anthropic/claude-opus-4-8` and Ollama Cloud models (`kimi-k2.7-code`, `glm-5.2`, `minimax-m3`; `nemotron-3-super` failed on context length). One result was integrated (`test_type_blocks_group_d`). Results exist only in notes and PRs.

### Done this session (2026-11-30)

1. **SPEC reconciliation fixes:**
   - Harness names avoid pytest's default collection patterns (§5.3).
   - New source files are included in the gated patch, and deleted on reject (§7.2).
   - `explored` records every attempted focus.
   - `run` exits 0 after publishing an `--always-publish` review PR.
   - The no-op `--verbose`/`--quiet` flags were removed.
   - The Ollama docs in the workflow and stub were fixed.
2. **README reconciled with the code**: defaults, flags, exit codes, Action inputs, the stem recipe, and a Development section.
3. **Slow tests restored** under a `slow` marker; they were slow, not LLM-calling.
4. **Release hygiene:**
   - Bumped to 1.1.0.
   - `optimize.yml` defaults to `spinwright==1.1.0`, and the stub pins `@v1.1.0`. `tests/test_release.py` keeps both equal to `__version__`.
   - Added `.gitignore`.
5. **Providers:**
   - Added OpenRouter (`openrouter/<org>/<model>`, `OPENROUTER_API_KEY`).
   - OpenAI requests now send `max_completion_tokens`; reasoning models (gpt-5*, o-series) rejected `max_tokens`.
   - A truncated tool call now maps to `max_tokens` and is never executed.
   - All four keys were verified live with a tool call.
6. **`./.env` loading** at CLI startup, with a built-in parser that never overrides existing variables (§4.2).
7. **Supervisor + worker refactor:**
   - Two configurable roles, each on any provider.
   - Delegation through `delegate_to_worker`.
   - Advisory patch review (performance / complexity / memory) and harness review (with worker revision rounds).
   - tracemalloc peak memory per call.
   - Per-role token accounting.
   - Workflow inputs `supervisor_model` / `worker_model`.
8. **Broader analysis toolkit:**
   - Supervisor-only line profiler, call graph and sampling profiler tools.
   - Orchestrator focus brief.
   - Focus selection in `optimize`.
   - Lazy profiler install.
   - Fix for the corpus-name bug in focus selection.
   - Prompt guidance against benchmarking by profiling.
9. **Moving focus:**
   - Automatic descent into a dominant in-repo callee (≥ 70%, up to 6 levels).
   - The function's source in the brief.
   - A supervisor `refocus` tool.
   - The final focus and chain recorded on each attempt, in `explored`, in the CLI output and in the PR (`**Focus:**` line).
   - `ensure_packages` never installs into a non-venv interpreter.
10. **Cheaper supervisor iteration:**
   - Bounded worker reads (`read_source` cap, `read_lines`, focus source in delegations).
   - `measure_candidate` (≤ 2 per attempt) so the supervisor checks a patch with the real measurement instead of profilers.

### Before releasing 1.1.0

1. **Mixed-provider smoke run.** Roles on different providers are covered by tests but not run live. Run `spinwright optimize ../spinwright-sf --extraction <stem> --worker-model ollama/glm-5.2`, or an `openrouter/...` worker.
2. **Live `extract` with the harness review.** It has only been exercised with fakes. Run `spinwright extract ../spinwright-sf --test <nodeid>` and check the verdict in NOTES.md.
3. **One Action run on static-frame.** `static-frame/.github/workflows/spinwright.yml` is updated (2026-12-01) to track spinwright `main`: `uses: …@main` plus `spinwright_install_spec: git+…@main`. It has the `supervisor_model` / `worker_model` inputs (the caller stubs leave out the single `model` shorthand so users pick both roles; the reusable workflow still accepts it) and forwards all four API-key secrets. Before running it:
   - ~~push this repo's `main`~~ (done: `a682158`);
   - commit and push the stub to static-frame's `master` (`workflow_dispatch` workflows must exist on the default branch). As of 2026-12-01 it's still an uncommitted change in `../static-frame`;
   - make sure `ANTHROPIC_API_KEY` is set as a static-frame repo secret (needed for the default models).
4. **Optional: a CI job for `pytest -m slow`** (ubuntu/3.14; no keys needed). Watch for wall-time flakiness.
5. **Release:** tag `v1.1.0` and create the GitHub release; `ci.yml` publishes to PyPI. After that, the stub's `@v1.1.0` and the workflow's `spinwright==1.1.0` resolve.

A throwaway key/tool-call checker (`check_keys.py`: one `echo` tool call per provider through `make_provider`) was used from the session scratchpad. Add it as `scripts/check_keys.py` if it's wanted before each release.

### Prompt tuning (from the first live run)

Prompts live in `optimization/optimize.py` (`_SYSTEM_PROMPT_TEMPLATE` for the supervisor, `_WORKER_SYSTEM_PROMPT_TEMPLATE` for the worker), `optimization/review.py` (both reviews) and `extraction/extract.py`. The main cost problem was worker over-benchmarking. Items 1–4 were done on 2026-12-01 and cut worker tokens ~90% in the second live run (above). Items 5–7 remain.

1. ~~**Worker: one sanity check, no benchmarking.**~~ *Done:* the worker prompt forbids timing/benchmarking/profiling; there's a `sanity_check` tool (`process.sanity_check`, shared with extraction); and `profile_cprofile` was removed from the worker's tool set.
   - Today the worker's prompt only says "sanity-check with run_python". Haiku read that as license to time and re-time variants: 22 rounds and ~531k input tokens in one delegation.
   - State explicitly that the orchestrator measures performance. The worker should run exactly one setup → run → verify check after editing, and should not time code or compare variants.
   - Consider giving the worker a dedicated `sanity_check` tool (the same check as `extract._sanity_check`) so it doesn't hand-write importlib snippets each time.
2. ~~**Worker: cap rounds per delegation.**~~ *Done:* `budget.max_worker_turns = 20`; each delegation result reports `rounds_used` / `round_limit`, plus a warning if the limit was hit.
   - Every conversation is capped by `max_extraction_turns` (100). A separate, smaller `budget.max_worker_turns` (e.g. 20) would bound runaway delegations.
   - Also include the remaining-turns count in the delegation result so the supervisor can plan.
3. ~~**Supervisor: write complete instructions in the first delegation.**~~ *Done* (1 delegation in run 2, vs 3).
   - The run used 3 delegations to converge.
   - Ask the supervisor to put the full code-level plan in the first task: exact function, the new algorithm, the edge cases to preserve (dtypes, empty inputs, ordering), and fallbacks. Follow-up delegations should then be reserved for fixing a specific diff problem.
   - Ask it to state, in each task, the check the worker should run.
4. ~~**Supervisor: anticipate the review.**~~ *Done* (minimal patches, public/local data access, no extra code paths without need).
   - The reviewer flagged private-attribute coupling and an extra code path.
   - Add to the supervisor's rules: prefer public or local data access, avoid adding a second code path unless the fallback is required for correctness, and keep the patch minimal for the gain.
5. **Shrink the supervisor's context.**
   - The supervisor reached ~33k input tokens per turn by turn 8, mostly from `read_source` output and full diffs.
   - Return only diff stats plus changed hunks after the first delegation, and/or lower `_MAX_DELEGATION_DIFF_CHARS` (20,000).
5a. ~~**Put the focus source in the brief.**~~ *Done 2026-12-01*, together with automatic descent and `refocus` (§7.2).
5b. ~~**Bound worker source reads.**~~ *Done 2026-12-01:*
   - `read_source` output in optimization conversations is capped at 8k chars, with a hint.
   - New `read_lines` tool for both roles.
   - Each delegation message carries the focus function's source, flagged as possibly stale after an earlier delegation.
   - The worker prompt says to read only what it edits.
5c. ~~**Handle the supervisor's urge to iterate.**~~ *`measure_candidate` done 2026-12-01: first accepted patches on both hard tests; supervisor cost on reduce −59%.* The round/token budget and hiding the profilers remain options if runaway loops reappear. Original notes: The supervisor wants feedback on whether a patch clears the gate. When it doesn't get that cheaply, it improvises with profilers and re-sends its whole context each round. Options, roughly in order of preference:
   - **A real `measure_candidate` tool** (the orchestrator's own wall-time measure vs the baseline, ~seconds), limited to e.g. 2 uses per attempt. Iterating can be legitimate on hard targets (−1.5% → −10.7% here); this makes it cheap and explicit instead of hidden.
   - **A supervisor round budget** (e.g. `budget.max_supervisor_turns = 15`) and/or token budget per attempt, ending the attempt with whatever diff exists.
   - **Hiding the profiling tools after the first delegation** (analysis is done; only `git_diff`, `read_*`, `delegate`, `refocus` remain).
6. **Review: calibrate the verdicts.**
   - Give the reviewer explicit anchors: `recommend` when the gain is ≥ threshold and holds across input scales, with no new private coupling or duplicated paths. `neutral` when it's a modest gain with modest complexity. `not_recommended` when there's a behavior risk, or when the complexity is out of proportion to the gain.
   - Ask it to name the specific input sizes or call patterns where the gain might not hold.
   - Run 2's `recommend` despite +21% peak memory suggests giving memory an explicit weight, e.g. a memory increase proportionally larger than the speedup ⇒ at most `neutral`.
7. **Measure over more samples.** Two runs on one test show the cost effect but can't separate prompt effects on patch quality from run-to-run variance. Compare per-role tokens, delegations, worker rounds, gain, memory and review verdicts on 3–5 static-frame tests, ideally once next step 1 below (structured logging) lands. Also watch whether the supervisor, which can't benchmark, now profiles the patched code itself to estimate the gain (it profiled twice after delegating in run 2); that's useful, but adds supervisor tokens.

### Start here next time

**Static-frame PR #1214 (2026-12-03).**
- **The run:** `test_pivot_core_b` (the new 19 ms harness), **−83% Callgrind**. CI's unit tests failed in `test_frame_pivot_y1` with "truth value of an array … is ambiguous".
- **Cause:** the format step's `ruff check --fix` (`PLC1802`) changed `if len(fill_ilocs):` to `if fill_ilocs:` after acceptance. On the patch's batched path, `fill_ilocs` is `np.nonzero(...)[0]`. Reproduced with `~/.env315-sf`: the formatted code fails that test *and* crashes the PR's own harness; the pre-format code passes all 92 pivot tests.
- **Fix:** formatting now happens before measurement (§10.5).
- **For the PR itself:** change the line to `if len(fill_ilocs) > 0:`. That passes the tests and `PLC1802`.
- **Second CI failure (Quality job):** ruff `S311` on the harness's `random.Random(0)`. This can't be auto-fixed. The extraction prompt now prefers `numpy.random.default_rng(seed)` and asks for a lint-clean harness.
- **Follow-up done:** `lint_command` (check-only; findings go to the worker), §10.5. static-frame's stub uses `nox -s format` plus `ruff check --output-format concise`. A live `run_lint` with static-frame's ruff config reports #1214's `S311` as a one-line finding.


**Static-frame PR #1215 (2026-12-04), first run with the battery.**
- **The run:** `test_pivot_core_b`, Opus + Haiku. 2 delegations, 6 supervisor tool calls, **81k supervisor input tokens** (vs 487k for the same test in #1213). The valgrind cache cut that install from 4m22s to 9s.
- **Result:** rejected, Callgrind −14.2% (wall −19.5%); published as a review PR under `always_publish`. The review (`neutral`) flagged a real risk: the label→iloc dict collapses labels that compare equal (1, 1.0, True). Quality failed on a typing issue (mypy/pyright isn't in `lint_command`), which the user accepted.
- **Why it stopped short:** the snapshots measured only wall time. The second showed −20.8%, the supervisor took that as clearing the gate and ended with 2 delegations left; Callgrind then came in at −14.2%. The old note said the two "usually move together".
- **Fix:** snapshots now include a quick Callgrind count when Callgrind gates, and `improvement` is in that metric; the prompt says the final gate re-measures, so a candidate within a couple of points of the threshold should be pushed further if delegations remain.
- **Also added:** a pip cache in `optimize.yml` (§12.3).

**Analysis battery (2026-12-03, user decisions).**
- **The battery:** a fixed set of analytics now runs automatically whenever the focus is assigned (attempt start after descent, `refocus`) and whenever new code is tested (a `candidate` snapshot after each delegation that changes the tree). It is a call tree, hot lines and a sampling profile, plus timing and memory on candidates. See §7.2.
- **Tools:** `measure_candidate` is removed (`budget.max_candidate_measures` is deprecated and ignored). The on-demand profiling tools stay for deep dives.
- **One cProfile run:** the descent now comes from the same single run, instead of up to 7.
- **Time budgets:** all profiling drivers now cut their iteration counts to a time budget (`_sw_common.budget_iterations`), since harnesses are now ≥1 ms per call.
- **First live run** (2026-12-03): `spinwright run` on `reduce_to_frame_a1`, 2 patches, from the unchanged code, Opus + Haiku.
  - **Result:** both accepted, **−82.9%** in total (5,784 → 992 µs), 213k tokens, 205 s. The previous run (with `measure_candidate`) took 369k tokens and 273 s for −67.5%.
  - **Iteration 1:** the radix-sort patch, −65.1%, `recommend`, **38k tokens**, 3 supervisor rounds, no profiling tool calls.
  - **Iteration 2:**
    - The descent stopped before `TypeBlocks.sort`.
    - Two candidate snapshots (−2.7%, then +49.4% after a fix delegation); −53.7% step, −82.9% vs unchanged.
    - **Review `not_recommended`:** the fast path cast the key column to the shared dtype, so label types changed and int64 keys above 2**53 could merge groups. `verify()` didn't catch it.
    - It was accepted only because the review was still advisory. That led to the review gate (§7.6).


**Token trim and harness sizing (2026-12-03).**
- **Trigger:** static-frame PR #1213 (`test_pivot_core_b`, review PR at −18.1% Callgrind; the user plans to merge it). Its supervisor used 487k tokens: after its last `measure_candidate` it spent 4 more rounds reading source with a 40k+ context.
- **Token trim:** the last `measure_candidate` result now carries a `next_step` telling the supervisor to finish (or delegate one last fix), and the prompt says to end promptly once measurements are used up.
- **Harness sizing:** that harness ran ~0.16 ms per `run()` call. Extraction now enforces `min_run_seconds` (1 ms) with worker sizing rounds (§5.3).


**Formatting step (2026-12-03).** `spinwright run --format-command` (Action input `format_command`, default `ruff format`; static-frame's stub sets `nox -s format`) runs the repo's formatter as the last step on the branch, keeping only spinwright's files (§10.5). I checked it against the scratch workspace's two reduce patches: it fixed patch 1's out-of-order import and reformatted the new helper, and reverted the formatter's changes to the harness files. The static-frame stub change is uncommitted there.


**Gate against the unchanged code (2026-12-02, user decision).**
- **The decision:** stacked patches count. The threshold stays at 20%, measured against the code before any spinwright patch. Each stacked patch must add at least 5% of its own (`min_step_improvement`). See §6.3.
- **What prompted it:** on `reduce_to_frame_a1`, the `_slice_blocks` patch alone is −17% (below the gate), and the `order='F'` patch alone is about −21%. Stacked, the two reach about −47%.
- **Lowering the threshold:** considered and declined, to avoid many small changes. The deeper analysis tools are already producing more substantial suggestions.
- **Not yet exercised in a live LLM run.**
- **First run after the reset:** 2026-12-02, `spinwright run` on `reduce_to_frame_a1`, `max_patches_proposed = 2`, Opus + Haiku.
  - **Iteration 1: accepted, −63.8%** (Callgrind unavailable on macOS, so wall time). Median 5,317 → 1,978 µs, review `recommend`, 65k tokens, 76 s, 1 delegation, 1 `measure_candidate`.
    - **The patch:** `_argsort_stable` in `type_blocks.py` stable-sorts small-range integers through a shifted uint8/uint16 view, so NumPy uses its O(n) radix sort.
    - **Rediscovered:** it is the same idea as the earlier `frame_group_c` patch `cf92497`, found again from the unchanged code.
  - **Iteration 2: no edits** (119k tokens), so the stacked gate wasn't exercised live.
    - Iteration 2 picked `_prepare_items`, but the descent led back to `Frame._axis_group_iloc_items`, iteration 1's final focus.
    - **Possible follow-up:** stop the descent at an already-explored function.
- **Descent fix and first live stacked gate:** same setup as the run above, again from the unchanged code. The focus descent now stops before functions that earlier iterations of the run worked on (`analyze_focus(avoid=...)`).
  - **Iteration 1: accepted, −61.2%**, review `recommend`, 81k tokens. It found the radix-sort idea again: `argsort_stable_narrow` in `util.py`.
  - **Iteration 2:**
    - **Descent:** it stopped at `Frame._axis_group_loc_items`, as intended.
    - **Outcome: accepted, −14.4% step, −67.5% vs unchanged code**, the first live use of the stacked gate. Commit message: `(-14% median walltime; -67% vs unchanged code)`.
    - **The patch:** for `as_array=True` grouping, it splits `TypeBlocks.sort_ordering` out of `sort`, takes the values once in sorted order, and serves the groups as views. It adds about 30 lines in `_axis_group_iloc_items`.
    - **Review: neutral.** Peak memory +9%. It adds a second sorted path with its own label rebuilding, and the review asked for tests of multi-key axis=1 grouping.
    - **Cost:** 288k tokens (worker 132k).
  - **Total:** 369k tokens, 273 s; median 5,408 → 1,760 µs.
  - **Takeaway:** the stacked rule let in a complementary patch that's real but modest. The review's `neutral` verdict is exactly the input for the review-gating decision (next step 3).
- **Scratch workspace reset (2026-12-02):** the code in `../spinwright-sf/repo` is back to upstream `0b1e2fc`. The reset is one spinwright-authored commit, `2dabc0d`, made by checking out every non-corpus path that differed from `0b1e2fc`. The extraction harnesses in `spinwright/` stay. Before each eval run, reset the same way: `git checkout <unchanged> -- <changed code paths>`, then commit with `spinwright@localhost`.


**Deep call graph (2026-12-02).** `call_graph` now returns the whole call tree (gprof2dot-style, as text) rather than one level of callers/callees; see §8.2. This was prompted by the user's earlier static-frame workflow (`static_frame/profile/__main__.py` `graph()` → gprof2dot), where the bottleneck was often several levels below the suspected function. With no qualname it covers the whole run. On `reduce_to_frame_a1` it shows `TypeBlocks._slice_blocks` at 49% self time, 10 levels below `run()` (~4k chars). The brief now carries the tree below the final focus, and the supervisor prompt says to check the whole-run tree before settling on a fix. Relative `file:line:func` locations, as the tools print them, now resolve in all analysis tools.

Live runs on `reduce_to_frame_a1` (2026-12-02, Opus + Haiku):

| Run | Start state | Outcome | Review | Supervisor rounds / tokens (in) | Worker tokens (in) | Used `call_graph`? |
|---|---|---|---|---|---|---|
| 1 | with `2872852` (`order='F'` in `blocks_to_array_2d`) | **accepted, −33.1%** (patch in `_slice_blocks`: column-wise gather for tall, narrow blocks) | neutral | 10 / 129k | 42k | no; the brief's tree pointed at `_slice_blocks` |
| 2 | original code (both reduce patches reverted) | rejected: no edits (measures −0.4%, +3.4%) | – | 12 / 186k | 250k (one worker ran 16 rounds) | yes, once (tree had the home-caller bug below) |
| 3 | original code, tree fixed | rejected, −12.5% (peak memory −27%) | neutral | 12 / 202k | 97k | no |

- **Home-caller bug, found and fixed after run 2.** Each shared function is meant to be expanded under the caller that sends it the most time. To keep the tree free of loops, the first version only allowed callers placed earlier. On reduce, that put `TypeBlocks.from_blocks` (40%) under `ReduceAxis.to_frame` via a 0.2% edge instead of under `_extract`. The rule now uses the largest shown caller, falling back to an earlier-placed one only to break a loop. A regression test covers it.
- **`_slice_blocks` is a real hot spot.** It takes 38.5% self time on the original code, so it is not an artifact of `2872852`.
- **The supervisor rarely calls the whole-run tree.** Even so, it went after the sort/slice path in all three runs, so the brief's tree is doing the work.
- **Outcomes vary a lot between runs.** Measured gains ranged from 0% to −33% for the same target. More samples are needed before tuning further (next step 2).


1. **Run the Action on static-frame** (after committing the stub there; see "Before releasing" item 3). It's the first CI run of the supervisor/worker pipeline, the analysis tools and `measure_candidate`. Check:
   - that `prep` installs `line_profiler` / `pyinstrument` on the runner;
   - that the per-role progress lines and the review show up in the step log and in PR.md;
   - the tokens and wall-clock time against the 15-minute budget.

   First run (2026-12-03, run 47003053212, `test_pivot_core_b`, Opus + Haiku):
   - The pipeline worked end to end. Focus descended Frame.pivot → pivot_core → `pivot_records_items_to_blocks`.
   - 2 delegations and 2 `measure_candidate` calls. The patch was accepted: Callgrind −51.4%, wall time −60.8%, review `recommend`. 182k tokens (supervisor 146k, worker 36k), 442 s for the loop.
   - **The Open PR push was rejected**: "refusing to allow a GitHub App to create or update workflow … without `workflows` permission". `master` had moved during the run with a change to `.github/workflows/spinwright.yml`, and GitHub compares a new branch with the default branch. The fix is in `optimize.yml`: the Open PR step now rebases the spinwright branch onto the current default branch before pushing, and fails with a clear error on a conflict. Not yet verified in CI; re-run the Action.
2. **Gather more samples** before tuning further. Everything since 2026-11-30 is based on 1–2 runs per version on 5 static-frame tests. A few runs per test, ideally with the structured logging from next step 1, would separate prompt effects from run-to-run variance.
3. ~~**Decide whether a `not_recommended` review should gate**~~ *Done 2026-12-03: it blocks (§7.6).*
4. **Then release 1.1.0** ("Before releasing" above).

Scratch state (2026-12-02):
- **Current branch:** `../spinwright-sf/repo` is on branch `master`. Its code equals upstream `0b1e2fc`, after reset commit `2dabc0d`.
- **Earlier accepted patches**, still in its history:
  - `cf92497`: frame_group_c, −59%.
  - `de3eed3`: pivot, −37%.
  - `2872852`: reduce, `order='F'`.
  - `7a671da`: reduce, `_slice_blocks`.

  `git show` recovers any of them.
- **Branch `sw-live-run-1`** keeps the first live run's patch (`ae72f13`).

### Suggested next steps

1. ~~**Make model evaluation systematic**~~ *Partly done 2026-12-04: `spinwright eval` (§20) has suites, pairs, a fixed judge, per-role tokens, a price table and a report. Per-turn JSONL logs remain.* (M6 logging): per-turn JSONL logs; per-role and per-model token and cost accounting (OpenRouter returns `cost`; Anthropic and OpenAI need a price table); retained profiler output; and a `report` command tabulating runs by (supervisor, worker) × test. This is the basis for the prompt tuning above and for choosing default pairings.
2. **Evaluate pairings on static-frame** (now: run `eval.yml` with `evals/pairs/ollama-2026-12.toml`, §20): Opus+Haiku (default), Opus+`ollama/glm-5.2`, Sonnet+Haiku, and single-model Opus as a control. Revisit whether the reviews should ever gate (§16 Q6).
3. **Reduce cost per run:**
   - Extraction reuse keyed on the test file's SHA.
   - Baseline caching.
   - Counting extraction tokens (worker plus harness review) against the budget.
   - A cheap model summarizing large tool outputs before they reach the supervisor (§18).
4. **Revisit loop defaults** once there's per-model data: `max_patches_proposed`, wall clock, `max_worker_delegations`, and whether the wall-time fallback should use a stricter threshold.
5. **Improve search quality:** line_profiler-driven depth-first descent (§18), then LLM candidate ranking with iteration over the top K candidates.

## 20. Evals (model pairs)

**Purpose:** compare (supervisor, worker) model pairs, starting with open-weight models on Ollama Cloud, on a fixed benchmark. One-off runs can't separate model quality from run-to-run variance. Added 2026-12-04.

**User decisions:**
- **Runs in a GHA matrix** on Linux, so the Callgrind gate is deterministic.
- **Suites pin a changeset and frozen harnesses**, so every pair optimizes identical code and extraction variance is excluded.
- **A fixed Claude judge** reviews every patch: `anthropic/claude-opus-5-5`, or `claude-sonnet-5-5` for less cost. The judge may not appear in any pair.
- **The first roster is open-weight only**; the judge is the only Anthropic model.

### 20.1 Suites (`evals/suites/<name>/`)

`suite.toml` holds:
- `name`, `repo` (a public clone URL) and `commit` (a full SHA);
- `python`, `requirements`, `extras` (for prep);
- `[config]`: spinwright config overrides, the same sections as `spinwright.toml`, fixed for comparability;
- `[[case]]` entries: `id`, `nodeid`, `harness` (a path under `harnesses/`), `regression` (pytest paths; the default is the test's file), and an optional `commit` (a full SHA; default: the suite's) that pins this case's target code.

Harness `.NOTES.md` files sit next to the harnesses.

Loading is strict (`evals/suite.py`): unknown keys, missing harnesses, duplicate ids, a non-SHA commit and bad config all raise.

`suite_hash` (16 hex chars) covers `suite.toml` and every harness and NOTES file. Each case also has a **case hash**: the settings all cases share (repo, commit, python, requirements, extras, `[config]`), plus the case's resolved commit, nodeid, regression paths, harness and NOTES. Both are recorded in each result. `eval report` refuses, without `--allow-mixed`, cells from different suites or from different versions of one case. Older cells without a case hash use the suite hash.

There are two kinds of suite:
- **Snapshot suites** (`sf-2026-12`) pin every case to the suite commit and **are never edited**. When the target moves on, freeze a new one.
- **Accumulating suites** (`sf-finds`) collect in-the-wild finds: tests where a real run found a good optimization. Cases are only ever appended, each pinned to the unchanged commit that run improved. Earlier cases keep their case hash, so their results stay comparable as the suite grows.

Freeze a new suite:

`spinwright eval freeze <ws> --suite evals/suites/<new> --name <new> --case NODEID... [--repo URL] [--python] [-r FILE] [--config-file F]`

- `<ws>`'s code must be its unchanged commit; only corpus harnesses may differ.
- Each harness must pass its sanity check and take at least `min_run_seconds` per `run()`.
- A failed freeze removes what it wrote.

Append a find to an accumulating suite:

`spinwright eval freeze <ws> --suite evals/suites/sf-finds --add --case NODEID... [--note TEXT]`

1. Prep a workspace at the find's extraction commit, which is the spinwright commit that added the harness. It is on the find's PR branch, and its parent is the unchanged code:
   `spinwright prep <repo-url> -w WS --ref <extraction sha> -r <requirements>`.
2. Run `freeze --add`. It validates the harness there, like `freeze` does. It copies the harness and NOTES, appending `__<commit12>` when the same test is already frozen at another commit. It then appends a `[[case]]` with `commit = <unchanged sha>` when that differs from the suite commit, plus `--note` as a comment.
3. The same test at the same commit is refused. A failure restores `suite.toml` and removes the copied files.

Each cell is prepped at its case's commit, so one accumulating suite can span many target commits. Python, requirements and `[config]` are suite-wide; a find that needs different ones goes in a new suite.

**`sf-2026-12`:** static-frame `35625b55` (master on 2026-12-04, the commit PR #1215 ran on).
- **Cases:** `pivot_core_b` (the 31 ms harness from #1215's CI run), `reduce_to_frame_a1` and `frame_group_c` (harnesses from the scratch workspace).
- **Config:** single-shot, `nox -s format`, ruff lint.
- **Left out:**
  - `pivot_core_a`: its old harness runs 0.12 ms, below the 1 ms minimum;
  - `type_blocks_group_d`: no harness. Extract it (and re-extract `pivot_core_a`) at this commit for a later suite.

**`sf-finds`** (accumulating): static-frame finds, suite commit `35625b55`.
- **`index_hierarchy_intersection`** (from PR #1217; `claude-opus-5-5` + `claude-haiku-5-5`, test picked by grouped selection, §5.1): `assume_unique=True` on the `intersect1d` loop in `index_hierarchy_intersection`, for −78% Callgrind instructions and −86% wall time. The harness was frozen from the PR's extraction commit `c2277eee`. The case tests whether a pair can follow a profile down to a one-line root cause inside NumPy (`_unique_hash`).

### 20.2 Rosters (`evals/pairs/<name>.toml`)

A roster has `judge` plus `[[pair]]` entries (`name`, `supervisor`, `worker`).

`ollama-2026-12`, all models from ollama.com/library on 2026-12-04, using the bare slugs:

| pair | supervisor | worker |
|---|---|---|
| `glm` | `glm-5.4` | same |
| `ergo` | `ergo` | same |
| `muse` | `muse-spark-open` | same |
| `glm+minimax` | `glm-5.4` | `minimax-m3.1-flash` |
| `muse+mimo` | `muse-spark-open` | `mimo-v2.6-flash` |
| `ergo+beam` | `ergo` | `beam` |

Held back for a later round: `hy4`, `inkling-2-small`, `mistral-large-4` and `kimi-k3.1-pro`.

`evals/prices.toml` has each model's USD per 1M tokens (input, cache read, output) from its library page. The judge's tokens are not costed.

### 20.3 Commands

| Command | What it does |
|---|---|
| `eval preflight --pairs P [--out F]` | One tool-calling round trip per distinct model, judge included, through our providers. Catches bad slugs and keys, missing tool calling, and response quirks. Exits 1 if the judge fails. |
| `eval matrix --suite S --pairs P [--repeats N] [--cases a,b] [--only-pairs x,y] [--preflight F] [--max-cells 256]` | Prints `{"include": [cells]}` for a GHA matrix. Cases are outermost; pairs using a model that failed preflight are dropped. |
| `eval run-cell --suite S --case ID (--pairs P --pair NAME \| --supervisor-model/--worker-model/--judge-model) [--repeat K] [--workspace WS] --out DIR` | Runs one cell (§20.4). Exits 0 even when the cell errored. Trailers: `CELL=… STATUS=… SUCCESS=… GAIN=… ERROR_KIND=…`, `CELL_JSON=…`. |
| `eval freeze WS --suite S (--name N \| --add) --case NODEID... [--note T] [--repo URL] [--python V] [-r FILE] [--config-file F]` | Freezes a new suite, or appends cases to an accumulating one (§20.1). |
| `eval report RESULTS... [--prices F] [--out DIR] [--allow-mixed]` | Writes `report.md` (by pair, pair × case, errors) and `cells.csv` (one row per cell). |

### 20.4 A cell (`evals/cell.py`)

1. **Workspace:**
   - A prepped `--workspace` is force-reset to the suite commit on branch `spinwright/eval-<cell id>`. Untracked files are cleaned; ignored files are kept.
   - Otherwise one is cloned and prepped at the commit.
2. **Harness:** the case's frozen harness (and NOTES) is copied into the corpus dir and committed as `spinwright@localhost`. The unchanged code is therefore the suite commit, and `base_sha` is the harness commit.
3. **Loop:** `run_loop` with `make_roles(supervisor, worker)` and the suite's config. It is exactly `spinwright run`'s path, without the PR.
4. **Regression:** `run_regression_check` on the case's `regression` paths when a patch was accepted.
5. **Judge:**
   - Every iteration the pair's own reviewer saw (measured, verify passing, with a diff) is re-reviewed by the judge through `review_patch(gating=False)`.
   - The pair's review stays the production gate. The judge's verdict is only for scoring.
   - The judge's message reports the measurement gate separately from the outcome (`OptimizationResult.measurement_passed`). Before 2026-12-07 it said "Measurement gate: NOT passed" for any rejected patch, including ones only the pair's review rejected, and the judge called that flag contradictory.
   - For a patch the pair's review rejected, the judge also gets that review's summary, performance and complexity text, with an instruction to check the claims itself.
   - A rejected (reverted) patch is re-applied with `git apply` for the judge's review and reverted afterwards, so `read_source` shows the patched code. If it no longer applies, the judge is told it reads the code without the patch.
6. **Outputs:**
   - `cell.json`, holding:
     - identity: suite name, hash and commit; the cell; the spinwright version and git SHA;
     - `status` (`ok`/`error`), `error_kind`, `stage`, `stop_reason`;
     - `accepted` (surviving), `success`, `regression`, `best` (the best iteration's summary);
     - `iterations[]`: gains, pair review, judge verdict and text, supervisor rounds, tool calls by name, delegations, worker rounds, snapshots, peak memory;
     - `tokens` per role (supervisor incl. its review, worker, judge), each split into input, output, cache read and cache create;
     - `elapsed_seconds`.
   - `run/run_summary.json`.
   - `diff.patch`.

**Time limits:**
- **Attempt:** `budget.max_attempt_minutes` (the suite sets 30) is a hard limit on the supervisor and worker conversations, counted from the start of the attempt. At half the limit, if nothing has been delegated yet, the supervisor is told once to stop reading and delegate now (run 3: glm-5.4 read for the whole 30 minutes in some cells and ended without delegating); this uses `run_conversation(tool_result_note=…)`, a callback whose returned string is appended to the last tool result. Five minutes before it, the supervisor gets a wrap-up note: end the turn, or delegate one small fix or revert. Once it passes, no new request is sent; a worker cut off mid-delegation skips its candidate snapshot; the orchestrator then formats, lints, measures and gates the current tree as usual. The conversation's `stop_reason` is `deadline`.
- **Review:** the gate review and the judge are capped at `max_review_turns` (12) and `max_review_minutes` (10). Two turns before the turn cap, or 3 minutes before the time cap, the reviewer is told to submit its verdict now. A review cut off without a verdict records `unknown`, which doesn't block the gate.
- **Cell:** `run-cell --timeout-minutes` (eval.yml passes 75; the job limit is 90) stops the cell wherever it is via SIGALRM (a `BaseException`, so inner `except Exception` blocks don't swallow it) and writes `cell.json` with `error_kind = "timeout"` and the stage reached.
- `budget.max_wall_clock_minutes` is unchanged: it is only checked between iterations.

**Errors never raise.** Any exception (model construction, workspace, loop, provider) becomes `status="error"`, with the stage and an `error_kind` from `classify_error`: `context_length`, `rate_limit`, `auth`, `model_not_found`, `timeout`, `provider`, `baseline` or `other`. A failed judge review is recorded as verdict `error` and doesn't fail the cell.

### 20.5 Scoring

- **success** = a patch survived the gate and the regression check, and the judge didn't say `not_recommended`.
- **gain** = the best measured primary-metric improvement of any attempt, accepted or not.
- **Report per pair:**
  - success and accepted counts;
  - median and best gain over `ok` cells;
  - judge recommend/neutral/not counts;
  - errors by kind;
  - median tokens per role (input + output + cache read);
  - median minutes and median cost.

  Pairs are sorted by success rate, then median gain.

### 20.6 GHA (`.github/workflows/eval.yml`, `workflow_dispatch`)

**Inputs:** `suite`, `pairs`, `repeats`, `cases`, `only_pairs`, `max_parallel` (default 4).

**Jobs:**
- **`plan`:** installs spinwright from the checked-out ref, runs preflight (results go in the job summary), then `eval matrix --preflight`.
- **`cell`:**
  - matrix, `fail-fast: false`, 90 min (above run-cell's 75-min `--timeout-minutes`);
  - valgrind (a copy of `optimize.yml`'s cache steps), and a pip cache keyed on the suite;
  - `pip install .` plus ruff;
  - `eval run-cell --workspace /tmp/sw-eval-ws`;
  - uploads `cell-<id>` artifacts.
- **`report`:** runs `if: always()`. It downloads `cell-*`, runs `eval report --prices evals/prices.toml`, and writes the job summary plus an `eval-report` artifact.

**Secrets:** `OLLAMA_API_KEY` for the pairs and `ANTHROPIC_API_KEY` for the judge. `OPENAI_API_KEY` and `OPENROUTER_API_KEY` are passed through for later rosters.

**First full eval:** 6 pairs × 3 cases × 2 repeats = 36 cells.

**Status (2026-12-04):**
- A live preflight passed for all 7 models (judge + 6), at 1–7 s each.
- **Local smoke cells** (`pivot_core_b`, `glm`; macOS, so a wall-time gate):
  - **r1:** the harness ran correctly end to end, but the cell scored 0. glm-5.4's supervisor spent a whole 8,192-token reply on hidden reasoning (7 rounds, 29.5k output tokens) and the conversation ended without delegating. This led to the `max_tokens` retry in dispatch (§4.1).
  - **r2**, with the retry:
    - The retry worked: a reply that hit 8,192 completed at 16,384.
    - The supervisor delegated twice. The first worker used all 20 rounds, including 13 `run_python` calls, despite the prompt's no-benchmarking rule.
    - The pair's own glm-5.4 reviewer was re-reading source in a loop when a network drop hung the request. The cell was killed after 35 min, so no result.
  - **The hang:** providers use the SDKs' default request timeout (600 s, with retries). A dropped connection can stall a cell for ~30 min; on GHA the cell's 60-min job timeout bounds it.
- **First GHA run** ([run 47405885510](https://github.com/spinwright/spinwright/actions/runs/47405885510); `pivot_core_b`, 1 repeat, judge Sonnet 5.5):
  - **`glm+minimax`: success.** Callgrind −88.5% (wall −86%); pair review and judge both `recommend`; regression passed. 44 min, ~$1.49. The patch adds a vectorized `func=None`, single-group-field path to `pivot_records_items_to_blocks`, with a fallback to the general path.
  - **`glm`: killed by the 60-min job limit, nothing uploaded.** Setup and baselines took 6 min, the supervisor + 4 delegations 29 min, and the final measurement 2 min. The pair's glm-5.4 reviewer then ran 23+ min and 27 turns, each calling `read_source` twice, with context growing from 3k to 75k tokens, and never submitted.
  - **The slow part was glm-5.4 as supervisor and reviewer, not the worker.** Its hidden-reasoning turns produced 5–16k output tokens at 1–4 min each. The minimax worker's first delegation (8.5 min) was slower than glm's (2.5 min).
  - This led to the time limits above.
- **First full GHA run** ([run 47480959768](https://github.com/spinwright/spinwright/actions/runs/47480959768); 6 pairs × 3 cases × 1 repeat, judge Sonnet 5.5): all 18 cells finished (longest 34 min).
  - Successes: muse 2/3; ergo, muse+mimo, glm and ergo+beam 1/3 each; glm+minimax 0/3. Median cost per cell ran from $0.63 (muse+mimo) to $2.28 (glm). With one repeat, the ranking is a weak signal: glm+minimax went from −88% in the first run to 0/3 here.
  - glm-5.4 supervisors hit the 32,768-token ceiling in 3 of 6 cells and ended without delegating or with no edits.
  - Two `frame_group_c` cells (glm+minimax, muse+mimo) reached the attempt deadline with workers exhausting 20 rounds and no diff.
  - Three patches gamed the repeated `run()` calls with cross-call caches (a global dict keyed on `id(frame)`, a cache on mutable TypeBlocks); the reviewers caught all three (one only by the judge). The supervisor and worker prompts now forbid caches that persist across calls.
  - Pair review and judge disagreed on two `pivot_core_b` patches (−80%, −81%): the pair's reviewer rejected them over boolean index keys, the judge recommended them, while seeing a wrong "gate NOT passed" flag and the reverted tree. Both are fixed above (§20.4, step 5).
  - One gate review (muse, `pivot_core_b`) ended without a verdict, so the patch was accepted unreviewed.
- **Run 3** ([run 47887112052](https://github.com/spinwright/spinwright/actions/runs/47887112052); 6 pairs × 3 cases × 2 repeats, judge Sonnet 5.5): all 36 cells finished (longest 47 min).
  - Successes: muse 4/6, ergo 4/6, glm 3/6, muse+mimo 3/6, ergo+beam 2/6, glm+minimax 0/6. Median cost per cell: glm+minimax $0.73 to muse $3.60.
  - glm: best quality when it delivers (judge 3 recommend, 0 not; gains 74–92% on `pivot_core_b`), but slowest (33 min median); 4 of its 12 supervised cells ended with no delegation (truncation at the ceiling, or the attempt deadline after reading for 30 min).
  - glm+minimax: 0/6 again; minimax workers used all 20 rounds without an edit in 6 delegations.
  - No cross-call caches this time (the new prompt rule). The judge now checks the pair reviewer's claims ("I confirmed the pair reviewer's main objection"), and the two mostly agree.
  - `frame_group_c`: 1/12 successes in total; the ~25% patches defer `FrozenAutoMap` construction in `Index._extract_iloc`, which both reviewers reject (duplicate positions skip the uniqueness check; `copy()` and pickle break).
  - `reduce_to_frame_a1` is a harness artifact. Like its test, the harness constructs `ReduceDispatchAligned` directly, which bypasses the `group_source` fast path that `_reduce_dispatch` (the public `.reduce` route) already wires in. Most of the 61.7% gains just infer `group_source` for direct construction, so every pair finds the same win, and it says little about the public API. The judge called one such patch "tuned to a benchmark".
  - 4 gate reviews ended `unknown` (patch accepted unreviewed): 3 lost their last turns to truncation retries, and 1 ended its turn without calling `submit_review`. Both are fixed above (§4.1). The suite's config changed with them, so its hash changed (`6fa42154…` → `5626cbbf…`), and this run's cell won't merge into reports with later ones.
