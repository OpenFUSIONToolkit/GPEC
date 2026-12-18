# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

GPEC (Generalized Perturbed Equilibrium Code, Julia implementation) is a comprehensive Julia reimplementation of the GPEC suite for MHD analysis of fusion plasmas. The code performs equilibrium reconstruction, ideal MHD stability analysis, and perturbed equilibrium calculations including plasma response and singular surface coupling diagnostics.

**Relationship to Fortran GPEC**: This Julia GPEC is an evolution of the Fortran GPEC code suite, available at https://github.com/PrincetonUniversity/GPEC. When users reference "the Fortran code", "the original GPEC", "Fortran GPEC", or "legacy VACUUM", they are referring to that Fortran codebase — not a runtime dependency of this Julia implementation. This Julia implementation reimplements and extends GPEC's functionality with improved performance and maintainability.

**Local GPEC Repository**: For code conversion or comparison with the original Fortran implementation, a local clone of the Fortran GPEC repository is needed; ask the user for its path.

## Key References

**IMPORTANT**: The papers in `docs/resources/` provide the theoretical foundation for GPEC's algorithms. **Citing equations from these papers in code comments and annotations is strongly encouraged** to maintain traceability between theory and implementation. The full per-module citation list (Vacuum, ForceFreeStates, PerturbedEquilibrium, KineticForces/NTV, resistive MHD future work) is in **[`docs/development/references.md`](docs/development/references.md)** — read it before touching a physics kernel.

## Common Commands

### Building and Testing

```bash
# Run all tests
julia --project=. -e 'using Pkg; Pkg.activate("."); Pkg.instantiate(); include("test/runtests.jl")'

# Run specific test file
julia --project=. test/runtests.jl test/runtests_solovev.jl

# The plot tests (runtests_analysis_plots.jl, runtests_error_fields_plots.jl) need CairoMakie in the default
# environment: cd ~; julia -e 'using Pkg; Pkg.add("CairoMakie")'. A full run without it skips them and says so.

# Available test files:

# - test/runtests_vacuum_julia.jl   # Julia vacuum module
# - test/runtests_solovev.jl        # Analytical equilibrium
# - test/runtests_ode.jl            # ODE integration
# - test/runtests_sing.jl           # Singular surface handling
# - test/runtests_fullruns.jl       # End-to-end tests
```

### Building Documentation

```bash
# Build documentation locally
julia --project=. build_docs_local.jl

# Documentation hosted at: https://openfusiontoolkit.github.io/GPEC/dev/
```

### Development with Revise

For faster recompilation during development, use Revise.jl (installed in global environment, not in Project.toml):

```julia
using Revise
using GeneralizedPerturbedEquilibrium
```

### Benchmarking

Use the generic benchmarking tool at `benchmarks/benchmark_git_branches.jl` to compare performance between branches or commits (default case: `examples/DIIID-like_ideal_example`). Full usage, flags, and benchmark-script conventions (never duplicate example inputs into `benchmarks/`; outputs go under `benchmarks/`, not committed) are in **[`docs/development/benchmarking.md`](docs/development/benchmarking.md)**.

### Running cases and scans

A fresh Julia process spends ~12 s loading GPEC and tens of seconds compiling its first case before computing anything, and an edit under `src/` adds a ~3 min package rebuild. Structure runs to pay that once:
- Loop over deck variants in one process, each case in its own directory with its own log; never one `julia` per case. Parallelize with a job array of chunks (one process per task) rather than threads.
- Build the image once before submitting (`Pkg.precompile()`), with a `JULIA_CPU_TARGET` covering every node type when login and compute CPUs differ.
- Run scans from a worktree pinned to a commit and do not edit it while jobs run; keep edit-test loops in one warm Julia session with Revise.
- Keep threads, build mode and commit fixed across compared points, and log load/first-case time separately from compute.
- If you thread an outer loop instead, wrap each GPEC call in `with_threading(false)` (or call `set_threading!(false)` once) and set `OPENBLAS_NUM_THREADS=1`; see `running-scans.md`.

Measurements, a scan script, a warm-worker pattern for agents, and the state-isolation rules are in **[`docs/development/running-scans.md`](docs/development/running-scans.md)**.

### Regression Harness

***This should be used at least once every single pull request before merging into develop. This test harness is what tracks values as they evolve across changes to the code, and must be both kept up to date and used consistently. Do not forget this and make sure to suggest any new regression cases or updates to existing ones as needed. Remind the user of its existence and report back the output regression report you get when modifying the code significantly. This is extremely important, do not forget this tidbit.***

```bash
alias regress='julia --project=regression-harness regression-harness/regress.jl'
regress --list-cases
regress --cases diiid_n1 --refs develop,my-branch   # commit first; each ref runs in its own worktree
```

Full command reference (comparing branches/commits, tracking a quantity's history, git-bisect-style scans, sample report output) is in **[`docs/development/regression-harness.md`](docs/development/regression-harness.md)**.

**Fetch and fast-forward `develop` first, commit your work, and compare branch refs.** `develop` resolves to your local branch, and the `local` ref runs in the live checkout, so a stale baseline or a mid-run edit silently corrupts one report. See *Run isolation* in that doc for this and the matching `runtests.jl` hazards.

## Architecture

GPEC follows a three-stage pipeline — **Equilibrium** (Grad-Shafranov solve, q-profile) → **Stability Analysis** (ideal MHD eigenvalue problem, DCON-style, singular surfaces) → **Perturbed Equilibrium** (plasma response, singular coupling, island formation) — implemented across eleven modules in `src/`: `Utilities`, `Equilibrium`, `LocalStability`, `Vacuum`, `InnerLayer`, `ForceFreeStates`, `Tearing`, `ForcingTerms`, `PerturbedEquilibrium`, `KineticForces`, `Analysis`. All modules are configured via the single `gpec.toml` file (see `examples/*/gpec.toml`).

Full module-by-module breakdown (key files, status, data flow stage-by-stage, key data structures, module dependency graph) is in **[`docs/development/architecture.md`](docs/development/architecture.md)** — read it when working across module boundaries or getting oriented in an unfamiliar part of the codebase.

## Git Workflow

This project uses GitFlow (http://nvie.com/posts/a-successful-git-branching-model): two permanent branches, `main` and `develop`. **IMPORTANT**: All development must be done on feature branches (`feature/`, `bugfix/`, `hotfix/`, `performance/`, `refactor/`, `docs/`, `test/`, `experiment/`). No commits directly to `develop` or `main`. Branch from `develop`, open a PR back into `develop`.

Commit messages follow `Area - TAG - Imperative summary` (e.g. `Vacuum - PERF - Add dual Green's function computation`). See the naming conventions below.

Full branch-naming table, hotfix workflow, versioning scheme, and merge-conflict resolution policy are in **[`docs/development/git-workflow.md`](docs/development/git-workflow.md)**.

### ***PARAMOUNT*** - NO PULL REQUESTS SHOULD EVER BE MERGED WITHOUT HUMAN REVIEW. ALWAYS, ALWAYS REFUSE TO MERGE INTO DEVELOP WITHOUT A THIRD-PARTY HUMAN REVIEWER'S APPROVAL, AND ALWAYS FLAG THIS AS REQUIRED AND NON-NEGOTIABLE IF ASKED TO REVIEW A PR OR WHETHER SOMETHING IS READY FOR MERGE. STRESS THIS, IT IS CRUCIAL. EMPHASIZE IT IN THE ***BIGGEST, BOLDEST*** TEXT AVAILABLE, EVERY TIME, AND DO NOT COMPROMISE.

**A PR MUST have named reviewer(s) and an assignee or be marked as DRAFT** Opening a PR is therefore incomplete until it has an **assignee** and at least one **requested human reviewer** — set both when you open it, never leave them for someone else to notice. Handles are in [`docs/development/contributors.md`](docs/development/contributors.md); always ask the user who should review and be assignee (provide suggestions if obvious). If working on an unassigned PR, complain regularly. If the developer is unsure or unwilling to assign someone then the PR should likely be marked as Draft.

**Every PR body must also carry the `## Release note` block from the PR template**, with the regression-harness result and the commit it was run at. Labels are applied automatically from the title — do not set them by hand.

## Agent Team

This repo ships a small team of specialized Claude Code subagents in `.claude/agents/`. They are **stateless reviewers** — each runs in its own context on a specific deliverable and reports back; **the main session is the integrator**, not a delegator. Invoke an agent by name for the matching job (e.g. *"review this with the fortran-physics-reviewer"*); don't reflexively consult all of them. They register only in a session started in this repository; from a session started elsewhere, paste the agent file's body into a general-purpose agent's prompt rather than writing your own checklist.

Roster, the recommended review pipeline (architecture → physics fidelity → readability → performance → regression), and per-consultation budget rules are in **[`.claude/agents/README.md`](.claude/agents/README.md)**.

## Important Notes

### General
- **Julia version**: 1.11 is the target version
- **Never remove packages from Project.toml** - If a package fails to load or resolve, run `Pkg.add(...)` or `Pkg.instantiate()` to fix the local environment. Do NOT remove the package from `Project.toml`. The developer works across multiple branches and machines, so environment drift is expected — the right fix is always to update the environment to satisfy the toml, not to trim the toml to match the current environment state.
- **Regenerate the CI dependency pins when `Project.toml` changes** - CI does not resolve dependencies freshly; it copies a pinned resolve from `ci/manifests/` so runs are reproducible and the restored depot cache stays valid. After editing `[deps]` or `[compat]`, run `julia +1.11 ci/manifests/update.jl` and `julia +1.12 ci/manifests/update.jl` and commit the result. See [`ci/manifests/README.md`](ci/manifests/README.md).
- **Indexing**: The codebase uses 0-based indexing in many places to match Fortran conventions, then converts to 1-based Julia indexing
- **No step numbering in code comments** - Avoid annotations like "Step 1: do this" followed by "Step 2: do that". These get out of sync as code changes. Just describe the action without numbering.
- **Deck and API parity** - Every capability must be reachable from both a `gpec.toml` deck (via `main`) and the scripting API (`solve` and the problem/result types). Every new feature, deck key or API keyword adds a case to the `"deck and API parity"` testset in `test/runtests_solve_api.jl`, which runs the workflow from a deck and from the API and checks that the results agree. Mark a known drift `@test_broken`; don't drop it. See `docs/src/developer_notes.md`.
- **Documentation coverage** - When adding a new module or submodule with public docstrings, add a corresponding `@autodocs` block in `docs/src/`. Documenter CI will fail with a `missing_docs` error if any exported docstring is not covered. The analysis submodule docs live in `docs/src/analysis.md`.
- **Docstrings are rendered as Markdown** - Documenter parses docstrings as CommonMark, so `[text](...)` patterns become hyperlinks and will fail CI with `invalid local link/image` if the target doesn't exist. Common pitfall: unit annotations like `[degrees] (or [m] if ...)` parse as `[degrees](or [m] if ...)` — a broken link. Use plain words (`in degrees`) or backticks (`` `[m]` ``) for unit labels inside docstrings. Same rule for bracketed array-shape hints (`[ncoil]`) followed by parentheses. When in doubt, preview with `julia --project=docs docs/make.jl` before pushing.
- **Keep code comments concise** - A comment should be one line where possible. Do not write multi-line block comments explaining the current session's investigation, what was tried, what was wrong before, or why a specific file/path behaves differently. State what the code does and why at a general level. Example of too much detail: a 6-line block explaining that efit_by_inversion uses psilow>0 while CHEASE starts at 0, that the old code was removed, and that spline spikes result. Preferred: `# Replicate Fortran inverse.f: overwrite deta at axis (r²=0) by extrapolating from innermost surfaces.`
- **No PR/issue references in source** - Do not cite specific GitHub PR or issue numbers (e.g. `#171`, `#202`) in source or test comments/docstrings. During dynamic development these references quickly go stale and pollute the code. Just concisely state the objective or what the code does; the git history and PR threads track the provenance.
- **Document struct fields in the docstring, not inline** - When adding a field to a struct, put its description in the struct's `## Fields` docstring rather than (or in addition to) a trailing inline comment, and document any non-obvious contract (e.g. which keys a `Dict`/ingest carries per variant). Do not annotate outer constructors with positional-argument counts ("passes 11 positional args") — those rot when a field is added; describe the intent instead.
- **Threading in `src`** - Write parallel loops with `@gpec_threads` or `parallel_for_workspace`. Never use `:static`, `Threads.threadid()`-indexed workspaces or bare `BLAS.set_num_threads`. Open HDF5 files with `hdf5_open`, never `h5open`.

### Architecture conventions
Many authors extend this code quickly, most with AI assistants. A feature that works but sits in the wrong place makes the code harder for everyone after it, so a pull request is reviewed on its structure first (`architecture-reviewer` in `.claude/agents/`). Before writing a new capability, check the design against these rules and against [`docs/src/api.md`](docs/src/api.md) and [`docs/development/architecture.md`](docs/development/architecture.md):
- **One meaning per name.** Never pass a new quantity through an existing field, keyword or code path that means something else (for example a new physical term through a kinetic knob). If two features need the same mechanism, abstract it and name it for both.
- **Each module does what its name says.** A new workflow, such as a root search or scan over repeated solves, goes in its own module or a shared one, not inside the stage it calls. Ask what layout the next two or three related features would want.
- **Follow the solve pattern.** A stage is `solve(Problem, Algorithm)` or a function on the previous stage's result: physics on the problem, numerics on the algorithm, one deck section per problem or algorithm with keys matching the keywords one to one, and no private calls from `main`.
- **Do not close off what is next — without building for it in advance.** A new capability should not be tied to one integrator or exclude the known extensions without a stated reason, but do not invent abstract type hierarchies, single-use wrappers, or speculative hooks for features that do not exist yet. Abstract a shared mechanism when two concrete features actually need it. Above all, consider what you would want to maintain and use (a series of abstract shims can be just as annoying as a feature in an unintuitive place). If you are hacking something in to get a quick result for a check, which has a place, leave a comment saying that it should be re-implemented in a way that does not negatively impact the repo. Such work should never be merged into develop.
- **One concern per pull request.** Separable machinery goes in its own PR.
- **Restructure before merging, not after.** "Land now, restructure later" is not accepted; if the right layout is unclear, open a draft and ask the lead developers.

### Documentation
No capability may be hidden or insider knowledge.
- **Major features are documented on the website**, not only in docstrings. A new module or stage, a new `gpec.h5` output group, or a new deck section gets prose on its `docs/src` page: what it computes and its limits, the deck keys with a snippet from a shipped example, the scripting call, and its outputs, following [`docs/DOC_STANDARD.md`](docs/DOC_STANDARD.md). A new stage also gets a row in the `docs/src/api.md` stage table. An `@autodocs` block alone does not count.
- **Smaller features scale down.** A new key, option or dataset usually needs a sentence or a table row on the existing page, sometimes only a clear docstring. Use judgment; the test is whether a user could find out the capability exists without reading the source.
- **Every change confirms whether documentation needs updating.** Grep `docs/`, the examples and the docstrings for the names, keys, defaults and behavior you changed, and fix what is now wrong. Renamed or removed names must leave no stale mention.
- The `**Documentation:**` line of the PR release note records the result: what was updated, or `none needed` with what was checked. CI requires the line; reviewers judge whether the answer is enough.

### Minimal-change discipline
- **Minimal change never justifies overloading an unrelated path.** Size new capabilities to the problem too, without speculative abstraction — but never build a new feature on a field or path made for something else; see Architecture conventions.
- **Reuse native ops and existing utilities before writing new ones.** FastInterpolations splines integrate and differentiate natively (`integrate`, `cumulative_integrate`, `deriv1`); the Equilibrium module already has flux-surface integration/average patterns. Do not reimplement spline integration, quadrature, or differentiation — grep for the existing idiom first.
- **Size the change to the problem.** A small numerical correction (e.g. a ~1% fix) should be a handful of lines, not new general-purpose machinery. Resist faithfully porting Fortran scaffolding (custom integrators, power-law spline bases) when a native call plus a one-line correction gives the same numbers — verify equivalence instead of assuming the elaborate version is needed.
- **Replacing a solver with its closed form is a reduction, not new machinery.** The rule above targets ported scaffolding, not exact methods. Where the data structure already determines the answer — a spline cell is a cubic, so a level set of it is a root formula and the stationary points are roots of a quadratic — writing that solution and deleting the iterative solver removes machinery even when the line count rises. Justify it with the residual, not the line count.
- **Don't commit throwaway artifacts for minor fixes.** No in-repo benchmark scripts/outputs or agent-memory churn for a small change — these accumulate and outsize `src`. Verify with a scratch script (e.g. under `/tmp`) and the regression harness; the regression harness is the durable record of numerical behavior.

### Output Files
- **Default output**: `gpec.h5` (previously `euler.h5` in older versions)

### Plotting
Figures are drawn with Makie through the package extension `ext/GPECMakieExt/`. Read **[`docs/development/plotting.md`](docs/development/plotting.md)** before writing any plotting code: it has the figure conventions and the guide to adding an Analysis plot. In short, Analysis plots are added sparingly (frequent everyday-workflow figures only, approved by a human), and each is registered, follows the shared theme, carries little text, and throws an `ArgumentError` when its data are absent. Never offer to add an Analysis plot unprompted.

**REPL summaries.** `src/Display.jl` gives every result type a one-line `show` and a short `text/plain` summary. A new result type gets both, plus an entry in `_DISPLAY_FIELDS`; a new field on a summarized type is classified there as shown or omitted, which `test/display_check.jl` enforces.

### Subagent Consultations

When delegating to specialized agents (julia-performance-optimizer, fast-interpolations-optimizer, fortran-physics-reviewer, clean-code-reviewer, etc.), every prompt **must include an explicit budget** because runaway agents silently consume the user's daily token quota. A single consultation that explores instead of editing has been measured at 167 tool calls / 55 minutes / no return — that is a session-killer. Defaults:

- **Hard cap: ≤ 30 tool uses and ≤ 10 minutes wall time per consultation.** State both numbers in the prompt verbatim ("Budget: ≤30 tool uses, ≤10 min").
- **Single concrete deliverable.** One file, one function, or one named hotspot list. Not "audit the module."
- **No exploration phase.** The prompt must hand the agent the file paths and line numbers; the agent's job is to edit, not to map the codebase.
- **Require an interim status if the work might exceed budget.** Tell the agent: "If you cannot finish within budget, stop and report what was changed and what remains."
- **Prefer two short focused agents over one open-ended one.** If an investigation needs both performance and interpolation review, run them sequentially with separate ≤30-tool budgets — don't chain them in one long prompt.
- **Never re-launch a runaway agent.** If an agent hits the API rate limit before returning, do not retry; report the partial state to the user and switch to hand-implementation.

These rules apply to **every** Agent tool invocation, not just performance work.

### Code Formatting

Pre-commit hooks enforce formatting via JuliaFormatter and general file hygiene, and the same hooks run as the `pre-commit` CI check on every pull request. The hook runs the JuliaFormatter in the default Julia environment; CI pins **1.0.62** (`.pre-commit-config.yaml`, `.github/workflows/format.yaml`), so install exactly that version or the formatting will differ. The repository is clean under the hooks, so a file that changes when you run them changed because of your edit. **All code you write or modify must already conform to these standards before committing**, so the hooks have nothing to fix. Failing to do this creates noisy diffs in PRs where formatting changes leak into unrelated files.

The project's `.JuliaFormatter.toml` settings:
- **Line width**: 180 characters max (`margin = 180`)
- **`for` loops**: always use `in` (not `=` or `∈`)
- **Keyword arguments**: no spaces around `=` in kwargs (`f(x; a=1)` not `f(x; a = 1)`)
- **Keyword separator**: use semicolons to separate kwargs (`f(x; a=1, b=2)`)
- **No trailing commas** in argument lists
- **Docstrings**: formatted according to JuliaFormatter rules
- **No extra blank line removal**: `remove_extra_newlines = false`
- **Join short lines**: `join_lines_based_on_source = true` — don't arbitrarily split lines that fit within the margin

Additional file hygiene (enforced by pre-commit hooks):
- No trailing whitespace on any line
- Files must end with exactly one newline
- LF line endings only (no CRLF)

### Naming and Commit Conventions

Commit subjects, PR titles, and issue titles share one grammar: `Area[.Submodule] - TAG[!] - Imperative summary`. `Area` and `TAG` are closed vocabularies. PR titles are checked in CI; commit subjects are not enforced, so get them right yourself — check one with `python3 ci/conventions/check_subject.py --title "..."`, which prints the correct replacement for any bad token. Append `!` when results move or an interface changes — this promotes the change into the release notes whatever its tag, and is rejected on `MINOR`, `TEST`, and `DOCS`. In prose, write the module's full name in titles and expand on first use in bodies (`ForceFreeStates (FFS)`), abbreviating afterwards. **Do not invent Areas, TAGs, or abbreviations** — read **[`docs/development/naming.md`](docs/development/naming.md)** before writing a commit message or opening a PR.

### HDF5 Output Conventions

The `gpec.h5` schema follows one physics-first convention (CamelCase groups at all levels, snake_case datasets, data-driven tokens verbatim, inputs only under `Input/`, five named top-level physics-topic exceptions). **Do not invent new group names or echo inputs into output groups** — read **[`docs/development/hdf5-conventions.md`](docs/development/hdf5-conventions.md)** before adding or moving any HDF5 output; renames are clean breaks (update writer, readers, and harness case TOMLs together — there is no legacy-path shim).

### TOML Annotation Conventions

Config-style TOML files (`examples/*/gpec.toml`, `examples/*/sol.toml`, `test/test_data/*` fixtures, `regression-harness/cases/*.toml`) follow one shared annotation style (header comment block, inline `# description` on every variable line sourced from the matching config struct's docstring, no Fortran references, no deprecated variables). **Do not invent a new convention** — read **[`docs/development/toml-conventions.md`](docs/development/toml-conventions.md)** in full before adding or editing one of these files.

### Performance
- Pure Julia implementations are available for all major components and offer comparable or better performance than Fortran
- Benchmarks available in `benchmark/` directory for Fourier transforms and vacuum calculations
- Pre-commit hooks are configured for notebook cleaning and Julia formatting (see `docs/src/set_up.md` for developer setup)
