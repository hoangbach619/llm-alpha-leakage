# CHANGES

Everything changed in the hardening pass, and why. The audit that preceded it is
in [PLAN.md](PLAN.md); the open items it found are in [NOTES.md](NOTES.md).

Baseline for every comparison below is commit `8224b2e`, the audit commit, before
any number moved.

---

## Numbers that moved

Eight values changed. All eight are resampling p-values, and all eight moved for
one of two reasons: the replicate count was raised to its documented value, or
the estimator was corrected.

| Statistic | Before | After | Replicates |
|---|---:|---:|---|
| Counterfactual-date, llama-3.3 pre | 0.0040 | **0.0029** | 1,000 to 10,000 |
| Counterfactual-date, llama-3.3 post | 0.5400 | 0.5241 | 1,000 to 10,000 |
| Sharpe null, llama-3.3 pre | 0.0040 | **0.0029** | 1,000 to 10,000 |
| Sharpe null, llama-3.3 post | 0.6440 | 0.6203 | 1,000 to 10,000 |
| Changepoint, llama-3.3 | 0.0100 | **0.0009** | 100 to 10,000 |
| Counterfactual-date, gpt-oss pre | 0.0300 | 0.0336 | 1,000 to 10,000 |
| Sharpe null, gpt-oss pre | 0.0350 | 0.0379 | 1,000 to 10,000 |
| Changepoint, gpt-oss | 0.2600 | 0.2950 | 100 to 10,000 |

Six of the eight moved within Monte Carlo error of their previous values. Two
moved for a substantive reason: the changepoint p-values were previously pinned
at the resolution floor of a hundred permutations and could not have taken any
smaller value.

The direction is mixed, which is what one expects when the change is to the
estimator rather than to the result. Two gpt-oss p-values rose and the llama-3.3
changepoint fell by an order of magnitude.

## Numbers that did not move

Every point estimate. Information coefficients under all scorings, the segment
table, all block-bootstrap p-values and intervals, Sharpe ratios and their
standard errors, mean and annualised returns, drawdowns, hit rates, template
similarity, lag-one autocorrelation, dispersion, refusal rates, the level call,
and the changepoint location itself (2022-12, statistic 7.39). Verified field by
field against the baseline artefacts.

---

## Why each change was made

### Permutation counts were an unpinned command-line flag

`scripts/analyse.py` exposed `--permutations`, defaulting to 2,000. The committed
artefacts had been generated at 1,000. A reader following the README and running
`python scripts/analyse.py` therefore did not reproduce the committed numbers,
and nothing in the output revealed that.

The count is now a module constant in `stats/permutation.py`, fixed at 10,000 to
match the bootstrap. At that count the Monte Carlo standard error is 0.0006 at
p = 0.004 and 0.0017 at p = 0.03, which is below the third decimal place, and
three decimals is now the reported precision.

### The p-value estimator could return a floor dressed as an estimate

The code computed the naive proportion and clamped it at 1/N. The naive
proportion can return exactly zero, which asserts that no permutation of the data
could match the observed statistic; no finite resampling scheme supports that. The
clamp then produces a number that reads as a point estimate and is really a bound.

All permutation tests now use the add-one estimator of Phipson and Smyth (2010),
p = (1 + #{T_b >= T_obs}) / (1 + N), which is never zero and needs no clamping.
Applied to the counterfactual-date test, the Sharpe null, the changepoint, and
the difference-in-differences placebo null.

### The changepoint ran a hundredth of its declared replicates

`stats/collapse.py` set `_PERM_N_REP = 10_000` and then iterated
`range(_PERM_N_REP // 100)`. The reported p of 0.010 was exactly 1/100, its floor.
The `// 100` is removed.

### Five quantities were quoted in prose and emitted by no script

The month-level direction accuracy, the segment table under the `xs` and
window-level `2w` scorings, and the within-segment repetition were computed for
the text and never written to an artefact. All five recomputed correctly, but no
reader could check them. They are now emitted as `level_call`, an extended
`ic_by_segment`, and `repetition_by_segment`.

The month-level direction accuracy matters most: it carries the claim that the
leakage is cross-sectional rather than directional.

### Segment labels were discarded

The refinement from `pre`/`post` into `pre_deep`/`pre_late` happened in memory and
was never persisted, leaving the segment table one undocumented step from the
committed data. The artefact now carries a `segments` map for every month.

---

## Code and tooling

**Ablations rewritten for speed, verified result-identical.** The counterfactual
tests now precompute the matrix of all (answer month, outcome month) cells once,
so each replicate is a gather and a mean. 10,000 replicates take 0.3 seconds
instead of minutes. The refactor was checked bit-identical against the previous
implementation on the real panel before the estimator change was applied, and
`tests/unit/test_ablations.py` pins it against a direct evaluation.

**Three dead client modules deleted.** `clients/gemini.py`, `clients/gpt4o.py` and
`clients/groq.py`, with their tests. Every registered provider, Google included,
serves an OpenAI-compatible endpoint. The cache-key contract they guarded was
kept and retargeted: the replacement test asserts that `OfflineClient` and
`OpenAICompatClient` key identically, which is the property offline reproduction
depends on. `google-genai` and `groq` dropped from dependencies.

**v1 surface quarantined.** `core_test`, `leakage`, `masking`, `placebo`,
`signals` and `windows` moved under `src/llm_leakage/v1/`. `welch_t` was lifted
into `stats/welch.py` first, so neither design imports from the other. v1 is kept
because the forecast-framed IC test is the control for the framing contrast, the
pooled statistic is what the v2 pipeline reproduces to show both designs run on
identical data, and its artefacts are cited.

**Two live bugs fixed, found by linting.** `ruff --select B023` flagged two
helpers in `scripts/analyse.py` closing over loop variables, correct only because
their call sites sat in the same iteration. `ARG001` flagged `build_did_frame`
declaring a `panel` parameter it never read.

**Dependencies.** `scipy` declared: it is imported directly by `experiment/did.py`
and was arriving transitively through `statsmodels`. `uv.lock` added, pinning 140
packages. The Python floor was raised from 3.11 to 3.12, because the venv, CI and
the resolved scipy have always required 3.12 and no 3.11 run was ever exercised.

**Docstrings.** Every public module, class and function now has one.

---

## Reproduction and CI

**The gate.** `make verify` runs the tests, `mypy --strict`, `ruff check` and
`ruff format --check`, then strips every API key from the environment,
regenerates the artefacts, the README results block and the paper's macros, and
fails if any committed file differs from what was produced.

It was validated by injecting a false information coefficient into an artefact
and confirming that it fails and prints the offending diff. It would have caught
the permutation-count drift described above.

**CI had never run.** The workflow triggered on pushes to `main`. The default
branch is `master` and development happens on `preprint`, so no branch of that
name has ever existed. Both real branches are now listed, the job installs from
`uv.lock`, runs the verify sequence, and a second job builds the paper and
uploads the PDF.

---

## Paper and documents

**`paper/main.tex` rewritten** against the v2 design in ACM `sigconf`, framed as
model risk and evaluation. Every statistic reaches the text as a macro generated
from `results/v2/`; the source contains no hand-typed number. A structurally
absent value renders as an italic `n/a`, and a subject with no artefact leaves its
macros undefined, which fails the build rather than printing a blank.

Two LaTeX defects were fixed in the generator. Table bodies are emitted as
complete `tabular` environments, because `\input` inside a `tabular` opens the
file while TeX is scanning the alignment and the following `\bottomrule`, which
expands to `\noalign`, is then misplaced; this was confirmed against a minimal
reproduction outside `acmart`. And the multi-column header rows had over-escaped
backslashes that rendered as literal text.

**`README.md` rewritten**, with reproduction stated in two tiers. Tier one is that
every published number regenerates offline. Tier two is that the panels cannot be
regenerated from the models, because the provider retired the primary subject
mid-project and six buffer months are permanently unobtainable. All 17 numeric
claims in the prose were checked against the artefacts.

**`docs/methodology.qmd`** gains sections on the resampling counts and estimator,
and on which artefact field backs each quantity. The cluster-standard-error
simulation is now labelled as a property of the estimator established by a named
test on synthetic panels, not as a measurement on the data.

**`SUBMISSION.md` rewritten** for the ICAIF 2026 workshop target. Its 15 numeric
claims were checked against the artefacts.

**`DEFENSE.md` added**: each result and method, the objection a referee raises,
and the answer.

**`LICENSE` and `CITATION.cff` added.** MIT was declared in `pyproject.toml` with
no licence file.

**AI-use disclosure added** to the paper, the methodology and the README.

**Prose standard applied throughout.** Every em-dash and en-dash removed from the
paper, README, methodology, SUBMISSION and this file.

---

## What was deliberately not done

The Gemini job that would supply the missing identifying months for the
difference-in-differences was not run. The design remains registered and
unidentified, and the estimator refuses to report a coefficient.

No experiment was added, no methodology was changed to improve a narrative, and
no limitation was softened. The deep-segment contrasts are still not significant
at five percent (p = 0.059 and p = 0.098), and the paper, the README and
`DEFENSE.md` all say so.

The response cache was not modified.
