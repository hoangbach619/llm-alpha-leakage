# NOTES

Open items from the pre-change audit of 2026-09-17.

**Status: all 14 items resolved.** What was done and why is in
[CHANGES.md](CHANGES.md); the numbers that moved are tabulated there with before
and after values. The audit text below is kept unedited as the record of what the
repository looked like before the pass, including the one place where the first
pass overstated a finding and was corrected (N1).

| Item | Severity | Resolution |
|---|---|---|
| N1 permutation count unpinned | BLOCKING | Fixed as a module constant at 10,000; add-one estimator adopted |
| N2 prose number matching neither artefact | BLOCKING | Regenerated; prose now quotes the artefact |
| N3 five quantities in no artefact | BLOCKING | Emitted as `level_call`, extended `ic_by_segment`, `repetition_by_segment` |
| N4 changepoint p at its floor | DEFECT | `// 100` removed; runs the stated 10,000 |
| N5 segment labels not persisted | DEFECT | `segments` map written to the artefact |
| N6 `scipy` undeclared | DEFECT | Declared at the resolved version |
| N7 CI never ran | DEFECT | Triggers on `master` and `preprint`; reproduction gate added |
| N8 unused `panel` parameter | DEFECT | Removed, with its three call sites |
| N9 closure over a loop variable | HYGIENE | Loop variable bound at definition time |
| N10 three dead client modules | DECISION | Deleted; cache-key contract retargeted to `OfflineClient` |
| N11 v1 surface | DECISION | Moved under `src/llm_leakage/v1/` after the gate existed |
| N12 docstring gaps | HYGIENE | Every public definition documented |
| N13 no lockfile | HYGIENE | `uv.lock`, 140 packages |
| N14 formatting | HYGIENE | `ruff` configured, applied, and enforced in CI |

No item was closed by changing a result or softening a limitation. The
difference-in-differences is still unidentified, the deep-segment contrasts are
still not significant, and the Gemini job was not run.

---

## Original audit

Severity key: BLOCKING (integrity), DEFECT (wrong or misleading, no result
affected), DECISION (needs your call), HYGIENE (no correctness consequence).

---

## N1. BLOCKING. The committed artifacts were produced with a non-default flag

Corrected from my first pass, which overstated this. The record of what I checked
and what turned out to be true:

What is **not** wrong. The committed `README.md` is consistent with the committed
`results/v2/*.json`. Regenerating the README from the committed artifacts
reproduces the committed README exactly.

What is wrong. The committed artifacts were generated with
`scripts/analyse.py --permutations 1000`. The flag's default is 2000. A reader
following the README and running `python scripts/analyse.py` therefore does not
reproduce the committed artifacts.

Scope of the divergence, measured by running the default and diffing every field:

| Artifact | Fields differing |
|---|---:|
| `did.json` | 0 |
| `llama-3.3-70b-versatile.json` | 16 |
| `gpt-oss-120b.json` | 8 |

All 24 lie inside `counterfactual_date` and `counterfactual_sharpe`. Everything
that is seeded and fixed in code reproduces bit-identically: the cross-sectional
ICs, the block-bootstrap p-values and intervals, the portfolio statistics, the
collapse statistics, the refusal rates, the changepoint, and the
difference-in-differences.

The moved values, committed against default:

| Statistic | Committed, n=1000 | Default, n=2000 |
|---|---:|---:|
| llama-3.3 counterfactual-date, pre | 0.004 | 0.0035 |
| llama-3.3 counterfactual-date, post | 0.540 | 0.5285 |
| llama-3.3 Sharpe null, pre | 0.004 | 0.0035 |
| llama-3.3 Sharpe null, post | 0.644 | 0.6315 |
| gpt-oss-120b counterfactual-date, pre | 0.030 | 0.0295 |
| gpt-oss-120b Sharpe null, pre | 0.035 | 0.034 |

Every pair sits within Monte Carlo error of the other. The defect is that the
number depends on an unpinned flag, not that either value is wrong.

Monte Carlo standard error by permutation count:

| True p | n=500 | n=1000 | n=2000 | n=10000 |
|---:|---:|---:|---:|---:|
| 0.004 | 0.0028 | 0.0020 | 0.0014 | 0.0006 |
| 0.030 | 0.0076 | 0.0054 | 0.0038 | 0.0017 |
| 0.628 | 0.0216 | 0.0153 | 0.0108 | 0.0048 |

At n=1000 the standard error on a p near 0.03 is 0.0054, so the third decimal
place carries no information and the fourth is noise. The README and methodology
currently print four.

Proposed fix, for your approval. Move the permutation count out of the CLI into a
module constant fixed at 10000, matching the bootstrap replicate count. Regenerate
all artifacts in one clean run. Print permutation p-values to three decimals.
Add a CI step that reruns the pipeline and fails if any committed number moves,
which is what would have caught this.

Consequence for the paper. The six values above will move slightly when 2a runs.
Until then I will not quote a permutation p-value in the paper.

## N2. BLOCKING. One prose number matches neither committed artifact

`README.md` states the in-window Sharpe "survives a mismatched-month null at
p = 0.0035". The committed artifact records 0.004. The 0.0035 figure is what a
default 2000-permutation run produces.

So the prose was written from a 2000-permutation run and the artifact was written
from a 1000-permutation run, and the two were never reconciled. Same root cause as
N1. I have not corrected the prose, because under N1 neither value is the one the
paper should carry.

## N3. BLOCKING. Five quantities appear in prose but in no artifact

These are stated in `README.md` or `docs/methodology.qmd` and are not emitted by
`scripts/analyse.py`. I recomputed each from the committed panel and the
committed code path, and all five are correct as written. They are nonetheless
unverifiable by anyone running the pipeline, which fails the standard you set.

| Quantity | Stated | Recomputed | Emitted by analyse.py |
|---|---:|---:|---|
| Month-level direction accuracy, pre / post | 0.708 / 0.680 | 0.7083 / 0.6800 | no |
| IC (`xs`) by segment: pre_deep / pre_late | +0.161 / +0.174 | +0.1610 / +0.1739 | no |
| IC (`2w`, window-level) by segment | +0.172 / +0.178 | +0.1717 / +0.1781 | no |
| Within-segment pairwise repetition | +0.10 / +0.38 / +0.75 | +0.0957 / +0.3828 / +0.7483 | no |
| Cluster-SE simulation: mean SE vs dispersion | 0.040 / 0.067 | as stated | no, lives only in a test |

The month-level direction figure matters most: it carries the claim that the
level call is a stale prior rather than a memory, which is the load-bearing step
in the argument that leakage is cross-sectional.

Proposed fix. Add these to the per-subject artifact: a `level_call` block, a
`ic_by_segment` extension covering the `xs` and window-level `2w` scorings, and a
`repetition_by_segment` block. The cluster-SE simulation is a property of the
estimator rather than of the data, so I propose stating it in the paper as a
simulation result with the test named, or dropping it. Your call.

## N4. DEFECT. The changepoint p-value is reported at its resolution floor

`stats/collapse.py` sets `_PERM_N_REP = 10_000` and then runs
`range(_PERM_N_REP // 100)`, which is 100 permutations. The reported p of 0.010
is exactly `1/100`, the floor imposed by `max(p_value, 1.0 / len(null))`. It is
therefore an upper bound, not a point estimate, and the README and methodology
both present it as a point estimate.

The `// 100` looks like a development shortcut that was never removed; the
constant's name says otherwise. Running the full 10000 would take seconds.

I have not changed this. Raising the count will change the reported value, and
you asked to be told before any number moves.

## N5. DEFECT. Segment assignment is not persisted

`results/panels/*.parquet` carries `segment` equal to `window` (`pre` / `post`).
The refinement into `pre_deep` / `pre_late` happens in memory inside
`scripts/analyse.py` and is discarded. A reader loading the panel cannot
reproduce the segment analysis without re-deriving the changepoint.

No result is wrong. It is a reproducibility gap: the headline segment table is
one undocumented step away from the committed data.

## N6. DEFECT. `scipy` is imported but not declared

`src/llm_leakage/experiment/did.py` imports `scipy.stats` directly. `scipy` is
absent from `[project.dependencies]` and arrives transitively through
`statsmodels`. A future statsmodels release that drops or repins scipy breaks the
build with no warning. The mypy overrides already list `scipy.*`, so the omission
is in the dependency list only.

## N7. DEFECT. CI never runs

`.github/workflows/ci.yml` triggers on `push: branches: [main]`. The repository's
default branch is `master` and all work is on `preprint`. There is no branch named
`main`, so the push trigger has never fired. The `pull_request` trigger would
fire, but no pull requests have been opened.

The workflow also omits `ruff`, which is not a declared dependency.

## N8. DEFECT. `build_did_frame` takes a parameter it never uses

`experiment/did.py:85` declares `build_did_frame(panel, outcome_by_model_month,
outcome_col, identifying_only)` and never reads `panel`. Callers pass the combined
panel into it. Flagged by `ruff --select ARG001`. Removing it is an API change to
a function with one caller and one test, so I have not touched it.

## N9. HYGIENE. Closure over a loop variable in `analyse.py`

`ruff --select B023` flags `_has` at `scripts/analyse.py:170`, which closes over
the loop variable `panel`. It is called within the same iteration in which it is
defined, so behaviour is correct today. It is a latent hazard if the call site
ever moves out of the loop.

## N10. DECISION. Three superseded client modules are still exported

`clients/gemini.py`, `clients/gpt4o.py` and `clients/groq.py` are each reachable
only through `clients/__init__.py` re-exports and their own tests. All live paths
now go through `clients/openai_compat.py`, including the Gemini subject, which
uses Google's OpenAI-compatible endpoint. `clients/groq.py` in particular is dead:
`scripts/run_grid.py` never constructs it.

Deleting them removes roughly 200 lines and 3 test files. Keeping them costs
nothing but leaves three ways to reach one provider. This is a non-trivial
deletion, so I am asking rather than doing.

## N11. DECISION. v1 scripts and modules

`scripts/run_model.py`, `scripts/make_tables.py`, `scripts/placebo_sweep.py` and
`scripts/make_model_config.py` target the v1 design and the v1 config format. They
still run. `experiment/core_test.py`, `experiment/placebo.py`,
`experiment/signals.py` and `stats/leakage.py` are their support.

`stats/leakage.py` cannot be removed: `stats/crosssec.py` imports `welch_t` from
it, and the forecast-framing contrast in the paper cites the v1 IC test.

Options: keep as-is; move the v1-only surface under `src/llm_leakage/v1/` to make
the boundary explicit; or delete and rely on tag `v1-pooled-sign`. I recommend the
middle option, but it touches imports in eight files.

## N12. HYGIENE. Docstring gaps

33 public modules or definitions lack docstrings. Most are `model_name`,
`system_prompt` and `generate_signal` overrides on the five client classes, where
the abstract base already documents the contract, plus `main()` in eight scripts.

## N13. HYGIENE. No lockfile

The venv is uv-managed (uv 0.11.3) and there is no `uv.lock`. `pyproject.toml`
pins exact versions for direct dependencies, so the gap is transitive
dependencies only.

## N14. HYGIENE. Formatting

`ruff format --check` would reformat 20 of 61 files. `ruff check` under default
rules passes. Under `E,F,I,UP,B,SIM,ARG,RUF` there are 54 line-length violations,
17 unused `noqa` directives, 5 unsorted `__all__`, 3 unsorted import blocks and
one deprecated import.

---

## Verified clean

- No API keys in the working tree or in any commit reachable from any ref.
  `.env` is untracked and gitignored.
- 96 unit tests pass. 97 collected, the extra being an integration test excluded
  from the unit run.
- `mypy --strict` reports no issues across 39 files, with no `type: ignore` in
  `src/`.
- 29 of the 30 numeric claims I could bind to an artifact field reproduce exactly
  against the committed artifacts. The one failure is N2.
- The committed README regenerates byte-identically from the committed artifacts.
- A fresh default run differs from the committed artifacts in 24 fields, all
  inside the two permutation-based ablations. See N1.
- `scripts/analyse.py` runs to completion with `GROQ_API_KEY` and `GOOGLE_API_KEY`
  unset.
