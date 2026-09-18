# NOTES

## Copy-edit and camera-ready pass, 2026-09-18

**Status: C1 to C4 resolved on your decisions; all mechanical items closed
except three BibTeX warnings that cannot be closed without inventing a field.**
See the two corrections at the end of this section: one audit item was a false
alarm, and the verification sweep found two bibliography errors the first audit
had missed.

Audit of `paper/main.tex` and the bibliography. Items are graded CLAIM (touches a
claim, needed your decision), MECHANICAL and VERIFIED.

Baseline: `make verify` passes, the paper compiles with zero errors and no
undefined references, and every macro used resolves. The paper was five pages at
the start of this pass and is six at the end, the growth being the mandated
related-work corrections and the boundary reconciliation.

---

### RESOLVED-2. `make verify` picked the wrong interpreter. Fixed on your approval

Was: the Makefile line `PYTHON ?= python`. On this machine an Anaconda
interpreter sits ahead of the venv on `PATH`, so a bare `make verify` runs
pytest under Python 3.12.2 from `/opt/anaconda3`, fails to import `llm_leakage`,
and reports 17 collection errors before running a test.

`make verify PYTHON=.venv/bin/python` passes, exit 0, with the reproduction check
clean. Every verify result reported during this pass was produced that way.

This is not a defect in the analysis and it changes no number. It is a
reproduction-gate defect, which matters more than usual here, because the paper
claims every number regenerates from the repository and `CHECKLIST.md` tells a
reader to run `make verify`. A reviewer who clones the repository and runs it
bare will see a red failure that has nothing to do with the work.

**Fixed.** `PYTHON` now resolves this project's venv by absolute path, falls
back to `uv run python` when the venv has not been created, and only then to a
bare interpreter. An explicitly passed `PYTHON=` still wins. A `check-env`
prerequisite on `verify` turns the seventeen collection errors into one
actionable line naming the interpreter and how to fix it.

Acceptance test, run exactly as specified, with `/opt/anaconda3/bin/python`
still first on `PATH`:

```
$ which python
/opt/anaconda3/bin/python
$ make verify
/Users/bo/.../.venv/bin/python -m pytest tests/unit -m "not integration"
...
EXIT=0
```

All three resolution paths were exercised: venv present, venv missing with uv
present, and both missing. CI is unaffected, since
`.github/workflows/ci.yml` runs the four steps through `uv run` and not through
the Makefile. The header comment claiming `make verify` "is what CI runs" was
inaccurate and now says what CI actually does.

---

### RESOLVED-1. The introduction's phrasing of the template statistic. Fixed on your approval

Raised rather than changed at the time, because it touched how a claim reads.

The introduction says:

> Asked about a month it has coverage for, the model produces a different
> ranking each time; asked about a month it does not, it repeats a standing
> template.

"each time" can be read as repeated queries of the *same* month. The protocol
runs one call per month at temperature zero, so there is no repeat-query
variation anywhere in the design. What the template statistic actually measures
is the leave-one-out mean pairwise rank correlation of a month's ordering against
*every other month's* ordering, which is variation across months.

The body is unambiguous and Section 6.1 states the leave-one-out construction
explicitly. Only the introduction's compressed version can be misread, and a
referee who misreads it would believe the paper has sampling evidence it does not
have.

**Fixed.** "produces a different ranking each time" is now "produces a different
ranking from month to month". The sentence now describes the statistic the
protocol computes. No claim changed and no number moved.

---

### CLAIM-C1. BLOCKING. The anchor citation is miscited

The paper currently says:

> Didisheim et al. show that an LLM asked to analyse a firm's **financial
> statements** performs better when the **reporting period** precedes the
> model's training cutoff, and attribute the difference to memory.

That is not what they do. From the published abstract and record (Economics
Letters 256, 2025, doi 10.1016/j.econlet.2025.112602, verified): they prompt
language models to **retrieve historical stock returns with no contextual
information**, and construct a proxy for memorisation-driven predictability from
that retrieval.

Their probe is, in substance, the probe this paper uses. The related-work
sentence describes a different experiment.

Two consequences, and the second is the one that matters.

The factual error is visible to anyone who knows the literature, and the
workshop committee includes people who do. Misdescribing the anchor paper is the
kind of thing that costs credibility across the whole submission.

The novelty framing is also affected. The paper claims "a controlled replication
of that comparison with four extensions", the first being "the outcome is
cross-sectional rather than firm-level". Against the correct baseline, the probe
itself is much closer to theirs than the current text admits, and the honest
statement of what is new is narrower and more specific: cross-sectional scoring
of the same kind of retrieval, the translation into portfolio units, the
behavioural boundary, and the label-free detectors.

Their reported findings are also omitted, and one of them bears directly on
scope: look-ahead bias falls with finer data frequency, is negligible for
smaller models, and rises with aggregation level. A referee may reasonably ask
where a monthly, 50-name, 70B-parameter design sits on those three axes.

I have not touched this. It rewrites the related-work paragraph and adjusts a
novelty claim, which is yours to decide.

### CLAIM-C2. BLOCKING. Glasserman and Lin: the emphasis is reversed

The paper currently says:

> Glasserman and Lin find that GPT sentiment scores carry look-ahead bias
> detectable through anonymisation of firm names.

Their abstract separates two effects: a look-ahead bias, and a **distraction
effect** in which general knowledge of the named companies interferes with
measuring a text's sentiment. Their reported result is that anonymised headlines
**outperform**, which they read as the distraction effect mattering more than
look-ahead bias.

The current sentence keeps the anonymisation procedure and drops the finding, so
it implies the procedure exposes look-ahead bias when the authors conclude
something closer to the opposite. This also bears on the entity-masking ablation
this repository implements but does not run: their result is the reason masking
alone is a weak instrument, which is already the position taken in
`src/llm_leakage/experiment/ablations.py` and in `DEFENSE.md`.

### CLAIM-C3. Lopez-Lira and Tang: imprecise and dated

The paper says they "report that ChatGPT headline sentiment predicts next-day
returns". The current version of that paper works with **post-knowledge-cutoff
headlines** specifically to sidestep contamination, and reports roughly 90%
portfolio-day hit rates on the initial reaction plus predictable subsequent
drift, with forecasting ability increasing in model size.

The existing sentence is defensible for the original result but understates that
the authors themselves addressed contamination. The following sentence, "the
subsequent literature has largely been about how much of that survives
contamination controls", reads slightly oddly once that is known.

### CLAIM-C4. A directly relevant prior work sits in the bibliography, uncited

`sarkar2024lookahead`, Sarkar and Vafa, "Lookahead Bias in Pretrained Language
Models" (SSRN 4754678), is present in `paper/references.bib` and cited nowhere.
It was cited in v1. It is on-topic for a paper about look-ahead bias in
pretrained models.

Searching for the citation audit also surfaced several 2025 to 2026 papers on
benchmarking look-ahead bias that this paper does not cite. I have not chased
them down, because the brief says not to pad related work, and because deciding
what counts as required prior art for a benchmark paper is a scope judgment.

Flagging rather than acting: either cite Sarkar and Vafa or remove the dead
entry, and tell me whether you want a wider prior-art sweep.

---

### Corrections to this audit

**M7 was a false alarm.** The audit reported that decimals do not align in the
numeric table columns. On inspection every numeric column is produced by a single
format specifier, so all values in a column carry the same number of decimal
places and right-alignment aligns the decimal points. No `siunitx` change was
needed and none was made. Checked programmatically across all four generated
tables.

**Two bibliography errors the first audit missed.** Verifying every entry against
the published record, rather than checking only that entries were structurally
complete, turned up two content errors:

- `gao2025lookahead` carried the title "A Test of Lookahead Bias in LLM
  Forecasts". The paper is "Detecting Lookahead Bias in LLM Forecasts"
  (arXiv:2512.23847). Corrected.
- `li2025profitmirage` carried a comment naming the benchmark FinLeak-Bench. It
  is FinLake-Bench. Corrected.

The first audit checked field completeness and treated the entries as correct
because they parsed. Completeness is not correctness, and for this paper in
particular the bibliography has to be right.

**Three BibTeX warnings remain and are not closeable honestly.** ICLR supplies no
publisher and no page numbers, so `shi2024detecting` keeps two warnings.
Phipson and Smyth is Article 39 of the issue, which was verified, but
ACM-Reference-Format requires `articleno` and `numpages` together and the page
count could not be verified; setting `articleno` alone produced three warnings
instead of one, so neither field is set. The reason is recorded beside the entry
in `paper/references.bib`. Inventing a page count in a paper about language
models fabricating specifics is not a trade worth making.

---

### MECHANICAL items, safe once approved

**M1. "IC" is never defined.** The abstract writes "cross-sectional information
coefficient" at first mention and then uses the bare "IC" eleven lines later,
with no "(IC)" anywhere. Fix: define it at first use.

**M2. "LLM" is never expanded.** Used in the subtitle and the abstract's first
sentence. Standard for the venue, but ACM style expands once.

**M3. No CCS concepts.** `\ccsdesc` is absent. Task 3 requires it.

**M4. Protocol constants are typed by hand and bypass the macro file.** The
paper's discipline is that no number is typed by hand, and these break it:

| Value | Occurrences | Macro available |
|---|---:|---|
| `50` (universe size) | 3 | no |
| `2021-10 to 2026-04` (grid range) | 1 | no |
| `10{,}000` (replicates) | 2 | **yes, `\NPermutations`, and it is used four lines later** |
| `42` (seed) | 1 | no |
| "block length three" | 1 | no |

The 10,000 case is the sharp one: the macro exists and two sites bypass it. The
bootstrap count and the permutation count are conceptually different constants
that currently share a value, so the fix is to emit `\NBootstrap`,
`\BlockLength`, `\UniverseSize`, `\GridFirst`, `\GridLast` and `\Seed` from
the generator rather than to point both at `\NPermutations`.

**M5. `p`-value typography.** Fifteen sites use `$p = \ldots$` in math. Two sites
write "p-value" in roman. Should be `$p$-value`.

**M6. Table 4 has no units.** Columns "Mean", "Ann." and "Max DD" are
percentages, per month, per year and peak-to-trough respectively, and the header
says none of it. The caption does not either.

**M7. Decimals do not align** in the numeric table columns. Right-aligned `r`
columns align the last digit, not the decimal point, so +49.1 and +8.7 sit
ragged.

**M8. Model identifiers render inconsistently.** Tables use `\texttt`, the
running text uses roman for the same strings.

**M9. Six BibTeX warnings**, all completeness under ACM-Reference-Format: empty
publisher and address for `carlini2021extracting` and `shi2024detecting`, and
missing page numbers for `phipson2010permutation` and `shi2024detecting`.

**M10. Two divergent bibliography files.** `docs/references.bib` has 7 entries
and is the v1 file. `paper/references.bib` has 16 and is what the paper actually
resolves. Your brief referred to `docs/references.bib`, which is not the live
one. Nothing is broken; the stale copy is a trap for the next person.

---

### VERIFIED clean

- All seven `\label`s are referenced and all seven `\ref`s resolve. No
  undefined or duplicated keys.
- Four tables, each captioned, each cited in the text before it appears, and
  rendered in order.
- Every macro used in the text is defined. 159 of 216 defined macros are unused,
  which is the generator emitting a full set by design, not a defect.
- Spelling is consistently British across 10 instances with no American variant.
- Bibliographic details verified against the published record for
  `didisheim2025memory`, `lopezlira2023chatgpt` and `glasserman2024lookahead`.
  The *entries* are correct; it is the *characterisations* in the prose that are
  wrong, which is C1 to C3.
- Previously agreed prose fixes confirmed in place: the introduction's findings
  run 6, 2 and 5 sentences with varied openings, the abstract and introduction
  both say three qualifications, and "it concentrates the exposure" is joined
  with a semicolon rather than standalone.
- `make verify` passes; five pages; zero LaTeX errors.

---

## Hardening pass, 2026-09-17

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
