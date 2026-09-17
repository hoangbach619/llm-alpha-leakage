# PLAN

Plan for hardening the repository and rewriting the paper and documentation
against the v2 cross-sectional design. Written before any change. Open questions
and anything I could not verify are in [NOTES.md](NOTES.md).

Scope limits held throughout: no new experiments, no change to the response
cache, the Gemini difference-in-differences job is not run, and no methodology or
result is altered without your sign-off.

---

## 1. Current state

### Inventory

31 modules under `src/llm_leakage`, 8 scripts, 19 unit test files, 96 passing
unit tests. `mypy --strict` clean on 39 files. `ruff check` clean under default
rules. Branch `preprint`, two commits ahead of the v1 state at tag
`v1-pooled-sign`.

```
src/llm_leakage/
  grid.py  panel.py  registry.py  config.py  windows.py
  clients/    base, openai_compat, offline, gemini, gpt4o, groq
  data/       prices, universe
  stats/      crosssec, portfolio, collapse, refusal, bootstrap, leakage
  experiment/ recall_test, ablations, did, masking, core_test, placebo, signals
scripts/      run_grid, analyse, update_readme, run_model, run_masking,
              placebo_sweep, make_model_config, make_tables
configs/      grid.yaml (v2 pre-registration), models.yaml (registry),
              groq/gemini/gpt4o/llama-4-scout/gpt-oss-120b .yaml (v1 windows)
results/      panels/ (tidy panels + refusal sidecars), v2/ (v2 artifacts),
              *.json (v1 artifacts)
docs/         methodology.qmd (v2, current), model_selection.md, references.bib
paper/        main.tex (v1, marked superseded)
```

Modules carrying v2 results: `grid`, `panel`, `stats/{crosssec, portfolio,
collapse, refusal, bootstrap}`, `experiment/{ablations, did}`, `clients/offline`.
Everything else is shared infrastructure or v1 surface.

### What reproduces and what does not

The committed state is internally consistent: regenerating the README from the
committed artifacts reproduces the committed README exactly, and 29 of the 30
numeric claims I could bind to an artifact field match to the stated precision.

Two gaps remain, and they are why task 2 begins with the artifact layer rather
than with linting.

First, the committed artifacts were produced with `--permutations 1000` while the
flag defaults to 2000, so a bare `python scripts/analyse.py` does not reproduce
them. The divergence is confined to 24 fields, all inside `counterfactual_date`
and `counterfactual_sharpe`. Everything seeded and fixed in code, including every
bootstrap p-value and the changepoint, reproduces bit-identically. Details and the
affected values are in N1.

Second, five quantities stated in prose are emitted by no script. All five
recompute correctly, but a reader running the pipeline cannot check them. See N3.

---

## 2. Harden the code

Ordered so that anything touching a published number happens first, under your
sign-off, and cosmetic work happens last.

**2a. Fix the permutation-count instability (N1, N2, N4).** Blocked on your
approval because it moves reported values. Replace the `--permutations` CLI flag
with a module constant of 10000, remove the `// 100` in `stats/collapse.py` so the
changepoint runs its stated 10000 permutations, regenerate every artifact in one
clean run, then regenerate the README from those artifacts. Report permutation
p-values to three decimals and express any value at the resolution floor as an
inequality.

**2b. Emit the five unbacked quantities (N3).** Add to the per-subject artifact: a
`level_call` block (month-level direction accuracy by window), `ic_by_segment`
extended to the `xs` and window-level `2w` scorings, and `repetition_by_segment`.
No new computation, only persistence of quantities the analysis already implies.

**2c. Persist the segment assignment (N5).** Write the refined `segment` column
into the panel parquet, or emit a segment map beside it, so the segment analysis
is reproducible from committed data without re-deriving the changepoint.

**2d. Declare `scipy` (N6).** Add to `[project.dependencies]` at the version
currently resolved.

**2e. Lockfile (N13).** Generate `uv.lock` with uv 0.11.3 and commit it. Document
both paths in the README: `uv sync --frozen` for exact reproduction, `pip install
-e ".[dev]"` for convenience.

**2f. Lint and format (N14).** Add `ruff` to dev dependencies and a `[tool.ruff]`
section selecting `E, F, I, UP, B, SIM, ARG, RUF` with a line length of 88. Apply
`ruff format`. Fix the mechanical violations. Resolve `B023` in `analyse.py` by
binding the loop variable explicitly (N9), and remove the unused `panel`
parameter from `build_did_frame` (N8), which is a one-caller change.

**2g. Docstrings (N12).** One-paragraph header on every v2 module stating what it
computes and why that choice was made over the obvious alternative. Docstrings on
`main()` in each script. Client method overrides inherit their contract from the
abstract base; I will add short docstrings rather than leave them bare.

**2h. Document seeds and the cache-key scheme.** A short section in the README and
a fuller one in the methodology: `SEED = 42` throughout, single-threaded by
design, bootstrap at 10000 replicates with block length 3, permutations at 10000,
and the cache key as `SHA-256` over a JSON payload of `{model, prompt, system}`
with the system prompt included only when it differs from the default, which is
what keeps the recall and forecast tasks in separate cache entries.

Deletion of v1 surface (N10, N11) is **not** in this plan. It needs your decision.

## 3. Verify reproducibility

A `make verify` target, and a CI job, that runs in sequence: unit tests,
`mypy --strict`, `ruff check`, `ruff format --check`, then `scripts/analyse.py`
with `GROQ_API_KEY` and `GOOGLE_API_KEY` unset, then `scripts/update_readme.py`,
then `git diff --exit-code` on `README.md` and `results/v2/`. The last step is the
one that matters: it fails the build if any committed number differs from what the
pipeline produces. N1 would have been caught on the first run.

## 4. CI

Rewrite `.github/workflows/ci.yml`: trigger on push to `master`, `preprint` and
pull requests, which fixes N7. Install from `uv.lock`. Run the verify sequence
above. Keep integration tests excluded, since they would hit yfinance and a live
API.

## 5. Paper

Rewrite `paper/main.tex` in ACM `sigconf` against the v2 design, for the ICAIF
2026 workshop on LLMs and Generative AI for Finance, non-archival.

Section plan:

1. **Abstract.** The contamination estimate in both IC and Sharpe terms, the
   label-free detector, and the framing contrast. No claim of a trading strategy.
2. **Introduction.** Framed as model risk and evaluation. The contribution is a
   measurement protocol and two detectors, not alpha.
3. **Related work.** Positioned against Didisheim, Fraschini and Somoza (2025) as
   a replication and extension, and against the ChatGPT return-prediction
   literature. States plainly what is replicated and what is new.
4. **Experimental design.** Grid, subjects and cutoff provenance, the recall
   probe, data hygiene, the three demeanings, and the segment problem.
5. **Cross-sectional leakage.** IC +0.166 against -0.019, bootstrap p = 0.017.
   The decomposition showing the level call is a stale prior.
6. **Counterfactual-date test.** The sharpest evidence, p = 0.004.
7. **Label-free changepoint detector.** Template similarity, the changepoint, and
   the refusal channel.
8. **Recall versus forecast framing.** IC +0.166 against +0.004.
9. **Portfolio implications.** Sharpe 2.14 against 0.40, with the mismatched-month
   null. Framed as what a contaminated backtest would have shown, not as a
   strategy.
10. **Limitations.** The difference-in-differences is registered and not
    identified with the available subjects. The deep-segment contrasts are not
    significant, p = 0.059 and p = 0.098 on 15 pre-cutoff months. The cache is the
    canonical record because Groq retired `llama-3.3-70b-versatile` mid-project,
    and six buffer months are permanently unobtainable. One reported subject.
11. **Conclusion.**
12. **AI-use disclosure.** A plain statement that the codebase and analysis were
    built with AI coding assistance, with the division of labour described. I will
    place this in the methods, with a pointer from the acknowledgements, since a
    referee is more likely to want it next to the protocol than at the end.

Results ordered by what carries significance: counterfactual-date p = 0.004,
Sharpe null p = 0.004, full-window IC gap p = 0.017, changepoint p = 0.010 or its
corrected value under 2a, and the framing contrast.

Every number will come from a `\newcommand` macro file generated from
`results/v2/` by a script, so the paper cannot drift from the artifacts. The
existing `scripts/make_tables.py` does this for v1 and will be rewritten rather
than replaced.

`SUBMISSION.md` and `docs/methodology.qmd` are then brought into line. The
methodology is already v2 and current; it needs the N3 quantities cited to their
new artifact fields, the N4 correction, and a de-AI prose pass.

## 6. README

Rewrite to the same prose standard: overview, install, one-command reproduction,
cache and data provenance including the retirement of the Groq subject, generated
results table, limitations, licence, citation. Add `CITATION.cff`. The repository
has an MIT licence declared in `pyproject.toml` but no `LICENSE` file; I will add
one unless you prefer otherwise.

## 7. DEFENSE.md

For each result and method: a plain-language explanation, the objection a
skeptical referee raises, and the response. Covering the cross-sectional IC,
name-demeaning and the segment choice, the moving-block bootstrap, the
counterfactual-date randomization, the changepoint detector, template similarity,
the refusal channel, why the difference-in-differences is not identified, and the
power limits on the deep segments.

I will write the objections as a referee would put them, including the ones that
do not have a clean answer. Where the honest response is "this is a limitation,
and here is why it does not sink the main claim", it will say that.

## 8. CHANGES.md

What changed, why, and which numbers moved as a result of 2a and 2c, with before
and after values.

---

## Decisions I need from you

1. **N1, the permutation fix.** Approve moving to a fixed 10000 permutations and
   regenerating all artifacts. Reported p-values will move by small amounts within
   Monte Carlo error. Without this the paper cannot quote a permutation p-value.
2. **N4, the changepoint count.** Approve running the full 10000 permutations. The
   reported 0.010 is currently a floor, not an estimate, and the value will change.
3. **N3, the cluster-SE simulation.** State it in the paper as a simulation result
   citing the test, or drop it.
4. **N10 and N11, the v1 surface.** Keep as-is, move under `src/llm_leakage/v1/`,
   or delete and rely on the tag. I recommend moving.
5. **LICENSE file.** MIT is declared in `pyproject.toml`; confirm I should add the
   file.

Items 1 and 2 are on the critical path. Everything in task 2 that does not touch a
number can proceed in parallel with your answer.

## Commit sequence

1. `docs: audit plan and open items` (this file and NOTES.md)
2. `fix: pin permutation counts and regenerate artifacts` (after approval)
3. `feat: emit level-call, segment IC and repetition to artifacts`
4. `build: declare scipy, add ruff, lockfile, tool config`
5. `style: ruff format and lint fixes`
6. `docs: module and function docstrings`
7. `ci: run tests, mypy, ruff and a reproduction check on master and preprint`
8. `docs: rewrite paper against v2 design`
9. `docs: rewrite README, add CITATION.cff and LICENSE`
10. `docs: DEFENSE.md and CHANGES.md`
