# llm-alpha-leakage

A benchmark that measures how much of a large language model's apparent
stock-prediction skill is **training-data memorisation** rather than **genuine
out-of-sample skill**.

## Research question

When an LLM appears to "predict" stock returns, is it forecasting, or is it
recalling price history it absorbed during training? An LLM that has memorised
the market looks skilful only on dates it could have seen in training. A model
with real skill performs comparably on dates after its knowledge cutoff, which
it cannot have seen. This benchmark quantifies the gap.

## Design

The benchmark runs two complementary tests against the same model, cache and
pre-registered config. The full specification, results and statistical controls
are in [`docs/methodology.qmd`](docs/methodology.qmd), which is the authority
for every quantitative claim; no number in this file is hand-typed (the
per-model table below is generated from the artefacts in `results/`).

### Test 1 — in-window versus out-of-window IC

An **in-window versus out-of-window** comparison built around the model's
training cutoff:

1. **Pre-registration.** The universe, the prediction dates, the forward horizon
   and the cutoff are locked in a per-subject `configs/<model>.yaml` *before*
   any run, so the result cannot be fit after the fact. The registered run
   reported in the methodology doc is `configs/groq.yaml` (Llama 3.3 70B).
2. **Signal.** At each pre-registered date the model is asked, at temperature 0,
   for a cross-sectional directional ranking of a fixed universe of 50 liquid US
   large caps. Every response is cached to disk keyed by a hash of
   `(model, prompt)` — plus the task instruction when it differs from the
   default — so runs are reproducible and never re-billed.
3. **Scoring.** Each date's signal is scored against the realised forward log
   return with an **information coefficient** (cross-sectional Spearman rank
   correlation).
4. **Split.** Per-date ICs are aggregated separately over **pre-cutoff** dates
   (memorisation possible) and **post-cutoff** dates (genuine out-of-sample),
   with an ambiguous 90-day buffer window on each side of the cutoff excluded.
5. **Leakage statistic.** We report `IC_pre`, `IC_post` and their gap. The
   primary significance on the gap is a **moving-block bootstrap** over dates
   (block length 3, 10,000 replicates, seed 42); a **Welch t-statistic** is
   reported alongside as an equal-weight-per-date companion. A large positive
   `IC_pre − IC_post` is the memorisation signal.

Data hygiene is part of the design: prices are point-in-time adjusted closes
from yfinance, the universe carries a per-ticker `available_from` mask to avoid
survivorship bias, log returns come from `adj_close`, and **no backward filling**
is ever applied.

### Test 2 — direct recall probe (memorisation detector)

Where test 1 infers memorisation from cross-sectional *skill*, the recall probe
asks the model to recall a verifiable fact directly: the approximate monthly
return of each ticker in a given month, from memory, with **no price data in the
prompt**. A model that memorised its training window can recall pre-cutoff
returns but must guess post-cutoff ones, so pre-cutoff recall should be more
accurate and more often directionally correct. Directional accuracy is scored on
a single pooled confusion matrix per window (**balanced accuracy** and **MCC** as
the primary metrics, robust to the pooled up-rate), with inference by a
month-level moving-block bootstrap and a clustering-aware (within-month)
permutation null. This needs no cross-sectional skill — it is a pure memory
check.

### Reproducibility standards

`SEED=42`, single-threaded (`n_jobs=1`, set in `src/llm_leakage/config.py`),
pinned dependencies, full type hints, and both response and price caches on
disk. The deterministic core (stats, config, mocked client) is exercised in CI
on GitHub Actions; live slices run locally against the cached, pre-registered
config.

## Layout

```
src/llm_leakage/
  clients/      LLM interface — abstract LLMClient + provider clients incl. the
                provider-agnostic OpenAICompatClient (Together/OpenRouter/Groq)
  data/         point-in-time universe + price/return loading
  experiment/   test 1 (IC), test 2 (recall probe), placebo sweep, entity masking
  stats/        information coefficient and the leakage statistic
  registry.py   model registry loader (configs/models.yaml)
  windows.py    per-model window derivation from a documented cutoff
  config.py     frozen, validated pre-registration loaded from YAML
configs/models.yaml   model registry: hosted id, provider, licence, documented
                      cutoff and its source URL, per subject
configs/groq.yaml     locked Llama 3.3 70B run config (cutoff Dec 2023, served by Groq) — the reported subject
configs/gpt-oss-120b.yaml, configs/llama-4-scout.yaml
                      locked extension-subject configs, windows derived from
                      each model's own documented cutoff (runs pending)
configs/gpt4o.yaml    locked GPT-4o config (cutoff Oct 2023) — registered, not yet run
configs/gemini.yaml   locked Gemini 2.5 Flash config (cutoff Jan 2025) — registered, partial exploratory slice only
scripts/              run_model.py (cost-gated runner -> results/<key>.json),
                      placebo_sweep.py, run_masking.py, make_model_config.py,
                      make_tables.py (paper tables), update_readme.py
results/              machine-readable results per subject (source of every
                      published number)
paper/                LaTeX preprint; compiles with latexmk -pdf main.tex
tests/unit, tests/integration
docs/methodology.qmd     Quarto methodology writeup (renders to HTML)
docs/model_selection.md  extension-subject selection evidence and windows
notebooks/run_slice.ipynb   end-to-end slice on a short, cheap date range
```

## Quick start

```bash
pip install -e ".[dev]"
cp .env.example .env             # then fill in the key(s) you need for live runs
# OPENAI_API_KEY (GPT-4o), GOOGLE_API_KEY (Gemini), GROQ_API_KEY (Llama 3.3)
pytest tests/unit                # deterministic core, no network
jupyter lab notebooks/run_slice.ipynb   # first live slice (small + cached)
```

## Paper

The benchmark is written up as a preprint in [`paper/`](paper/) (compile with
`latexmk -pdf main.tex`). In brief: when a large language model appears to
predict stock returns it may be forecasting or it may be recalling price
history it saw in training, and the two are indistinguishable inside the
training window. The paper aligns evaluation windows to each model's
documented training cutoff and runs two probes against a pre-registered,
cached, seed-fixed configuration: a cross-sectional ranking probe scored by
information coefficient, and a direct recall probe that asks for each
stock's monthly return from memory. For the registered open-weight subject
(Llama 3.3 70B) the ranking probe finds no skill on either side of the
cutoff, while the recall probe finds a directional memorisation gap that is
significant under a month-level block bootstrap and a clustering-aware
permutation null, sits at chance out of sample, survives a placebo boundary
and appears as a step at the cutoff rather than a slope in age; magnitude
recall shows no gap. Every number in the paper is generated from the
machine-readable artefacts in `results/` by `scripts/make_tables.py`;
missing runs render as visible PENDING markers.

### Per-model results

<!-- RESULTS_TABLE_START (generated by scripts/update_readme.py) -->
| Subject | Documented cutoff | BA pre | BA post | Gap | Bootstrap p | Permutation p |
|---|---|---|---|---|---|---|
| llama-3.3-70b-versatile | 2023-12-31 | 0.6111 | 0.4940 | +0.1171 | 0.0130 | 0.0343 |
| gpt-oss-120b | 2024-06-30 | *pending* `scripts/run_model.py --model-key gpt-oss-120b --full-run` |  |  |  |  |
| llama-4-scout | 2024-08-31 | *pending* `scripts/run_model.py --model-key llama-4-scout --full-run` |  |  |  |  |

*Direct recall probe, pooled balanced accuracy (BA) on the sign of the monthly return; bootstrap p from the month-level moving-block bootstrap, permutation p from the within-month (clustering-aware) null, both two-sided. Generated from `results/*.json`; do not edit by hand.*
<!-- RESULTS_TABLE_END -->

## Status

**The reported, statistically hardened finding covers one subject: Llama 3.3
70B (`llama-3.3-70b-versatile`, served by Groq).** Both tests have completed
full runs for this subject, and every response is cached on disk (the cache
itself is not tracked in git; a rerun on Groq's free tier regenerates it at no
cost). See
[`docs/methodology.qmd`](docs/methodology.qmd) for the exact figures, inference
and controls; in brief:

- **Test 1 — in-window vs out-of-window IC.** Null. The model shows no
  cross-sectional ranking skill on either side of its cutoff, so the indirect
  probe has nothing to detect.
- **Test 2 — direct recall probe.** A directional memorisation gap. Pre-cutoff
  balanced accuracy on the sign of monthly returns is above chance and
  post-cutoff balanced accuracy sits at chance; the gap is significant under
  the month-level moving-block bootstrap and the clustering-aware within-month
  permutation null, though not under the equal-weight-per-month Welch t.
  Magnitude recall shows no gap — the memory is coarse, sign-only.
- **Controls (done, reported in the methodology doc).** Class-balance check on
  the pooled base rate; within-month vs free permutation comparison; a placebo
  cutoff placed inside the post window (no gap across a boundary the model
  never had); and a by-year trajectory showing a step at the cutoff rather
  than a smooth "older is easier" slope.

**No results are claimed for any other model.** `configs/gpt4o.yaml` and
`configs/gemini.yaml` are locked pre-registrations for future subjects:
GPT-4o has not been run under its registered config, and Gemini 2.5 Flash has
only a partial, exploratory test-1 slice (9 of 36 registered dates, cached in
the repo) — exploratory means unscored, unreported and carrying no claim.

Robustness and next steps:

- **Cutoff-alignment placebo sweep.** Done for the registered subject
  (`scripts/placebo_sweep.py`, offline from cached predictions):
  `results/placebo_llama-3.3-70b-versatile.json` plus a figure in
  `paper/figures/`. The honest read is in the paper's robustness section:
  the cumulative design inherits the global step at every candidate, so the
  localisation evidence rests on the by-year step and the within-post
  placebo, and the sweep additionally reveals that recall strength varies
  inside the training window.
- **Counterfactual perturbation (entity masking).** Implemented
  (`scripts/run_masking.py`, cost-gated); run pending. Re-runs the
  pre-cutoff months with tickers anonymised: collapse toward chance means
  entity-keyed memory, survival above chance bounds market-regime recall.
- **Multi-model extension.** Two further open-weight subjects with
  primary-documented cutoffs are registered with locked, cutoff-derived
  window configs: gpt-oss-120b (June 2024) and Llama 4 Scout (August 2024);
  see [`docs/model_selection.md`](docs/model_selection.md) for the selection
  evidence, including why Qwen 2.5 72B, Mistral Large 2, DeepSeek-V3 and
  Gemma 2 27B were excluded (no vendor-documented cutoff). Runs are gated on
  an API key and explicit cost approval after a 20-sample smoke test.
