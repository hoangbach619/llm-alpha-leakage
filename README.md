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
for every quantitative claim; nothing below restates a number from it.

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
  clients/      LLM interface — abstract LLMClient + GPT4oClient, GeminiClient, GroqClient (cached)
  data/         point-in-time universe + price/return loading
  experiment/   prompt -> signal -> per-date IC -> pre/post test (test 1); recall probe (test 2)
  stats/        information coefficient and the leakage statistic
  config.py     frozen, validated pre-registration loaded from YAML
configs/groq.yaml     locked Llama 3.3 70B run config (cutoff Dec 2023, served by Groq) — the reported subject
configs/gpt4o.yaml    locked GPT-4o config (cutoff Oct 2023) — registered, not yet run
configs/gemini.yaml   locked Gemini 2.5 Flash config (cutoff Jan 2025) — registered, partial exploratory slice only
tests/unit, tests/integration
docs/methodology.qmd   Quarto methodology writeup (renders to HTML; references.bib alongside)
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

Planned next steps, to corroborate or rule out alternative explanations:

- **Cutoff-alignment placebo sweep.** Sweep candidate cutoffs monthly across
  the sample and recompute the pre/post gap at each; the discontinuity should
  appear only at the model's true cutoff. (The single placebo split inside the
  post window is already done.)
- **Counterfactual perturbation (entity masking).** Re-run a pre-cutoff
  subsample with tickers and company names anonymised. Memorised skill should
  collapse toward chance while real reasoning should degrade gracefully.
- **Multi-model extension.** Run the identical protocol on further open-weight
  models with documented training cutoffs, deriving each model's pre/post
  windows from its own cutoff.
