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

The first test (`v1`) is an **in-window versus out-of-window** comparison built
around the model's training cutoff:

1. **Pre-registration.** The universe, the prediction dates, the forward horizon
   and the cutoff are locked in `configs/gpt4o.yaml` *before* any run, so the
   result cannot be fit after the fact.
2. **Signal.** At each pre-registered date the model is asked, at temperature 0,
   for a cross-sectional directional ranking of a fixed universe of 25 liquid US
   large caps. Every response is cached to disk keyed by a hash of
   `(model, prompt)`, so runs are reproducible and never re-billed.
3. **Scoring.** Each date's signal is scored against the realised forward log
   return with an **information coefficient** (cross-sectional Spearman rank
   correlation).
4. **Split.** Per-date ICs are aggregated separately over **pre-cutoff** dates
   (memorisation possible) and **post-cutoff** dates (genuine out-of-sample),
   with an ambiguous buffer window around the cutoff excluded.
5. **Leakage statistic.** We report `IC_pre`, `IC_post`, and a **Welch
   t-statistic** on their difference. A large positive `IC_pre − IC_post` is the
   memorisation signal.

Data hygiene is part of the design: prices are point-in-time adjusted closes
from yfinance, the universe carries a per-ticker `available_from` mask to avoid
survivorship bias, log returns come from `adj_close`, and **no backward filling**
is ever applied.

### Reproducibility standards

`SEED=42`, single-threaded (`n_jobs=1`), pinned dependencies, full type hints,
and both response and price caches on disk. The deterministic core (stats,
config, mocked client) is exercised in CI on GitHub Actions; live slices run
locally against the cached, pre-registered config.

## Layout

```
src/llm_leakage/
  clients/      LLM interface — abstract LLMClient + GPT4oClient, GeminiClient (cached)
  data/         point-in-time universe + price/return loading
  experiment/   prompt -> signal -> per-date IC -> pre/post test
  stats/        information coefficient and the leakage statistic
  config.py     frozen, validated pre-registration loaded from YAML
configs/gpt4o.yaml    locked GPT-4o run config (cutoff Oct 2023)
configs/gemini.yaml   locked Gemini 2.5 Pro run config (cutoff Jan 2025)
tests/unit, tests/integration
docs/methodology/    (empty for now)
notebooks/run_slice.ipynb   end-to-end slice on a short, cheap date range
```

## Quick start

```bash
pip install -e ".[dev]"
export OPENAI_API_KEY=...        # only needed for live runs
pytest tests/unit                # deterministic core, no network
jupyter lab notebooks/run_slice.ipynb   # first live slice (small + cached)
```

## Status — v1

This is **v1**: the in-window versus out-of-window test only. Three further
tests are planned to corroborate or rule out alternative explanations for any
observed gap:

- **Fake-cutoff (placebo).** Re-run the split at cutoffs where no real
  knowledge boundary exists. A genuine leakage effect should vanish; a spurious
  pre/post difference driven by regime change would persist.
- **Counterfactual perturbation.** Perturb identifying details in the prompt
  (e.g. anonymise or relabel tickers). Memorised skill should collapse under
  perturbation while real reasoning should degrade gracefully.
- **Membership inference.** Directly test whether specific historical price
  sequences were in the training set, providing a leakage estimate independent
  of the return-prediction task.
