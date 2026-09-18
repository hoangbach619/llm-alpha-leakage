# llm-alpha-leakage

Measuring training-data contamination in LLM equity signals, and detecting it
without ground-truth returns.

An LLM asked to rank stocks on a historical date may be forecasting or it may be
recalling the outcome. Inside its training window the two are observationally
identical. This repository measures the difference on a pre-registered grid,
reports it in information-coefficient and Sharpe-ratio terms, and shows that the
contamination leaves a signature in the model's responses that can be measured
with no prices at all.

A controlled replication and extension of Didisheim, Fraschini and Somoza (2025).

## Result

For Llama 3.3 70B, documented cutoff 2023-12, on 50 US large caps:

| | In window | Out of window |
|---|---:|---:|
| Cross-sectional recall IC | **+0.166** | -0.019 |
| Dollar-neutral long-short Sharpe | **+2.14** | +0.40 |
| Template similarity of the model's own answers | +0.052 | +0.411 |
| Month-level direction call | 0.708 | 0.680 |

Four things follow, and the third and fourth are the reason the first two are
not the whole story.

**The leakage is worth a Sharpe ratio of about two, and it is not luck.** Against
a null that re-pairs months while holding both marginals fixed, the in-window
Sharpe sits at p = 0.003 and the in-window IC at p = 0.003. The IC gap has a
block-bootstrap p of 0.017.

**The leakage is cross-sectional, not directional.** The month-level direction
call barely moves across the cutoff, which makes it a standing prior about equity
markets rather than a memory. What collapses is the ordering of names within a
month. A dollar-neutral book holds exactly that component, so market-neutral
construction concentrates the exposure rather than removing it.

**A pre-cutoff advantage is not by itself evidence of recall.** A model with a
fixed preference for part of the cross-section scores a high IC in any period
where that preference paid. Splitting this model's pre-cutoff window at a
behavioural boundary separates the two: the earlier stretch survives
name-demeaning at +0.116, the later stretch falls to +0.001 despite sitting a
year inside the documented training window.

**Contamination is detectable without labels.** Asked about a month it has
coverage for, the model produces a different ranking each time. Asked about a
month it does not, it repeats a standing template. A changepoint search on that
series locates a boundary at 2022-12 (p = 0.001) using no prices, no returns and
no labels. A second subject, `openai/gpt-oss-120b`, supplies a blunter version of
the same channel: it refuses to answer for 100% of its post-cutoff months.

Full detail is in [`docs/methodology.qmd`](docs/methodology.qmd) and
[`paper/main.tex`](paper/main.tex).

## Install

```bash
uv sync --frozen --extra dev     # exact, from uv.lock
```

or

```bash
pip install -e ".[dev]"
```

Python 3.12 or later. No API key is needed for anything below.

## Reproduction, in two tiers

**Tier 1: every published number regenerates offline.** From the committed panels
and response cache, with no API key and no network:

```bash
make verify
```

That runs the unit tests, `mypy --strict`, `ruff`, then strips every API key from
the environment, regenerates `results/v2/`, the results block in this README and
the paper's macros, and fails if any committed file differs from what was
produced. Continuous integration runs the same sequence on every push. A number
that does not follow from the code and data in this repository cannot survive it.

**Tier 2: the panels cannot be regenerated from the models.** Groq retired
`llama-3.3-70b-versatile` during this work and no registered provider serves it.
Its 49 cached months are the only record of the registered result, and its six
buffer months, never queried, can no longer be obtained at any price. The
response cache is therefore tracked in version control and is the canonical
artefact rather than a convenience.

This reverses the policy the project started with. Excluding caches as
"reproducible artefacts" held only while every subject was still served.

## Data provenance

Prices are point-in-time adjusted closes with a per-ticker availability mask, no
backward filling. Model responses are cached under the SHA-256 hash of the model
id, the prompt, and the system prompt when it differs from the default, which is
what keeps the recall and forecast tasks in separate cache entries. Refusals are
cached too, as `{"scores": {}, "refused": true}`: a model declining to answer is a
measurement this benchmark reports.

Seeds are fixed at 42 throughout. The bootstrap and every permutation test use
10,000 replicates, set as a module constant rather than a command-line flag.
Permutation p-values use the add-one estimator of Phipson and Smyth (2010), which
is never zero and needs no clamping.

Each subject's training cutoff comes from a primary source, with the URL and a
verbatim quote recorded in [`configs/models.yaml`](configs/models.yaml).

## Results

<!-- RESULTS_START (generated by scripts/update_readme.py) -->

#### Cross-sectional leakage (the headline statistic)

| Subject | Cutoff | IC pre | IC post | Gap | Bootstrap p | Months (pre/post) |
|---|---|---:|---:|---:|---:|---:|
| `gpt-oss-120b` | 2024-06 | +0.0986 | n/a | n/a | n/a | 28/0 |
| `llama-3.3-70b-versatile` | 2023-12 | +0.1658 | -0.0194 | +0.1852 | 0.017 | 24/25 |

#### The same signal as a backtest

| Subject | Window | Months | Mean/mo | Ann. return | Sharpe | Max DD | Sharpe vs shuffled-month null |
|---|---|---:|---:|---:|---:|---:|---:|
| `gpt-oss-120b` | pre | 28 | +1.83% | +22.0% | **+0.94** | -26.2% | p = 0.038 |
| `llama-3.3-70b-versatile` | pre | 24 | +4.09% | +49.1% | **+2.14** | -14.9% | p = 0.003 |
| `llama-3.3-70b-versatile` | post | 25 | +0.72% | +8.7% | **+0.40** | -20.5% | p = 0.620 |

#### Label-free detectors (no returns used)

| Subject | Template similarity pre | post | Refusal rate pre | buffer | post | Cutoff located from responses | Documented |
|---|---:|---:|---:|---:|---:|---|---|
| `gpt-oss-120b` | +0.389 | n/a | 7% | 83% | 100% | 2022-01 (p = 0.295) | 2024-06 |
| `llama-3.3-70b-versatile` | +0.052 | +0.411 | 0% | n/a | 0% | 2022-12 (p = 0.001) | 2023-12 |

#### Level call against cross-section

The month-level direction call barely moves across the cutoff; the cross-section collapses. Leakage is cross-sectional.

| Subject | Level-call accuracy pre | post | Gap | Cross-sectional IC pre | post |
|---|---:|---:|---:|---:|---:|
| `gpt-oss-120b` | 0.571 | n/a | n/a | +0.0986 | n/a |
| `llama-3.3-70b-versatile` | 0.708 | 0.680 | +0.028 | +0.1658 | -0.0194 |

#### Where the memory actually lives

| Subject | Segment | Months | IC (`xs`) | IC (`2w`, segment-local) | IC (`2w`, window-level) | Repetition | Reading |
|---|---|---:|---:|---:|---:|---:|---|
| `gpt-oss-120b` | _not segmented_ | n/a | n/a | n/a | n/a | n/a | no significant behavioural changepoint |
| `llama-3.3-70b-versatile` | `post` | 25 | -0.0194 | -0.0417 | -0.0417 | +0.748 | genuine out-of-sample |
| `llama-3.3-70b-versatile` | `pre_deep` | 15 | +0.1610 | +0.1164 | +0.1717 | +0.096 | month-specific recall |
| `llama-3.3-70b-versatile` | `pre_late` | 9 | +0.1739 | +0.0009 | +0.1781 | +0.383 | standing tilt, no month memory |

#### Counterfactual-date ablation

| Subject | Window | IC, true month pairing | IC, shuffled months | p |
|---|---|---:|---:|---:|
| `gpt-oss-120b` | pre | +0.0986 | +0.0195 ± 0.0431 | 0.034 |
| `llama-3.3-70b-versatile` | post | -0.0194 | -0.0185 ± 0.0180 | 0.524 |
| `llama-3.3-70b-versatile` | pre | +0.1658 | -0.0064 ± 0.0641 | 0.003 |

#### Staggered-cutoff difference-in-differences

Subjects with a panel: `gpt-oss-120b` (2024-06), `llama-3.3-70b-versatile` (2023-12).
Distinct documented cutoffs: **2**.

- `ic_2w`: **not identified**, 0 identifying months.
- `template`: **not identified**, 0 identifying months.
- `refused`: **not identified**, 0 identifying months.

<!-- RESULTS_END -->

## Design

Every subject is scored on one pre-registered monthly grid
([`configs/grid.yaml`](configs/grid.yaml)): 50 liquid US large caps, 2021-10 to
2026-04, fixed before any subject was run. Pre-cutoff and post-cutoff labels are
derived from each subject's own documented cutoff, with three months either side
excluded as ambiguous.

At each month the model is asked, at temperature zero, to recall the total return
of each name over that calendar month, from memory, with no price data in the
prompt. The task needs no forecasting ability, so a null result cannot be blamed
on the model lacking skill.

Scoring is a cross-sectional Spearman rank correlation, under two demeanings: one
removing the month's mean, leaving the dollar-neutral bet, and one additionally
removing each name's own average within a behavioural segment, leaving only
month-specific deviation. The choice of segment decides the answer, and
[`docs/methodology.qmd`](docs/methodology.qmd) explains why.

## Limitations

The staggered-cutoff difference-in-differences is registered and **not
identified** with the available subjects. The two with panels have nested rather
than crossing windows, giving zero identifying months, and the estimator refuses
to report a coefficient rather than return what a rank-deficient least-squares
problem would produce. Three distinct cutoffs are the minimum.

The segment-local contrasts are the cleanest statement of the effect and are
**not significant** at five percent: p = 0.059 and p = 0.098 on 15 pre-cutoff
months.

One subject carries the full contrast. Fifty US large caps are among the most
written-about equities in any corpus, so the estimate is plausibly an upper
bound.

## Layout

```
src/llm_leakage/
  grid.py            the pre-registered month grid and window labelling
  panel.py           the (model, month, ticker) panel and the demeaning rules
  registry.py        subjects, documented cutoffs and their primary sources
  clients/           OpenAICompatClient for live runs, OfflineClient for replay
  stats/             crosssec, portfolio, collapse, refusal, bootstrap,
                     permutation, welch
  experiment/        recall_test, ablations, did
  v1/                the superseded pooled-sign design, quarantined
scripts/
  run_grid.py        run one subject across the grid (cost-gated, resumable)
  analyse.py         regenerate every artefact offline
  update_readme.py   regenerate the results block above
  make_tables.py     regenerate the paper's macros and tables
  make_figures.py    regenerate the paper's figures from the panels
results/
  panels/            tidy per-subject panels and refusal sidecars
  v2/                machine-readable results, the source of every number here
docs/methodology.qmd full methodology, estimators, threats to validity
paper/main.tex       the paper (ACM sigconf); `make paper` builds it
DEFENSE.md           each result, the referee's objection, and the response
```

## Citation

See [`CITATION.cff`](CITATION.cff).

## Licence

MIT. See [`LICENSE`](LICENSE).

## AI-use disclosure

The codebase and analysis pipeline were written with substantial assistance from
an AI coding assistant. The research question, design, choice of statistics and
interpretation are the author's. Details are in the paper's reproducibility
section.
