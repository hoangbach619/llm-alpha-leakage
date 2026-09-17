# Submission

Target venue: the ICAIF 2026 workshop on LLMs and Generative AI for Finance.
Non-archival, ACM `sigconf`.

## Building

```bash
make verify   # tests, types, lint, and the offline reproduction check
make paper    # paper/main.pdf
```

`make paper` needs `acmart` and its dependencies. On TinyTeX:

```bash
tlmgr install acmart ncctools cmap
```

The paper compiles to five pages with no errors and no undefined references.

## What the paper claims

A measurement protocol for training-data contamination in LLM equity signals, and
two detectors that need no realised returns, demonstrated on one primary subject.

Headline numbers, all generated from `results/v2/` into `paper/generated/macros.tex`:

| Quantity | In window | Out of window |
|---|---:|---:|
| Cross-sectional recall IC | +0.166 | -0.019 |
| Dollar-neutral long-short Sharpe | +2.14 | +0.40 |
| Template similarity of the model's own answers | +0.052 | +0.411 |
| Month-level direction call | 0.708 | 0.680 |

Significance, in the order the paper presents it: counterfactual-date test
p = 0.003, Sharpe null p = 0.003, full-window IC gap p = 0.017, changepoint
p = 0.001. The recall against forecast framing contrast is IC +0.166 against
+0.004 on the same subject and months.

## What the paper does not claim

The staggered-cutoff difference-in-differences is registered and not identified
on the available subjects, and the paper says so with the reason. The
segment-local contrasts, which are the cleanest statement of the effect, are not
significant at five percent (p = 0.059 and p = 0.098 on 15 pre-cutoff months) and
are reported that way. One subject carries the full contrast. No general claim
about language models is made, and no trading strategy is proposed.

## Pre-submission checklist

- [x] Every number generated from artefacts; no hand-typed statistic in the text
- [x] `make verify` passes, including the offline reproduction check
- [x] Paper compiles with zero errors and no undefined references or citations
- [x] AI-use disclosure present, in the reproducibility section
- [x] Limitations state the unidentified design, the power limits, the single
      primary subject and the cache provenance
- [x] No API keys in the working tree or in any commit reachable from any ref
- [x] Licence file present and consistent with `pyproject.toml`
- [ ] Anonymise for review if the workshop requires it (currently author-visible)
- [ ] Page limit confirmed against the workshop call
- [ ] Camera-ready template confirmed (`sigconf` assumed)

## Repository state at submission

Primary subject `llama-3.3-70b-versatile` was retired by its provider during this
work. Its 49 cached months are the only record, its six buffer months cannot be
obtained, and the response cache is therefore tracked in version control and is
the canonical artefact. `results/v2/` regenerates from it offline with no API key.

The v1 pooled-sign design is preserved at tag `v1-pooled-sign` and its code is
quarantined under `src/llm_leakage/v1/`. The paper cites its forecast-framed run
for the framing contrast.
