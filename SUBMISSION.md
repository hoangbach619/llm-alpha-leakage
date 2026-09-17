# Submission plan and checklists

> **Superseded.** This describes the v1 pooled-sign design. The current
> cross-sectional design and results are in `README.md`; v1 is preserved at
> git tag `v1-pooled-sign`. See `docs/methodology.qmd` for what changed.


Working title: *Separating skill from memory in large language model stock
prediction: a cutoff-aligned leakage benchmark* (`paper/main.tex`).

## Blocking items before any posting

- [ ] Multi-model runs (gpt-oss-120b, llama-4-scout): export `TOGETHER_API_KEY`
      (or `OPENROUTER_API_KEY`); gpt-oss-120b can run on the existing
      `GROQ_API_KEY` free tier. Then per subject: `--smoke`, cost approval,
      `--full-run`, and `scripts/placebo_sweep.py`.
- [ ] Entity-masking run for the registered subject
      (`scripts/run_masking.py --model-key llama-3.3-70b-versatile`), same gate.
- [ ] Regenerate everything: `scripts/make_tables.py`, `scripts/update_readme.py`,
      `latexmk -pdf` in `paper/`; confirm the PDF contains **zero red PENDING
      markers** (or consciously decide to post with pending multi-model rows
      and say so in the text).
- [ ] Decide whether to commit the response cache (`notebooks/cache/`,
      currently gitignored). The paper claims replicability; the results JSONs
      are committed, but bit-exact re-derivation from raw responses requires
      the cache or a rerun against the (deprecable) hosted model.
- [ ] Final pass: `pytest tests`, `mypy --strict src scripts`, README table
      regenerated, version tag.

## SSRN (FEN)

- [ ] Account with author affiliation set.
- [ ] Abstract page fields: title, abstract (no maths markup), keywords
      (large language models; look-ahead bias; memorisation; data leakage;
      return prediction; backtesting), JEL codes (suggest C45, C58, G14, G17).
- [ ] Network: Financial Economics Network (FEN); suggested eJournals:
      Econometric Modeling: Capital Markets - Forecasting; Big Data & AI in
      Finance.
- [ ] Upload compiled `main.pdf` (SSRN takes PDF only; no source needed).
- [ ] Link the public code repository in the abstract page notes.
- [ ] Check SSRN's screening turnaround (typically a few business days) if
      timing matters for the ICAIF gate.

## arXiv (q-fin.ST, cross-list cs.LG)

- [ ] Primary category: q-fin.ST (Statistical Finance). Cross-list: cs.LG.
- [ ] **Endorsement status: UNKNOWN — check early.** q-fin.ST requires
      endorsement for first-time submitters in the archive; if the account
      lacks it, identify an endorser (co-author or colleague who has
      published in q-fin) at least a week before the planned posting.
- [ ] arXiv takes LaTeX source: upload `main.tex`, `references.bib` (or the
      generated `main.bbl`), `tables/*.tex`, `figures/*.pdf`. Confirm it
      compiles on arXiv's TeX Live; `\input` paths are relative and already
      compatible.
- [ ] Strip any red PENDING markers before posting (see blocking items).
- [ ] Licence selection (arXiv non-exclusive licence is the default and
      fine for later journal submission).
- [ ] Abstract within arXiv's length limit; no LaTeX macros in the abstract
      field (the macro-generated numbers must be expanded to literals there —
      copy them from the compiled PDF, do not retype from memory).

## ICAIF 2026 gate

- [ ] **Go/no-go decision: 25 July 2026.** Criteria to decide GO: multi-model
      runs complete (both extension subjects), masking run complete, no
      PENDING markers, and the cross-model result either confirms the
      cutoff-alignment prediction or is honestly reportable as mixed.
- [ ] **Submission deadline: 2 August 2026.**
- [ ] Reformat to the ICAIF template (ACM `acmart` two-column; page limit per
      CFP, typically 8-9 pages plus references): the current `article` draft
      will need cutting, mainly Sections 3-4 condensed and the appendix
      dropped.
- [ ] Anonymise for double-blind review if the CFP requires it (it has in
      past years): remove author block, repository links, and self-identifying
      references from the submitted version.
- [ ] If NO-GO: SSRN + arXiv posting proceeds anyway; target the next venue
      window instead.

## Suggested order of operations

1. Complete blocking items (runs + regeneration).
2. arXiv endorsement check (lead time).
3. Post to SSRN and arXiv in the same week.
4. ICAIF go/no-go on 25 July 2026; if GO, cut the ACM version and submit by
   2 August 2026.
