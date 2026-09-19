# Camera-ready checklist

Against the ICAIF 2026 workshop requirements as recorded in `SUBMISSION.md`.
Every mechanical item has a command beside it, so nothing here rests on memory.

Run the whole gate first:

```bash
make verify        # tests, types, lint, offline reproduction
make paper         # paper/main.pdf
```

Both work with no arguments. `make verify` resolves this project's venv by
absolute path rather than trusting `PATH`, so another interpreter sitting ahead
of it cannot break the import, and a `check-env` prerequisite reports one
actionable line if no usable interpreter is found. See RESOLVED-2 in `NOTES.md`.

---

## Blocking

- [ ] **Push `preprint` to `origin` and make it the default branch.**
      The title-page footnote and the reproducibility section both point at
      `github.com/hoangbach619/llm-alpha-leakage`. That repository's default
      branch is still `master`, which carries the superseded v1 pooled-sign
      design. A reviewer following the link today lands on the wrong project,
      and every reproducibility claim in the paper fails for them.

      ```bash
      git log --oneline master..preprint | wc -l   # commits not yet visible
      git status --short                            # expect clean
      ```

      Pushing is the author's call and is not done by the assistant. Nothing
      else on this list matters until it is done.

- [ ] **Author list final.** It locks at submission and cannot be changed
      afterwards. Currently sole author, Bach Nguyen.

- [ ] **Reviewer commitment acknowledged** in the submission form. At least one
      author must serve; as sole author that is Bach Nguyen.

---

## Venue requirements

- [x] **Format is ACM `sigconf`.** Recommended by the workshop, open format
      accepted. Submission is PDF.
      ```bash
      grep -n 'documentclass' paper/main.tex   # sigconf,nonacm
      ```
- [x] **Not anonymised.** Review is single-blind and authors are known to
      reviewers. The `anonymous` class option must not be present.
      ```bash
      grep -c 'anonymous' paper/main.tex       # expect 0
      ```
- [x] **Author name and affiliation on the paper.** Imperial College Business
      School, London.
- [x] **No length limit, so no padding and no cutting.** The paper is seven
      pages and stands as written: five before the figures went in, seven after
      the protocol diagram, the two data figures and the plain-language
      definitions.
      ```bash
      pdfinfo paper/main.pdf | grep Pages      # 7
      ```
- [x] **No overfull or underfull lines, and no float collisions.** Checked in
      the log, not by eye, and then confirmed by eye on every page.
      ```bash
      grep -c Overfull paper/main.log          # 0
      grep -c 'Underfull .hbox' paper/main.log # 0
      grep -c 'Font Warning' paper/main.log    # 0
      ```
- [x] **Repository linked from the paper**, in the title-page footnote, which
      is the only place the URL appears. Single-blind review means there is no
      identity to protect, so the link is not anonymised.
      ```bash
      pdftotext paper/main.pdf - | grep -c 'github.com/'   # 1
      ```
- [ ] **CCS concepts and keywords, if the submission form asks for them.** Both
      were dropped: the three concepts that fitted were broad enough to repeat
      the title, and neither is required at a non-archival workshop. The
      preamble records the syntax for putting them back, and the three concepts
      that were drafted are Applied computing~Economics, Computing
      methodologies~Natural language processing and General and
      reference~Evaluation. Concept ids for a CCSXML block come from ACM's own
      tool and are not written by hand.
- [x] **Non-archival.** No copyright block, `printacmref=false`, `setcopyright`
      is `none`.

## Integrity gates

- [x] **No hand-typed statistic in the paper.** Every number is a macro written
      by `scripts/make_tables.py` from `results/v2/`. A missing value renders as
      a visible `??` marker rather than silently vanishing. The figures are held
      to the same rule: `scripts/make_figures.py` draws them from the committed
      panel through the same library functions that produce the tables, so a
      figure cannot disagree with the table beside it.
      ```bash
      grep -c 'newcommand' paper/generated/macros.tex   # 224
      pdftotext paper/main.pdf - | grep -c '??'         # expect 0
      ```
- [x] **`make verify` passes with no arguments**, including the offline
      reproduction check that fails if any committed number differs from what
      the code produces. Verified with an Anaconda interpreter still first on
      `PATH`, which is the case a reviewer cloning the repository is most likely
      to hit.
- [x] **Paper compiles with zero errors and no undefined references.**
      ```bash
      grep -cE '^! ' paper/main.log && grep -c undefined paper/main.log
      ```
- [x] **Every citation verified against the published record**, title, authors,
      venue, year and the specific finding attributed. Three BibTeX warnings
      stand and are explained in `NOTES.md`: ICLR supplies no publisher or
      pages, and the Phipson article number cannot be paired with a `numpages`
      field that could not be verified. An unverifiable page count is not
      invented in a paper about models fabricating specifics.
- [x] **No API keys** in the working tree or in any commit reachable from any
      ref.
      ```bash
      git grep -IEn '(sk-|gsk_|AIza)[A-Za-z0-9_-]{16,}' $(git rev-list --all) -- 2>/dev/null | head
      ```
- [x] **Response cache tracked in version control.** The primary subject was
      retired by its provider, so the cache is the canonical artefact and the
      only record of the registered result.
- [x] **Licence present** and consistent with `pyproject.toml`.

## Content

- [x] **Limitations state everything that is open**: the unidentified staggered
      design, the deep-segment power limits at p = 0.059 and p = 0.098, the
      single primary subject, cache provenance, and the universe as an upper
      bound. None of these is softened.
- [x] **The early boundary is reconciled rather than noted**, and the
      reconciliation is labelled as such with the test that would settle it
      named and explicitly not run.
- [x] **Novelty claim is scoped.** The retrieval probe is conceded to
      Didisheim et al.; what is claimed is the cross-sectional scoring, the
      strategy-unit translation, the behaviourally estimated boundary and the
      label-free detectors.
- [x] **Prose scan clean.** No dashes, connective-adverb openers, meta-hedges,
      marketing verbs or filler adjectives. Paragraph length across the body
      runs 10 to 162 words.
- [ ] **Read `REFEREE.md` before the review period opens.** It leads with the
      boundary question, which is the objection most likely to arrive first.
- [x] **Both open items in `NOTES.md` resolved** on the author's approval: the
      introduction's phrasing of the template statistic, and the reproduction
      gate's interpreter resolution. Recorded as RESOLVED-1 and RESOLVED-2.

## After acceptance

- [ ] Tag the submitted commit so the PDF and the repository state are pinned to
      each other.
- [ ] If the workshop requests a camera-ready deadline change or a format
      change, re-run `make verify` and `make paper` before resubmitting. No
      number is edited by hand at any point.
