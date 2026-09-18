# Referee preparation

Adversarial notes for the ICAIF 2026 workshop submission. Every objection here is
one a competent referee can raise from the PDF alone. The file is split into
objections the paper answers and weaknesses it does not, and the split is honest:
if an answer required hedging to survive, it went in the second list.

Statistics quoted here are the same macros the paper uses, regenerated from
`results/v2/`. Nothing in this file is a number the paper does not report.

---

## 1. The boundary question

This is the first thing a referee will push on, and the paper should be read as
standing or falling on the answer.

> **"Your behavioural boundary is 2022-12. The documented cutoff is 2023-12.
> Gao et al. and Lopez-Lira et al. both find the break at the documented cutoff.
> Either your changepoint is noise, or the vendor's cutoff is wrong, or your
> probe is measuring something that is not contamination. Pick one."**

The answer is none of the three, and Section 4.3 of the paper now makes it
directly rather than noting a contrast.

**The two probes are different functionals of the same corpus.** Exact-value
recall is a threshold property. One retrievable mention of a number is enough to
reproduce that number, so the statistic survives anywhere any account of the
period reached the training data. A cross-sectional ranking is a density
property. Ordering 50 names within a month requires that month's outcomes to be
represented across the cross-section, and scattered mentions of a few mega caps
will not produce a correct ordering of 50.

**Corpus coverage of a month accumulates for years after the month.**
Retrospective writing has the outcome in hand, and it keeps arriving. A corpus
closing in 2023-12 therefore holds two years of accumulated coverage of 2021 and
2022 against whatever was written about 2023 within months of it happening.

**That fixes the order of the two boundaries rather than leaving it free.** Thin
coverage still clears the threshold and no longer clears the density bar, so the
ranking signal has to fail first. The mechanism does not have a free parameter
that could have been tuned to produce a twelve-month gap; it predicts the sign of
the gap, and the sign is what we observe.

Three supporting points, if pressed further:

- **Two independent estimators agree and neither saw the other's answer.** The
  changepoint search runs on the template series and never touches a realised
  return; it puts the boundary at 2022-12 with statistic 7.39 and p = 0.001. The
  segment analysis is scored against returns and splits at 2023-01. A referee
  who believes the boundary is an artefact has to explain why a return-free
  statistic and a return-scored one land one month apart.
- **The template series independently shows the transition a year early.**
  Month-to-month repetition is +0.096 in the deep stretch, +0.383 in the later
  stretch and +0.411 after the documented cutoff. Through 2023 the model is
  already answering close to the way it answers about months it has no coverage
  of at all.
- **The direction of the error matters for practice.** Splitting at the
  documented cutoff does not understate contamination, it misattributes it. The
  later stretch has a raw cross-sectional IC of +0.174, indistinguishable from
  the deep stretch's +0.161, and a segment-demeaned IC of +0.001 against +0.116.
  Pool them and a year of standing tilt is labelled recall.

**What is conceded.** The corpus-thinning account is a reconciliation and not a
result. We have not run an exact-value probe on this grid. The paper names the
test that would settle it, states that it is not run, and says what would falsify
the account: finding both boundaries in the same place. If a referee asks for
that experiment, it is the right experiment to ask for, and the honest reply is
that the primary subject has been retired by its provider and cannot be queried
again. See the cache-provenance weakness in Section 3.

---

## 2. Objections the paper answers

### "A Sharpe ratio of 2.14 on 24 months is noise."

Correct, on a normal approximation, and that is why one is not used. The book is
calibrated against a null that re-pairs months while holding both marginals
fixed. The null mean is -0.02 with standard deviation 0.75, and the observed
+2.14 gives p = 0.003. The Lo (2002) standard error of 0.77 is reported beside
it rather than in place of it. The paper's claim is about the *difference*
between +2.14 in window and +0.40 out, not about either level.

### "This is a factor tilt that happened to pay, not memory."

That objection is the paper's own third finding, and the segment analysis exists
because of it. Two further things answer it. Removing each name's own average
within a behaviourally homogeneous segment leaves +0.116 in the deep stretch and
+0.001 in the later one, so the later stretch is exactly the tilt the objection
describes and is reported as such. And the re-pairing test controls for a
standing tilt by construction: a month-invariant preference scores the same
against any month's returns, so it sits inside the null rather than beating it.
The null mean of -0.006 against a true pairing of +0.166 (p = 0.003) is the
month-specific component with the tilt removed.

### "You cherry-picked the segment split to get the contrast."

The split comes from the changepoint search, which runs on the model's own
responses and never sees a realised return. The segmentation cannot have been
chosen to flatter a return-scored contrast it was not shown. The search is also
signed so that only a rise in repetition counts, and it is permutation-calibrated
because a maximum over admissible splits is upward biased.

### "Balanced accuracy of 0.611 before the cutoff is not much of an effect."

That is the pooled directional score, and the paper reports it precisely to show
it is the wrong statistic. Pooling every name-month into one confusion matrix
adds the level call to the cross-section and reports the sum. The level call
barely moves across the cutoff, 0.708 against 0.680, so pooling dilutes the
component that does leak with one that does not. Scored cross-sectionally the
same cached responses give +0.166 against -0.019.

### "Market-neutral construction protects against this."

It does the opposite here, which is the paper's first finding. Neutrality removes
the level and keeps the cross-section, and the cross-section is the leaking
component.

### "Why not just mask the entity names?"

Because two results in opposite corners of the literature say masking is
uninformative about look-ahead bias. Glasserman and Lin find anonymised headlines
*outperform* and read it as a distraction effect dominating; Lopez-Lira et al.
report masking failing because models reconstruct entities from minimal context.
The repository implements the ablation and does not run it as evidence. The
counterfactual-date test is the substitute, and it leaves entity knowledge
untouched while breaking only the date.

### "The framing contrast compares two different pipelines."

It compares the v1 forecast-framed run against the v2 recall run, and the
comparison is like for like on everything that matters: same subject, same
50-name universe, same documented cutoff, same 90-day buffer, same seed, and the
same 24 pre-cutoff and 25 post-cutoff months. The IC is +0.004 under a forecast
framing against +0.166 under a recall framing. The v1 code is quarantined under
`src/llm_leakage/v1/` and tagged, so the run is reproducible.

### "You registered a difference-in-differences and did not estimate it."

Registered, attempted, and not identified. Two subjects give two distinct cutoffs
with nested rather than crossing windows and 0 identifying months. With two
cutoffs the later-cutoff model is the treated one in every disagreeing month, so
the treatment indicator is a relabelling of model identity. The estimator checks
for this and refuses rather than returning what a rank-deficient least-squares
problem would produce. Three distinct cutoffs are the minimum. Reporting the
refusal is the point, not an omission.

### "No transaction costs."

Deliberate and stated. Costs would only reduce the in-window Sharpe ratio, and
the in-window Sharpe ratio is the number the paper argues is spurious. Adding
costs strengthens the conclusion and weakens nothing.

### "Spearman throws away information."

The model's stated percentages are fabricated and their scale carries no
information, which is the whole premise of the probe. Pearson on invented
magnitudes would be measuring the fabrication.

---

## 3. Open weaknesses

No defence offered for these. If a referee leads with one of them, the reply is
agreement and a statement of what it would take to close it.

**One primary subject.** `llama-3.3-70b-versatile` carries the entire pre-cutoff
and post-cutoff contrast. `openai/gpt-oss-120b` refuses 100% of its post-cutoff
months, which removes its out-of-window observations. The paper claims a protocol
and its demonstration. It does not claim a fact about language models as a class,
and a referee who reads it as claiming one is reading it correctly as
insufficient for that claim.

**The cleanest result is not significant at five percent.** The segment-local
contrasts are the sharpest statement of the effect and sit at p = 0.059
(name-demeaned) and p = 0.098 (cross-sectional) on 15 pre-cutoff months.
Concentrating the effect sharpens the point estimate and shrinks the sample.
What carries significance is the full-window IC gap (p = 0.017), the two
re-pairing tests (p = 0.003 each) and the changepoint (p = 0.001).

**The corpus-thinning mechanism is untested.** See Section 1. It is labelled a
reconciliation in the paper and should stay labelled that way under pressure.

**The cache cannot be re-verified against the provider.** The primary subject was
retired during this work and is served by none of our registered providers. Its
cached responses are now the only record of the registered result, and its six
buffer months, never queried, cannot be obtained. Everything regenerates offline
from the cache, and a referee who does not trust the cache has no independent way
to check it. This is a real limitation and no amount of hashing fixes it.

**The universe is 50 US mega caps.** These are among the most written-about
equities in any corpus. The estimate is plausibly an upper bound and should not
be read as typical.

**One draw per month at temperature zero.** The design has no repeat-query
variation, so the template statistic measures repetition across *months* rather
than across repeated calls for the same month. The paper says so in both places
that describe it, and a referee is right that repeat draws at non-zero
temperature would be a second, independent way to measure the same collapse.
That experiment is not run here, and on a retired subject it cannot be.

**The detectors are demonstrated, not validated.** Two detectors on two models is
a demonstration that they fire where they should. It is not a false-positive rate
on models with known-clean training windows, which is what would make them
deployable.

---

## 4. Questions worth having an answer ready for

- *Would the protocol work on a model whose cutoff you do not know at all?*
  Yes, and that is the point of the label-free detectors. The changepoint locates
  a boundary without being told one. The refusal channel does it without
  statistics.
- *What happens on a genuinely uncontaminated model?* Untested. It is the
  false-positive question above and the most valuable single extension.
- *Is the effect specific to monthly returns?* Untested here. Didisheim et al.
  report bias worse at lower frequencies, so monthly is the favourable end and
  the result should be read as an upper bound on that axis too.
- *Why is the post-cutoff Sharpe +0.40 rather than zero?* Because the standing
  template drifts with the market. The re-pairing null mean out of window is
  +0.45, so +0.40 is what the template earns by existing, and p = 0.620.
