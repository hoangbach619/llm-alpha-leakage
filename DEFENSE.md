# DEFENSE

Every result and method in this repository, written as: what it is in plain
language, the objection a skeptical referee raises, and the answer. Where the
honest answer is that something is a limitation, it says so.

Numbers here are quoted from `results/v2/` and regenerate with `make verify`.

---

## 1. The cross-sectional information coefficient

**What it is.** Each month, the model is asked to recall the return of 50 stocks
from memory. Rank its 50 answers, rank the 50 realised returns, and correlate the
two ranks. That is one month's IC. Average over months inside the training window
and over months outside it. Inside: +0.166. Outside: -0.019.

An IC of 0.166 is large. Published cross-sectional equity signals typically run
between 0.02 and 0.05.

**Objection.** *Spearman on 50 names is noisy, and you have 24 months. You are
reading tea leaves.*

**Response.** The gap has a moving-block bootstrap p of 0.017, and the in-window
IC has a t-statistic of 2.59 against zero. More to the point, the magnitude is
not the load-bearing claim; the collapse across the cutoff is, and that is
established twice more by tests that do not depend on the IC's absolute size
(sections 4 and 5).

**Objection.** *Why Spearman and not Pearson?*

**Response.** The model's stated percentages are invented. It will happily assert
that a stock returned 3.8% in a month when it returned 11%. Only the ordering
carries information, and a Pearson correlation would let those fabricated
magnitudes drive the statistic. Ranking also makes the result invariant to the
model's tendency to compress or inflate its numbers, which changes across the
cutoff.

---

## 2. Name-demeaning, and the segment choice

**What it is.** A model that always ranks NVDA first will score a positive IC in
any period when NVDA outperformed, without remembering anything about any
specific month. To remove that, subtract each stock's own average score, and each
stock's own average return, and re-correlate what is left. What survives is
month-specific.

**Objection.** *This is the step where you could have fooled yourself. Demeaning
over the wrong window gives whatever answer you want.*

**Response.** This is correct, and it is the most important methodological point
in the project. Demeaning over the whole pre-cutoff window gives IC +0.178 for
the 2023 stretch. Demeaning within that stretch gives +0.001. Same data, opposite
conclusion.

The mechanism: if a model answers erratically early in a window and then settles
into a near-constant template, the stock averages are dominated by the erratic
months and barely touch the template months, which survive the subtraction and
are then misread as recall.

**Objection.** *So you chose the segmentation that produced your result.*

**Response.** No. The boundary comes from the changepoint search (section 6),
which reads only the model's responses and never sees a realised return. The
segmentation was fixed before the segment ICs were computed, and it cannot have
been selected to flatter a contrast it never observed. The pipeline enforces the
order: `scripts/analyse.py` runs the detector first.

The conservative reading is also the one reported. Under segment-local demeaning
the effect is confined to 15 months and is *not* significant at five percent
(p = 0.059). The paper says so.

---

## 3. The moving-block bootstrap

**What it is.** To test whether the in-window and out-of-window ICs differ, resample
months and recompute. Resample contiguous blocks of three rather than individual
months.

**Objection.** *Why blocks? Why three?*

**Response.** Monthly ICs are serially dependent because market regimes persist.
An independent-draw bootstrap treats each month as fresh information, understates
the standard error and overstates significance. Block length three is the
standard n^(1/3) rate for series of 24 to 55 months. It is fixed in code and
reported in every artefact rather than tuned.

**Objection.** *You also report a Welch t. Which is it?*

**Response.** The bootstrap. The Welch t assumes independent months, which is the
assumption the bootstrap exists to relax. It is reported as an
equal-weight-per-month companion and is never the primary inference, in the paper
or in the code.

---

## 4. The counterfactual-date test

**What it is.** Take the model's answer for March 2022 and score it against
September 2022's returns. Do that for every month, under permutations that leave
no month paired with itself. If the in-window IC is genuine month-specific
recall, it must collapse, because an answer about March should say nothing about
September.

In window: true pairing +0.166, mismatched pairings -0.006 (sd 0.064), p = 0.003.
Out of window: true -0.019, mismatched -0.018, p = 0.524.

**Objection.** *This is just a permutation test. What does it add?*

**Response.** It holds the calendar period fixed. Every other test compares one
period against another, so a referee can always ask whether 2022 was simply an
easier cross-section to rank than 2025. This test uses only in-window months and
varies nothing but the correspondence between answers and outcomes. A period
effect cannot produce it.

It is also the test that distinguishes recall from a standing tilt without
relying on the segmentation, since a static ranking scores the same against any
month's returns and would show no gap here.

**Objection.** *Why derangements rather than plain shuffles?*

**Response.** A plain shuffle leaves some months paired with their own returns,
which puts true pairings inside the null and biases it toward the observed
statistic. Derangements are rejection-sampled, and the property is asserted in
`tests/unit/test_ablations.py`.

---

## 5. The Sharpe null

**What it is.** The same re-pairing, carried through to the portfolio. Rank-weight
the cross-section into a dollar-neutral book, and ask what Sharpe ratio the book
earns when each month's weights are applied to a different month's returns.

Observed +2.14, null mean -0.02 with sd 0.75, p = 0.003.

**Objection.** *A Sharpe ratio of 2.14 on 24 months is meaningless. The standard
error alone is about 0.77.*

**Response.** Agreed, which is why it is never quoted bare. A normal
approximation is the wrong reference here: the null is constructed by re-pairing,
which preserves the real return distribution, the real cross-sectional structure
of the answers and the real serial dependence, and breaks only the
correspondence. The observed value sits at p = 0.003 against that null.

The out-of-window Sharpe of +0.40 fails the same test (p = 0.620), which is the
correct reading: it is what a static template earns by drifting with the market,
not residual skill.

**Objection.** *No transaction costs. The Sharpe is fictional.*

**Response.** Deliberately. Costs would only reduce the in-window Sharpe, and the
argument is that the in-window Sharpe is spurious. Adding costs would weaken a
number we are trying to discredit. No optimiser, no shrinkage and no leverage
target either, for the same reason: nothing about the result should be
attributable to portfolio engineering.

---

## 6. The changepoint detector

**What it is.** Scan every admissible split of the template-similarity series,
take the split maximising a two-sample t, and calibrate by permutation. For the
primary subject it lands at 2022-12 with statistic 7.39 and p = 0.001.

**Objection.** *You took a maximum over about forty candidate splits and then
reported its t-statistic. That is guaranteed to look significant.*

**Response.** Which is exactly why it is calibrated by permutation rather than
against a t distribution. The null shuffles the months and re-runs the entire
scan, maximum included, so the reference distribution has the same selection
built into it.

**Objection.** *Your detector puts the boundary at 2022-12 and the vendor says
2023-12. Your detector is wrong.*

**Response.** They measure different things. The vendor documents when data
collection stopped. The detector measures when the model stops producing
month-specific content. The return-scored segment analysis agrees with the
detector and not with the vendor: the 2023 months show no month-specific recall.
One explanation is that retrospective commentary about a month is mostly written
well after the month, so a corpus with a 2023-12 cutoff is thin on 2023. We do
not test that mechanism and say so.

**Objection.** *Earlier this p-value was 0.010 and now it is 0.001.*

**Response.** The earlier value was the resolution floor of a hundred
permutations, clamped, and reported as though it were a point estimate. The code
declared ten thousand replicates and ran a hundredth of that. It now runs the
stated count and uses the add-one estimator. The defect and the change are
recorded in `CHANGES.md` and `NOTES.md`.

---

## 7. Template similarity

**What it is.** For each month, correlate the model's ranking against every other
month's ranking and average. High means the model is repeating itself; low means
each month's answer is its own. In window +0.052, out of window +0.411. No prices
are used.

**Objection.** *Low repetition could just mean the model is noisy in that period,
not that it remembers anything.*

**Response.** On its own, yes. That is why it is never presented as sufficient.
The claim is joint: repetition is low *and* the answers are accurate in the same
months, and both properties disappear at the same boundary. Noise would give low
repetition with no accuracy.

**Objection.** *Why not simply lag-one autocorrelation?*

**Response.** Adjacent months are genuinely correlated in the market, so a model
that recalls two consecutive months *correctly* shows high lag-one
autocorrelation for a legitimate reason, and the statistic would penalise real
recall. Averaging against all other months, most of them distant and
uncorrelated, removes that confound. Lag-one is reported as a companion (+0.383
against +0.693).

**Objection.** *Why does this matter if you already have the IC?*

**Response.** Because it needs no outcomes. It can be run on a period whose
returns you do not have, are not allowed to see, or have not happened yet, and it
can be swept across the calendar to locate a boundary rather than assume one.
That is what makes the vendor's cutoff checkable rather than trusted.

---

## 8. The refusal channel

**What it is.** `openai/gpt-oss-120b` declines to answer for 7% of its in-window
months, 83% of buffer months and 100% of out-of-window months. It states its own
boundary.

**Objection.** *This is an artefact of that vendor's safety tuning, not a
scientific finding.*

**Response.** Partly true, and it is reported as a property of the subject rather
than of language models. The substantive point survives: refusal and leakage are
two ends of one axis. A model that refuses cannot be used to build a contaminated
backtest, because there is nothing to backtest. The risk sits entirely with
models that answer anyway, and the primary subject answered every month of the
grid with specific fabricated percentages, including months two years past its
cutoff.

**Objection.** *You have no post-cutoff data for that subject, so it contributes
nothing.*

**Response.** It contributes the refusal boundary and in-window observations, and
it is described as a secondary subject throughout. Its template-collapse
changepoint is correctly insignificant (p = 0.295), because the months it
answered all lie on one side of the boundary. The two detectors are complements.

---

## 9. The level-call decomposition

**What it is.** Split the model's answer into the month's average, which is a
market-direction call, and the ordering within the month. The direction call is
0.708 accurate in window and 0.680 out. The cross-section goes from +0.166 to
-0.019.

**Objection.** *So what?*

**Response.** It decides who is exposed. A quantity that does not decay across
the cutoff is not a memory of the period; it is a prior about the direction of
equity markets. All of the leakage sits in the cross-section, which is precisely
what a dollar-neutral book holds. Market-neutral construction concentrates the
exposure rather than removing it, which inverts the intuition that leakage is a
"remembering the bear market" problem neutrality defends against.

It also explains why the earlier version of this work understated its own result:
a pooled directional-accuracy score adds the two components and reports the sum,
giving 0.611 against 0.494 and attributing it to the wrong place.

---

## 10. Why the difference-in-differences is not identified

**What it is.** With training cutoffs that differ across models, one calendar
month is inside one model's window and outside another's. Month fixed effects
would then absorb the period effect, and the leakage estimate would come from
within-month comparisons. We registered that design and cannot estimate it.

**Objection.** *You registered a design and did not run it. Why should I believe
you would have reported a null?*

**Response.** The estimator refuses. `did_estimate` regresses the treatment
indicator on the fixed effects and raises when the R-squared reaches one, rather
than returning the number least squares produces for a rank-deficient system. The
refusal is in the committed artefact (`results/v2/did.json`) with the count of
identifying months, which is zero. There is a test asserting that two subjects
cannot identify it.

**Objection.** *Two models with different cutoffs is surely enough.*

**Response.** No, and this is the subtle part. With exactly two subjects, every
month where they disagree has the later-cutoff model inside its window and the
earlier one outside it, always, by construction. On that sample the treatment
indicator is a relabelling of model identity, so it is collinear with the model
fixed effect. Three distinct cutoffs are the minimum, because the middle subject
is then treated in some disagreeing months and untreated in others.

**Objection.** *Then your causal claim is unsupported.*

**Response.** The causal claim does not rest on the cross-model design. It rests
on the re-pairing tests, which hold the calendar period fixed and vary only the
correspondence between answers and outcomes. Those are within-subject and are not
exposed to the period confound the DiD was meant to address.

---

## 11. Power

**Objection.** *Your cleanest result is not significant.*

**Response.** Correct, and it is stated in the abstract's scope paragraph, the
limitations section and this file. The segment-local contrasts run on 15
pre-cutoff months and give p = 0.059 and p = 0.098. Concentrating the effect
sharpens the point estimate and shrinks the sample at the same time.

What carries significance is the full-window IC gap (p = 0.017), the two
re-pairing tests (p = 0.003 each) and the changepoint (p = 0.001). The paper
leads with those and does not lead with the segment contrasts.

**Objection.** *Twenty-four months is a small sample for anything.*

**Response.** It is. The response is that the design compensates by using the
cross-section: each month contributes 50 paired observations to its IC, so the
per-month statistic is reasonably precise even though the number of months is
small. It does not compensate for the serial dependence across months, which is
what the block bootstrap handles.

---

## 12. The add-one p-value estimator

**What it is.** p = (1 + number of permutations at least as extreme) / (1 + N),
rather than the naive proportion.

**Objection.** *This is a cosmetic change that makes your p-values slightly
larger.*

**Response.** It makes them correct. The naive proportion can return exactly
zero, which asserts that no permutation of the data could match the observed
statistic, and no finite resampling scheme supports that claim. The previous code
clamped at 1/N instead, which produces a value that reads as a point estimate and
is really a floor. That is not hypothetical: the changepoint test reported 0.010
because 0.010 was its floor.

---

## 13. The framing contrast

**What it is.** Asked to *forecast* which names will outperform, the same model on
the same months gives an in-window IC of +0.004. Asked to *recall* what each name
did, +0.166.

**Objection.** *Then you engineered the prompt to produce leakage. This is not
what anyone would actually run.*

**Response.** That inverts the finding's direction. The concern is not that a
recall prompt leaks; it is that a *forecast* prompt can look clean on a
contaminated model. A practitioner who evaluates under forecast framing measures
nothing and concludes contamination is not their problem, while holding a model
that will hand over its memorised cross-section under a different prompt. The
measured leakage is a property of the prompt as much as of the model, which is
the practical warning.

---

## 14. Reproducibility and cache provenance

**Objection.** *Your headline subject cannot be re-run. How is any of this
verifiable?*

**Response.** Two tiers, stated separately in the README because conflating them
would overstate the claim. Every published number regenerates offline from the
committed panels and response cache with no API key; `make verify` enforces it
and CI runs it on every push, failing if any committed number differs from what
the code produces. The panels themselves cannot be regenerated, because the
provider retired the model mid-project and six buffer months are permanently
unobtainable.

That is why the response cache is tracked in version control. The project
initially excluded caches as "reproducible artefacts", which held only while
every subject was still served.

**Objection.** *How do I know the committed numbers came from the committed code?*

**Response.** Run `make verify`. The gate was validated by injecting a false
information coefficient into an artefact and confirming that it fails and prints
the offending diff. It has already caught one real defect: artefacts generated at
a permutation count other than the documented default.

**Objection.** *You used an AI assistant to build this.*

**Response.** Disclosed in the paper, the methodology and the README. It wrote and
refactored code and proposed diagnostics; the question, design, choice of
statistics and interpretation are the author's. It also found several defects in
an earlier version of the analysis, including the clamped p-value and the
demeaning choice that misclassified a segment, both of which are recorded in
`CHANGES.md`. Every statistical claim was verified against regenerated artefacts,
which is the same standard any coauthor's work would face.
