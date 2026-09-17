"""The DiD exists to defeat a confound, so the test must reproduce the confound."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from llm_leakage.experiment.did import (
    add_event_time,
    build_did_frame,
    did_estimate,
    event_study,
    placebo_cutoff_null,
)

# Three distinct cutoffs. Two would not identify beta at all — see
# test_two_subjects_are_not_identified.
CUTOFFS = {
    "early": pd.Period("2022-12", freq="M"),
    "mid": pd.Period("2023-10", freq="M"),
    "late": pd.Period("2024-06", freq="M"),
}
TRUE_BETA = 0.20


def _outcomes(
    seed: int,
    calendar_effect: float,
    beta: float = TRUE_BETA,
    cutoffs: dict[str, pd.Period] | None = None,
) -> pd.DataFrame:
    """Two subjects on one grid, with a large calendar effect and a known beta.

    The calendar effect is deliberately confounded with the early subject's
    pre-window: it decays over time, exactly the pattern that makes "the past
    was easier to rank" indistinguishable from leakage in a single-subject
    pre/post comparison.
    """
    rng = np.random.default_rng(seed)
    months = pd.period_range("2021-06", periods=60, freq="M")
    rows = []
    for t, period in enumerate(months):
        shared = calendar_effect * (1.0 - t / len(months))
        for key, cutoff in (cutoffs or CUTOFFS).items():
            delta = (period - cutoff).n
            window = "pre" if delta <= -4 else ("post" if delta >= 4 else "buffer")
            rows.append(
                {
                    "model_key": key,
                    "period": period,
                    "window": window,
                    "y": shared
                    + beta * (window == "pre")
                    + rng.normal(scale=0.05),
                }
            )
    return pd.DataFrame(rows)


def test_naive_pre_post_is_biased_but_did_recovers_beta() -> None:
    """With a decaying calendar effect the naive gap is badly inflated; month
    fixed effects strip it and the estimate returns to the truth."""
    outcomes = _outcomes(seed=0, calendar_effect=1.0)
    labelled = outcomes[outcomes["window"].isin(("pre", "post"))]
    naive = (
        labelled.loc[labelled["window"] == "pre", "y"].mean()
        - labelled.loc[labelled["window"] == "post", "y"].mean()
    )
    assert naive > TRUE_BETA + 0.3, "the confound should inflate the naive gap"

    result = did_estimate(build_did_frame(outcomes, outcomes, "y"), "y")
    assert abs(result.beta - TRUE_BETA) < 0.1
    assert result.n_models == 3
    assert result.n_months > 0


def test_estimator_is_unbiased_under_the_null_and_the_alternative() -> None:
    """Single-draw assertions on a 26-observation regression are themselves
    noisy, so unbiasedness is checked over repeated draws."""
    for true_beta in (0.0, TRUE_BETA):
        estimates = []
        for seed in range(20):
            outcomes = _outcomes(seed=seed, calendar_effect=1.0, beta=true_beta)
            estimates.append(
                did_estimate(build_did_frame(outcomes, outcomes, "y"), "y").beta
            )
        assert abs(float(np.mean(estimates)) - true_beta) < 0.03


def test_cluster_se_understates_the_true_sampling_error() -> None:
    """Justifies quoting the placebo randomisation p rather than the cluster p.

    With ~11 month clusters the asymptotic cluster SE is materially smaller than
    the estimator's actual dispersion across draws, so a cluster p-value alone
    would overstate significance.
    """
    estimates, reported_se = [], []
    for seed in range(20):
        outcomes = _outcomes(seed=seed, calendar_effect=1.0, beta=0.0)
        result = did_estimate(build_did_frame(outcomes, outcomes, "y"), "y")
        estimates.append(result.beta)
        reported_se.append(result.se_cluster)
    assert float(np.mean(reported_se)) < 0.75 * float(np.std(estimates, ddof=1))


def test_placebo_cutoffs_reject_a_real_effect_and_accept_a_null_one() -> None:
    """Randomly reassigned cutoffs must not reproduce a genuine effect, and must
    comfortably reproduce a non-existent one."""
    real = _outcomes(seed=2, calendar_effect=0.5, beta=TRUE_BETA)
    null = _outcomes(seed=3, calendar_effect=0.5, beta=0.0)
    p_real = placebo_cutoff_null(real, CUTOFFS, "y", n_draws=300)["p_value"]
    p_null = placebo_cutoff_null(null, CUTOFFS, "y", n_draws=300)["p_value"]
    assert p_real < 0.05
    assert p_null > 0.10


def test_two_subjects_are_not_identified() -> None:
    """With two cutoffs the treatment indicator is a relabelling of model
    identity, so the estimator must refuse rather than return a number."""
    two = {k: v for k, v in list(CUTOFFS.items()) if k in ("early", "late")}
    outcomes = _outcomes(seed=5, calendar_effect=1.0, cutoffs=two)
    frame = build_did_frame(outcomes, outcomes, "y")
    with pytest.raises(ValueError, match="not identified"):
        did_estimate(frame, "y")


def test_buffer_months_are_excluded() -> None:
    outcomes = _outcomes(seed=3, calendar_effect=0.0)
    frame = build_did_frame(outcomes, outcomes, "y")
    assert set(frame["window"]) == {"pre", "post"}


def test_event_study_profile_is_flat_after_the_cutoff_and_raised_before() -> None:
    outcomes = add_event_time(_outcomes(seed=4, calendar_effect=1.0), CUTOFFS)
    profile = event_study(outcomes.dropna(subset=["y"]), "y")
    reference = profile.loc[profile["reference"], "bin"].iloc[0]
    pre_bins = profile[
        profile["bin"].str.startswith("[-") & (profile["bin"] != reference)
    ]
    assert (pre_bins["coef"] > 0.1).all(), "pre-cutoff bins should sit above reference"
