"""Staggered-cutoff difference-in-differences: the identification upgrade.

A single-subject pre/post contrast has an confound it cannot address. The
pre-cutoff months and the post-cutoff months are *different calendar periods*,
so "the model scores better before its cutoff" and "2022 happened to be an
easier cross-section to rank than 2025" predict exactly the same data. v1 could
only argue against this narratively, with a placebo boundary and a by-year plot.

Staggered cutoffs settle it. Because the subjects' documented cutoffs differ,
one calendar month is inside the training window of one model and outside
another's. Regressing a per-(model, month) outcome on a pre-cutoff indicator
with **month fixed effects** therefore compares models *within the same month*:

    y_{m,t} = alpha_m + gamma_t + beta * Pre_{m,t} + e_{m,t}

``gamma_t`` absorbs everything common to a calendar month — the regime, the
dispersion, how rankable the cross-section was — and ``alpha_m`` absorbs a
model being better or more verbose overall. What identifies ``beta`` is only the
stagger: within one month, the models for which that month is pre-cutoff versus
the models for which it is post-cutoff. A period effect can no longer masquerade
as leakage.

Three subjects with distinct cutoffs is the minimum, and the reason is worth
stating because two looks sufficient and is not. With exactly two subjects, any
month in which they disagree has the later-cutoff model inside its window and
the earlier-cutoff model outside it — always, by construction. On that sample
the pre-cutoff indicator is a relabelling of model identity, so it is collinear
with the model fixed effect and ``beta`` is not identified at all; least squares
will still return a number, and that number is meaningless. A third cutoff
breaks the collinearity, because the middle subject is treated in some
disagreement months and untreated in others. :func:`did_estimate` checks this
and refuses rather than reporting an unidentified coefficient.

Standard errors are clustered by month. Models observed in the same month share
one realisation of returns, so their residuals are mechanically correlated and
independent-observation SEs would be far too small.

The cluster SE is not, however, the inference to lean on. A wild cluster
bootstrap — the usual few-clusters correction — is degenerate in this design,
because the clusters are months and the regression already carries month fixed
effects: the fixed effect absorbs exactly the variation the cluster-level
weights are meant to perturb. The design supplies a better null anyway.
:func:`placebo_cutoff_null` re-runs the whole estimate with each subject
assigned a *random* cutoff, holding the responses and the returns fixed. It asks
the question the design is built on — does the pattern line up with the real
cutoffs specifically, or would any set of boundaries have produced it — and it
is the p-value to quote.

The regression runs on two outcomes. The IC outcome needs realised returns. The
template-similarity outcome does not, which makes it a difference-in-differences
on a purely behavioural quantity — leakage identified without ever scoring the
model against the market.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats as _st

from llm_leakage.config import SEED
from llm_leakage.stats.permutation import N_PERMUTATIONS, permutation_p_value


@dataclass(frozen=True)
class DiDResult:
    """Two-way fixed-effects estimate of the pre-cutoff effect."""

    outcome: str
    beta: float  # effect of being inside the training window
    se_cluster: float  # month-clustered asymptotic SE
    t_cluster: float
    p_cluster: float
    ci_low: float
    ci_high: float
    n_obs: int
    n_models: int
    n_months: int  # months that actually identify beta (subjects disagree)
    n_months_dropped: int  # months where every subject shared a label
    n_clusters: int


def build_did_frame(
    outcome_by_model_month: pd.DataFrame,
    outcome_col: str,
    identifying_only: bool = True,
) -> pd.DataFrame:
    """Assemble the (model, month) regression frame from a per-month outcome.

    Buffer months are dropped: they carry no treatment label by construction,
    and keeping them would attenuate ``beta`` toward zero with observations the
    design deliberately declines to classify.

    Months in which every subject carries the *same* label are dropped too, and
    this is not an optimisation. Once month fixed effects are in the model, the
    pre-cutoff indicator is collinear with the month dummy in any such month, so
    the month contributes nothing to identification. Leaving those rows in makes
    the design rank deficient, and the minimum-norm least-squares solution then
    spreads the treatment coefficient across the collinear dummies — which
    silently biases the estimate and, worse, biases the placebo distribution it
    is compared against. Dropping them also makes the effective sample explicit:
    ``n_months`` is then the number of months where the subjects genuinely
    disagree, which is the honest statement of how much evidence the stagger
    supplies.
    """
    frame = outcome_by_model_month.copy()
    frame = frame[frame["window"].isin(("pre", "post"))]
    frame = frame.dropna(subset=[outcome_col])
    frame["pre"] = (frame["window"] == "pre").astype(float)
    if identifying_only and not frame.empty:
        varies = frame.groupby("period")["pre"].transform("nunique") > 1
        frame = frame[varies]
    return frame.reset_index(drop=True)


def _design(frame: pd.DataFrame) -> tuple[npt.NDArray[np.float64], list[str]]:
    """Regressor matrix: intercept, pre indicator, model and month dummies.

    One level of each fixed effect is dropped to keep the design full rank; the
    intercept carries it. ``beta`` is column 1 and is what the caller reads.
    """
    model_d = pd.get_dummies(frame["model_key"], prefix="m", drop_first=True)
    month_d = pd.get_dummies(frame["period"].astype(str), prefix="t", drop_first=True)
    X = pd.concat(
        [
            pd.Series(1.0, index=frame.index, name="const"),
            frame["pre"].rename("pre"),
            model_d.astype(float),
            month_d.astype(float),
        ],
        axis=1,
    )
    return X.to_numpy(dtype=np.float64), list(X.columns)


def _ols(
    X: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    return np.asarray(np.linalg.lstsq(X, y, rcond=None)[0], dtype=np.float64)


# Above this R-squared, regressing the treatment indicator on the fixed effects
# leaves too little independent variation for the coefficient to mean anything.
_COLLINEARITY_TOLERANCE = 0.999


def _assert_identified(X: npt.NDArray[np.float64], names: list[str]) -> None:
    """Refuse to report a treatment effect the fixed effects already explain.

    Regresses the pre-cutoff indicator on every other regressor. An R-squared at
    one means the indicator is a linear combination of the model and month
    dummies — the two-subject degeneracy described in the module docstring — and
    the returned coefficient would be an artefact of how least squares resolves
    a rank-deficient system rather than an estimate of anything.
    """
    j = names.index("pre")
    others = np.delete(X, j, axis=1)
    pre = X[:, j]
    fitted = others @ np.linalg.lstsq(others, pre, rcond=None)[0]
    ss_res = float(((pre - fitted) ** 2).sum())
    ss_tot = float(((pre - pre.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    if r2 >= _COLLINEARITY_TOLERANCE:
        raise ValueError(
            "the pre-cutoff indicator is collinear with the model and month "
            f"fixed effects (R^2 = {r2:.4f}); beta is not identified. This is the "
            "expected outcome with fewer than three distinct training cutoffs — "
            "add a subject whose cutoff differs from the others."
        )


def _cluster_vcov(
    X: npt.NDArray[np.float64],
    resid: npt.NDArray[np.float64],
    clusters: npt.NDArray[np.int64],
) -> npt.NDArray[np.float64]:
    """Cluster-robust (Liang-Zeger) covariance with the usual finite-sample scale."""
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(clusters):
        idx = clusters == c
        Xc, uc = X[idx], resid[idx]
        s = Xc.T @ uc
        meat += np.outer(s, s)
    n, k = X.shape
    n_c = len(np.unique(clusters))
    scale = (n_c / max(n_c - 1, 1)) * ((n - 1) / max(n - k, 1))
    return np.asarray(scale * xtx_inv @ meat @ xtx_inv, dtype=np.float64)


def did_estimate(frame: pd.DataFrame, outcome_col: str) -> DiDResult:
    """Two-way FE regression of ``outcome_col`` on the pre-cutoff indicator."""
    X, names = _design(frame)
    y = frame[outcome_col].to_numpy(dtype=np.float64)
    clusters = pd.factorize(frame["period"].astype(str))[0].astype(np.int64)
    beta_idx = names.index("pre")

    if frame.empty:
        raise ValueError(
            "no identifying months: every month has all subjects on the same side "
            "of their cutoffs, so the staggered design has nothing to compare"
        )
    _assert_identified(X, names)

    coef = _ols(X, y)
    resid = y - X @ coef
    vcov = _cluster_vcov(X, resid, clusters)
    se = float(np.sqrt(max(vcov[beta_idx, beta_idx], 0.0)))
    beta = float(coef[beta_idx])
    t = beta / se if se > 0 else float("nan")

    n_c = len(np.unique(clusters))
    # Student-t reference with (clusters - 1) df, the conventional choice for
    # cluster-robust inference; normal-approximation p-values would be too small.
    p_cluster = (
        float(2 * _st.t.sf(abs(t), df=max(n_c - 1, 1))) if se > 0 else float("nan")
    )
    crit = float(_st.t.ppf(0.975, df=max(n_c - 1, 1)))

    return DiDResult(
        outcome=outcome_col,
        beta=beta,
        se_cluster=se,
        t_cluster=t,
        p_cluster=p_cluster,
        ci_low=beta - crit * se,
        ci_high=beta + crit * se,
        n_obs=int(len(y)),
        n_models=int(frame["model_key"].nunique()),
        n_months=int(frame["period"].nunique()),
        n_months_dropped=int(frame.attrs.get("n_months_dropped", 0)),
        n_clusters=n_c,
    )


# --- event study -------------------------------------------------------------
#
# The binary pre/post DiD above is the headline specification, but it throws
# away most of the data: once month fixed effects are in, only months where the
# subjects *disagree* about treatment carry information, and with three cutoffs
# that is a handful of months. Event time recovers the rest. Each subject is
# positioned by how many months a given calendar month sits before or after its
# own cutoff, so within one calendar month the subjects occupy different event
# times even when they agree on the binary label. The month effect is still
# absorbed; what identifies the profile is the stagger.
#
# It also answers a question the binary version cannot: leakage is not
# necessarily a step. If recall decays with distance from the cutoff — or dies
# out well *before* it, because commentary about a month is mostly written in
# the months after it — the profile shows that shape directly.

# Event-time bin edges in months relative to the cutoff (left-closed). The bin
# straddling zero is the buffer and is dropped; the first clearly-post bin is
# the reference, so every coefficient reads as "relative to just out of window".
DEFAULT_EVENT_BINS: tuple[int, ...] = (-60, -37, -25, -13, -3, 4, 16, 28, 60)
DEFAULT_REFERENCE_BIN = "[4, 16)"


def add_event_time(frame: pd.DataFrame, cutoffs: dict[str, pd.Period]) -> pd.DataFrame:
    """Attach ``event_month``: months from each subject's own cutoff, signed.

    Negative is inside the training window, positive outside it.
    """
    out = frame.copy()
    out["event_month"] = [
        int((pd.Period(p, freq="M") - cutoffs[k]).n)
        for k, p in zip(out["model_key"], out["period"], strict=False)
    ]
    return out


def event_study(
    frame: pd.DataFrame,
    outcome_col: str,
    bins: tuple[int, ...] = DEFAULT_EVENT_BINS,
    reference: str = DEFAULT_REFERENCE_BIN,
) -> pd.DataFrame:
    """Event-time profile of ``outcome_col`` with model and calendar-month FE.

    Returns one row per event-time bin with its coefficient, month-clustered SE
    and 95% interval, measured against ``reference``. The reference bin is
    omitted from the design and reported with a coefficient of exactly zero.
    """
    work = frame.dropna(subset=[outcome_col, "event_month"]).copy()
    if "window" in work.columns:
        # Buffer months carry no treatment label, exactly as in the binary
        # specification; a bin that mixed them with labelled months would be
        # uninterpretable.
        work = work[work["window"].isin(("pre", "post"))]
    labels = [f"[{a}, {b})" for a, b in pairwise(bins)]
    work["bin"] = pd.cut(
        work["event_month"], bins=list(bins), labels=labels, right=False
    ).astype(str)
    work = work[work["bin"].isin(labels)]
    if reference not in set(work["bin"]):
        raise ValueError(
            f"reference bin {reference!r} is empty; present bins are "
            f"{sorted(set(work['bin']))}"
        )

    bin_d = pd.get_dummies(work["bin"], prefix="b")
    bin_d = bin_d.drop(columns=[f"b_{reference}"])
    model_d = pd.get_dummies(work["model_key"], prefix="m", drop_first=True)
    month_d = pd.get_dummies(work["period"].astype(str), prefix="t", drop_first=True)
    X = pd.concat(
        [
            pd.Series(1.0, index=work.index, name="const"),
            bin_d.astype(float),
            model_d.astype(float),
            month_d.astype(float),
        ],
        axis=1,
    )
    names = list(X.columns)
    Xa = X.to_numpy(dtype=np.float64)
    y = work[outcome_col].to_numpy(dtype=np.float64)
    clusters = pd.factorize(work["period"].astype(str))[0].astype(np.int64)

    coef = _ols(Xa, y)
    vcov = _cluster_vcov(Xa, y - Xa @ coef, clusters)
    crit = float(_st.t.ppf(0.975, df=max(len(np.unique(clusters)) - 1, 1)))

    rows = []
    for label in labels:
        if label not in set(work["bin"]):
            continue
        n_obs = int((work["bin"] == label).sum())
        if label == reference:
            rows.append(
                {
                    "bin": label,
                    "coef": 0.0,
                    "se": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                    "n_obs": n_obs,
                    "reference": True,
                }
            )
            continue
        j = names.index(f"b_{label}")
        se = float(np.sqrt(max(vcov[j, j], 0.0)))
        rows.append(
            {
                "bin": label,
                "coef": float(coef[j]),
                "se": se,
                "ci_low": float(coef[j]) - crit * se,
                "ci_high": float(coef[j]) + crit * se,
                "n_obs": n_obs,
                "reference": False,
            }
        )
    order = {lab: i for i, lab in enumerate(labels)}
    return (
        pd.DataFrame(rows)
        .sort_values("bin", key=lambda c: c.map(order))
        .reset_index(drop=True)
    )


def placebo_cutoff_null(
    outcomes: pd.DataFrame,
    cutoffs: dict[str, pd.Period],
    outcome_col: str,
    buffer_months: int = 3,
    n_draws: int = N_PERMUTATIONS,
    seed: int = SEED,
) -> dict[str, float]:
    """Re-estimate the DiD with randomly reassigned cutoffs.

    Holding responses and returns exactly as observed, each subject is given a
    pseudo-cutoff drawn uniformly from the months that would leave it with at
    least a few months on each side. The estimate is recomputed on those fake
    boundaries. If the real estimate is unremarkable against that distribution
    then the pre/post pattern is not tied to the documented cutoffs and the
    leakage reading does not survive.

    This subsumes v1's single hand-placed placebo boundary: rather than checking
    one alternative cutoff, it checks the whole distribution of them.
    """
    rng = np.random.default_rng(seed)
    months = sorted(pd.Period(p, freq="M") for p in outcomes["period"].unique())
    lo, hi = months[0], months[-1]
    # Admissible pseudo-cutoffs must leave >= 4 labelled months either side.
    admissible = [
        m
        for m in months
        if (m - lo).n >= buffer_months + 4 and (hi - m).n >= buffer_months + 4
    ]
    if len(admissible) < 2:
        return {"p_value": float("nan"), "n_draws": 0, "beta_observed": float("nan")}

    def _beta(assignment: dict[str, pd.Period]) -> float:
        work = outcomes.copy()
        delta = np.array(
            [
                (pd.Period(p, freq="M") - assignment[k]).n
                for k, p in zip(work["model_key"], work["period"], strict=False)
            ]
        )
        work["window"] = np.where(
            delta <= -(buffer_months + 1),
            "pre",
            np.where(delta >= buffer_months + 1, "post", "buffer"),
        )
        frame = build_did_frame(work, outcome_col)
        if (
            frame.empty
            or frame["pre"].nunique() < 2
            or frame["model_key"].nunique() < 2
        ):
            return float("nan")
        X, names = _design(frame)
        coef = _ols(X, frame[outcome_col].to_numpy(dtype=np.float64))
        return float(coef[names.index("pre")])

    observed = _beta(cutoffs)
    draws = np.array(
        [
            _beta(
                {
                    k: admissible[i]
                    for k, i in zip(
                        cutoffs,
                        rng.integers(0, len(admissible), len(cutoffs)),
                        strict=False,
                    )
                }
            )
            for _ in range(n_draws)
        ]
    )
    draws = draws[np.isfinite(draws)]
    if len(draws) == 0 or not np.isfinite(observed):
        return {"p_value": float("nan"), "n_draws": 0, "beta_observed": observed}
    return {
        "beta_observed": observed,
        "placebo_mean": float(draws.mean()),
        "placebo_sd": float(draws.std(ddof=1)),
        "p_value": permutation_p_value(observed, draws),
        "n_draws": int(len(draws)),
    }
