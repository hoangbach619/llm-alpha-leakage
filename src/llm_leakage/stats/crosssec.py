"""The v2 leakage statistic: cross-sectional recall IC, pre versus post cutoff.

This replaces v1's pooled directional accuracy. The question is no longer "does
the model get more signs right inside its training window" but "does the model
*order the cross-section* better inside its training window" — because ordering
is what a market-neutral book monetises, and a pooled sign score cannot see it.

Three scorings are computed from the same responses and reported together,
because the contrast between them is the finding:

``raw``
    Spearman IC of recalled against realised monthly return. Contaminated by the
    shared market move: in a month when everything fell, a model that says
    "everything fell" scores well without ordering anything.
``xs``
    Both sides demeaned within the month. The market is gone; this is the
    dollar-neutral bet.
``2w``
    Additionally demeaned by each name's own window average, so a static
    preference for a name contributes nothing and only month-specific deviation
    survives. If the leakage is real recall rather than a lucky standing prior,
    the IC must survive here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from llm_leakage.stats.bootstrap import (
    BOOTSTRAP_BLOCK_LENGTH,
    BOOTSTRAP_N_REP,
    gap_bootstrap,
)
from llm_leakage.stats.leakage import welch_t

# Columns implementing each scoring, as attached by ``panel.add_demeaned``.
SCORINGS: dict[str, tuple[str, str]] = {
    "raw": ("recalled", "actual"),
    "xs": ("recalled_xs", "actual_xs"),
    "2w": ("recalled_2w", "actual_2w"),
}

# Below this many paired names a monthly rank correlation is noise.
_MIN_CROSS_SECTION = 5

# Months per year, for annualising a monthly information ratio.
_MONTHS_PER_YEAR = 12


@dataclass(frozen=True)
class LevelCallResult:
    """Accuracy of the model's month-level direction call, by window.

    The complement of the cross-sectional IC. Each month the model's answers
    imply an average recalled return; this records how often the sign of that
    average matches the sign of the realised cross-sectional average.

    The pair of numbers carries the decomposition the benchmark turns on. If the
    level call were memory it would decay across the cutoff like the IC does. If
    it holds up on both sides it is a standing prior about the direction of
    equity markets, and a pooled directional-accuracy score that mixes it with
    the cross-section will both dilute the leakage estimate and attribute it to
    the wrong component.
    """

    model_key: str
    accuracy_pre: float
    accuracy_post: float
    gap: float  # pre - post
    n_pre_months: int
    n_post_months: int


@dataclass(frozen=True)
class CrossSecResult:
    """Pre/post cross-sectional IC for one subject under one scoring."""

    model_key: str
    scoring: str  # "raw" | "xs" | "2w"
    ic_pre: float
    ic_post: float
    gap: float
    n_pre_months: int
    n_post_months: int
    ic_pre_t: float  # t-stat of IC_pre against zero: is there in-window "skill" at all
    ic_pre_ir_ann: float  # annualised information ratio implied by the pre-window ICs
    welch_t: float
    welch_p: float
    boot_ci_low: float
    boot_ci_high: float
    boot_p_value: float
    boot_block_length: int
    boot_n_rep: int


def monthly_ic(frame: pd.DataFrame, scoring: str = "xs") -> pd.DataFrame:
    """Per-month cross-sectional Spearman IC under one scoring.

    Returns one row per (model_key, period) with its window label, so callers
    can split, plot or regress the series without re-deriving the labels.
    """
    pred_col, actual_col = SCORINGS[scoring]

    def _ic(group: pd.DataFrame) -> float:
        paired = group[[pred_col, actual_col]].dropna()
        if len(paired) < _MIN_CROSS_SECTION:
            return float("nan")
        return float(paired[pred_col].corr(paired[actual_col], method="spearman"))

    out = (
        frame.groupby(["model_key", "period", "window"], observed=True)[
            [pred_col, actual_col]
        ]
        .apply(_ic)
        .rename("ic")
        .reset_index()
    )
    return out.sort_values(["model_key", "period"]).reset_index(drop=True)


def level_call_accuracy(frame: pd.DataFrame, model_key: str) -> LevelCallResult:
    """Month-level direction-call accuracy for one subject, by window."""
    subject = frame[frame["model_key"] == model_key]
    by_month = subject.groupby(["period", "window"], observed=True)[
        ["recalled", "actual"]
    ].mean()
    hit = np.sign(by_month["recalled"]) == np.sign(by_month["actual"])
    windows = by_month.index.get_level_values("window")

    def _acc(window: str) -> tuple[float, int]:
        mask = windows == window
        return (
            float(hit[mask].mean()) if mask.any() else float("nan"),
            int(mask.sum()),
        )

    pre, n_pre = _acc("pre")
    post, n_post = _acc("post")
    return LevelCallResult(
        model_key=model_key,
        accuracy_pre=pre,
        accuracy_post=post,
        gap=pre - post,
        n_pre_months=n_pre,
        n_post_months=n_post,
    )


def crosssec_leakage(
    frame: pd.DataFrame,
    model_key: str,
    scoring: str = "xs",
    seed: int | None = None,
    pre_label: str = "pre",
    post_label: str = "post",
    label_column: str = "window",
) -> CrossSecResult:
    """Cross-sectional IC gap for one subject, with block-bootstrap inference.

    ``label_column`` selects which labelling the contrast is taken over.
    Defaulting to ``window`` gives the documented-cutoff contrast. Passing
    ``segment`` with ``pre_label="pre_deep"`` gives the contrast against the
    behavioural boundary instead, which is the headline: pooling the whole
    pre-cutoff window mixes a genuinely recalled stretch with a later stretch
    where the model has already fallen back on a template, and the pooled
    estimate is diluted by roughly half as a result.
    """
    subject = frame[frame["model_key"] == model_key]
    ics = monthly_ic(subject, scoring=scoring)
    if label_column != "window":
        labels = subject.groupby("period", observed=True)[label_column].first()
        ics = ics.assign(**{label_column: ics["period"].map(labels)})
    pre = ics.loc[ics[label_column] == pre_label, "ic"].to_numpy(dtype=float)
    post = ics.loc[ics[label_column] == post_label, "ic"].to_numpy(dtype=float)
    pre, post = pre[np.isfinite(pre)], post[np.isfinite(post)]

    boot = (
        gap_bootstrap(pre, post)
        if seed is None
        else gap_bootstrap(pre, post, seed=seed)
    )
    t, p = welch_t(list(pre), list(post))

    # In-window information ratio: mean IC over its own dispersion is the
    # month-to-month IR a book built on this signal would have shown, and
    # sqrt(12) annualises it. Reported because "IC = 0.17" means little to a
    # reader until it is stated as the Sharpe-like number it implies.
    sd = float(pre.std(ddof=1)) if len(pre) > 1 else float("nan")
    ir = float(pre.mean() / sd) if sd and np.isfinite(sd) and sd > 0 else float("nan")

    return CrossSecResult(
        model_key=model_key,
        scoring=f"{scoring}[{pre_label} vs {post_label}]"
        if label_column != "window"
        else scoring,
        ic_pre=float(pre.mean()) if len(pre) else float("nan"),
        ic_post=float(post.mean()) if len(post) else float("nan"),
        gap=boot.gap,
        n_pre_months=int(len(pre)),
        n_post_months=int(len(post)),
        ic_pre_t=float(ir * np.sqrt(len(pre))) if np.isfinite(ir) else float("nan"),
        ic_pre_ir_ann=float(ir * np.sqrt(_MONTHS_PER_YEAR))
        if np.isfinite(ir)
        else float("nan"),
        welch_t=t,
        welch_p=p,
        boot_ci_low=boot.ci_low,
        boot_ci_high=boot.ci_high,
        boot_p_value=boot.p_value,
        boot_block_length=BOOTSTRAP_BLOCK_LENGTH,
        boot_n_rep=BOOTSTRAP_N_REP,
    )
