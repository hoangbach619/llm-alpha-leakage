"""Moving-block bootstrap shared by every v2 gap statistic.

Monthly series of this kind are serially dependent: a market regime persists for
several months, so consecutive ICs and consecutive portfolio returns are not
independent draws. An iid bootstrap (or a naive two-sample t) therefore
understates the standard error and overstates significance. Resampling
*contiguous blocks* preserves short-range dependence inside each block.

Block length is ~n**(1/3), the standard rate for a moving-block bootstrap on a
series of this length; with n between 12 and 55 months that is 3. Kept explicit
and reported in every artefact so the choice is auditable rather than buried.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from llm_leakage.config import SEED

BOOTSTRAP_N_REP = 10_000
BOOTSTRAP_BLOCK_LENGTH = 3

Float = npt.NDArray[np.float64]


@dataclass(frozen=True)
class GapBootstrap:
    """Bootstrap inference on ``pre - post`` for one metric."""

    gap: float
    ci_low: float
    ci_high: float
    p_value: float  # two-sided, for gap == 0
    n_rep: int
    block_length: int


def _block_means(
    x: Float, n_rep: int, block_length: int, rng: np.random.Generator
) -> Float:
    """``n_rep`` bootstrap means of ``x``, resampling contiguous wrapped blocks."""
    n = len(x)
    if n == 0:
        return np.full(n_rep, np.nan)
    block = min(block_length, n)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_rep, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_rep, -1) % n
    return np.asarray(x[idx][:, :n].mean(axis=1), dtype=np.float64)


def gap_bootstrap(
    pre: Float,
    post: Float,
    n_rep: int = BOOTSTRAP_N_REP,
    block_length: int = BOOTSTRAP_BLOCK_LENGTH,
    seed: int = SEED,
) -> GapBootstrap:
    """Two-sided block-bootstrap CI and p-value for ``mean(pre) - mean(post)``.

    The p-value is the usual bootstrap inversion: the two-sided tail mass of the
    resampled gap distribution on the side of zero, doubled and clipped into
    (0, 1]. It is never reported as exactly zero — with 10,000 replicates the
    resolution floor is 1/n_rep, and claiming p = 0 from a finite bootstrap
    would overstate what the resampling can show.
    """
    pre = np.asarray(pre, dtype=np.float64)
    post = np.asarray(post, dtype=np.float64)
    pre, post = pre[np.isfinite(pre)], post[np.isfinite(post)]

    # An empty window has no gap to test. Returning NaN rather than resampling
    # an empty array matters: a subject that declines its entire post-cutoff
    # window would otherwise be handed a p-value computed from nothing, and a
    # spurious p = 1/n_rep is exactly the kind of number that survives into a
    # results table unnoticed.
    if len(pre) == 0 or len(post) == 0:
        return GapBootstrap(
            gap=float("nan"),
            ci_low=float("nan"),
            ci_high=float("nan"),
            p_value=float("nan"),
            n_rep=0,
            block_length=block_length,
        )

    rng = np.random.default_rng(seed)

    draws = _block_means(pre, n_rep, block_length, rng) - _block_means(
        post, n_rep, block_length, rng
    )
    gap = float(pre.mean() - post.mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    tail = min(float((draws <= 0).mean()), float((draws >= 0).mean()))
    return GapBootstrap(
        gap=gap,
        ci_low=float(lo),
        ci_high=float(hi),
        p_value=float(min(1.0, max(2.0 * tail, 1.0 / n_rep))),
        n_rep=n_rep,
        block_length=block_length,
    )
