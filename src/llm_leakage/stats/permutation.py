"""Permutation counts and the p-value estimator shared by every randomisation test.

Two decisions live here so that they are made once rather than per call site.

**The replicate count is a constant, not a command-line flag.** An earlier version
exposed it as ``--permutations`` with a default of 2000, and the committed
artefacts were produced at 1000. A reader running the pipeline as documented then
got different numbers from the ones published, which is a reproducibility defect
even though every value involved sat within Monte Carlo error of the others. The
count is fixed at 10,000, matching the bootstrap replicate count, which puts the
Monte Carlo standard error at 0.0006 for a p near 0.004 and 0.0017 for a p near
0.03. That is below the third decimal place, which is the precision reported.

**The estimator adds one to both numerator and denominator.** The naive
proportion ``#{permuted >= observed} / N`` can return exactly zero, which asserts
that no permutation of the data could match the observed statistic. No finite
resampling scheme can support that claim. Clamping it at ``1/N`` afterwards, as
this code previously did, produces a value that looks like a point estimate but
is really a floor, and the changepoint test reported 0.010 on 100 permutations
for exactly that reason. The add-one estimator of Phipson and Smyth (2010),

$$\\hat{p} = \\frac{1 + \\#\\{b : T_b \\geq T_{\\text{obs}}\\}}{1 + N},$$

is the exact unbiased choice under the permutation null: it is never zero, it
needs no clamping, and it is valid in the sense that it controls the type I error
rate at any nominal level.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

# Replicate count for every permutation test in the package. Fixed, not
# configurable: see the module docstring.
N_PERMUTATIONS: int = 10_000


def permutation_p_value(
    observed: float, draws: npt.NDArray[np.float64], upper_tail: bool = True
) -> float:
    """Add-one permutation p-value for ``observed`` against ``draws``.

    ``upper_tail`` tests whether the observed statistic is unusually *large*,
    which is the direction every test in this package takes: a leakage statistic,
    a Sharpe ratio and a changepoint statistic are all evidence when high.
    Non-finite draws are dropped before counting, so a replicate that could not
    be evaluated neither inflates nor deflates the result.
    """
    finite = np.asarray(draws, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0 or not np.isfinite(observed):
        return float("nan")
    at_least_as_extreme = (
        int((finite >= observed).sum())
        if upper_tail
        else int((finite <= observed).sum())
    )
    return float((1 + at_least_as_extreme) / (1 + len(finite)))
