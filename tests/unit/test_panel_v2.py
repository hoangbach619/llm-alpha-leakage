"""Demeaning is where an analysis error would silently invert a conclusion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from llm_leakage.panel import add_demeaned


def _frame(rows: list[tuple[str, str, str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_key": "m",
                "period": pd.Period(p, freq="M"),
                "ticker": t,
                "window": w,
                "segment": w,
                "recalled": r,
                "actual": a,
            }
            for p, t, w, r, a in rows
        ]
    )


def test_month_demeaning_removes_the_common_move() -> None:
    """A month where every name is shifted by the same amount must demean to
    the same cross-section as one without the shift."""
    flat = _frame(
        [("2022-01", "A", "pre", 1.0, 1.0), ("2022-01", "B", "pre", 3.0, 5.0)]
    )
    shifted = _frame(
        [("2022-01", "A", "pre", 11.0, 21.0), ("2022-01", "B", "pre", 13.0, 25.0)]
    )
    np.testing.assert_allclose(
        add_demeaned(flat)["recalled_xs"].to_numpy(),
        add_demeaned(shifted)["recalled_xs"].to_numpy(),
    )
    assert add_demeaned(flat)["recalled_xs"].sum() == 0.0


def test_name_demeaning_zeroes_a_perfectly_constant_template() -> None:
    """A model that returns an identical ranking every month carries no
    month-specific information, so the 2w residual must vanish."""
    rows = [
        (p, t, "pre", r, a)
        for p, a_off in (("2022-01", 0.0), ("2022-02", 7.0), ("2022-03", -3.0))
        for t, r, a in (
            ("A", 1.0, 1.0 + a_off),
            ("B", 2.0, 2.0 + a_off),
            ("C", 3.0, 0.5 + a_off),
        )
    ]
    out = add_demeaned(_frame(rows))
    assert np.allclose(out["recalled_2w"].to_numpy(), 0.0, atol=1e-12)


def test_segment_grouping_changes_the_name_effect() -> None:
    """The window-level and segment-level estimators must actually differ when
    behaviour is not homogeneous across the window — this is the failure mode
    that makes a standing tilt look like month-specific recall."""
    rows = []
    rng = np.random.default_rng(0)
    for p in ["2022-01", "2022-02", "2022-03"]:  # erratic stretch
        for t in "ABC":
            rows.append((p, t, "pre", float(rng.normal()), float(rng.normal())))
    for p in ["2023-01", "2023-02", "2023-03"]:  # constant template stretch
        for t, r in (("A", 1.0), ("B", 2.0), ("C", 3.0)):
            rows.append((p, t, "pre", r, float(rng.normal())))

    frame = _frame(rows)
    by_window = add_demeaned(frame)
    frame_seg = frame.copy()
    frame_seg["segment"] = np.where(
        frame_seg["period"] < pd.Period("2023-01", freq="M"), "pre_deep", "pre_late"
    )
    by_segment = add_demeaned(frame_seg)

    late = frame["period"] >= pd.Period("2023-01", freq="M")
    # Within its own segment the template is constant, so it demeans to zero.
    assert np.allclose(by_segment.loc[late.to_numpy(), "recalled_2w"], 0.0, atol=1e-12)
    # Pooled over the whole window it does not — the residual survives.
    assert np.abs(by_window.loc[late.to_numpy(), "recalled_2w"]).max() > 1e-6
