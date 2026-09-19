"""Generate the paper's figures from results/panels/.

The same rule that governs the tables governs these: nothing is drawn by hand.
Every series plotted here comes from the committed response panel through the
same library functions that produce the numbers in the tables, so a figure
cannot disagree with the table beside it. ``monthly_ic`` draws Figure 2's top
panel and also the IC column of Table 1; ``template_similarity`` draws the
bottom panel and also the repetition column of Table 2.

The figures are vector PDFs sized to the acmart sigconf text block, so LaTeX
includes them at their natural size and no rescaling blurs the type.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_leakage.config import SEED
from llm_leakage.registry import load_registry
from llm_leakage.stats.collapse import estimate_cutoff, template_similarity
from llm_leakage.stats.crosssec import monthly_ic
from llm_leakage.stats.portfolio import backtest, long_short_returns

PRIMARY = "llama-3.3-70b-versatile"

# acmart sigconf: one column is 241.14pt, the full text block 504.12pt. Matching
# these exactly means \includegraphics needs no scale factor.
PT_PER_INCH = 72.27
COLUMN_WIDTH = 241.14 / PT_PER_INCH
TEXT_WIDTH = 504.12 / PT_PER_INCH

# Greys, not colours. The paper is read in print and in black and white as often
# as not, and a reader should not need the colour to tell the series apart.
INK = "#1a1a1a"
MUTED = "#8c8c8c"
PRE_FILL = "#d9d9d9"
RULE = "#4d4d4d"


def _style() -> None:
    """Match the paper: 7pt serif, hairline axes, no chartjunk."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Linux Libertine O", "Libertinus Serif", "DejaVu Serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "lines.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.01,
        }
    )


# The PDF backend stamps a creation date, so two runs of the same code over the
# same data produce different bytes and the reproduction check in `make verify`
# fails on every run. Suppressing the date makes the figures byte-identical
# across runs, which is what lets them be committed and checked like the tables.
PDF_METADATA: dict[str, str | None] = {"CreationDate": None}


def _periods_to_x(periods: pd.Series) -> NDArray[np.float64]:
    """Month index as a float axis, so the boundary lines can sit between months."""
    return np.asarray([p.ordinal for p in periods], dtype=float)


def _year_ticks(ax: Axes, periods: pd.Series) -> None:
    xs = _periods_to_x(periods)
    labels, ticks = [], []
    for p, x in zip(periods, xs, strict=True):
        if p.month == 1:
            ticks.append(x)
            labels.append(str(p.year))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


def _with_gaps(
    periods: pd.Series, values: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Place the series on a complete monthly axis, with NaN where nothing was
    queried.

    The buffer months either side of a cutoff were never sent to the model. Left
    to itself matplotlib joins the months on each side with a straight segment,
    which draws a line through six observations that do not exist. Reindexing
    onto the full range turns that segment into a visible break.
    """
    full = pd.period_range(min(periods), max(periods), freq="M")
    series = pd.Series(values, index=pd.PeriodIndex(periods)).reindex(full)
    return (
        np.asarray([p.ordinal for p in full], dtype=float),
        series.to_numpy(dtype=float),
    )


def _shade_window(ax: Axes, periods: pd.Series, windows: pd.Series) -> None:
    """Grey the in-window months, so the reader sees the split without a legend."""
    xs = _periods_to_x(periods)
    pre = np.asarray(windows == "pre")
    if pre.any():
        ax.axvspan(
            xs[pre].min() - 0.5,
            xs[pre].max() + 0.5,
            color=PRE_FILL,
            zorder=0,
            linewidth=0,
        )


def figure_boundary(panel: pd.DataFrame, cutoff: pd.Period, out: Path) -> Path:
    """Two panels sharing a time axis: the return-scored IC and the label-free
    template statistic, with the documented cutoff and the estimated boundary.

    This is the paper's central claim in one picture. The top panel needs
    realised returns and the bottom panel does not, and they break in the same
    place, a year before the vendor's date.
    """
    ic = monthly_ic(panel, scoring="xs")
    ic = ic[ic["model_key"] == PRIMARY].dropna(subset=["ic"]).reset_index(drop=True)
    tmpl = template_similarity(panel, PRIMARY).dropna(subset=["template"])
    tmpl = tmpl.reset_index(drop=True)
    est = estimate_cutoff(panel, PRIMARY, documented_cutoff=cutoff, seed=SEED)

    fig, (ax_ic, ax_t) = plt.subplots(
        2, 1, figsize=(TEXT_WIDTH, 1.62), sharex=True, height_ratios=[1, 1]
    )

    # Top: monthly cross-sectional IC.
    xs = _periods_to_x(ic["period"])
    _shade_window(ax_ic, ic["period"], ic["window"])
    ax_ic.axhline(0.0, color=MUTED, linewidth=0.5, zorder=1)
    ax_ic.bar(xs, ic["ic"], width=0.8, color=INK, zorder=2)
    ax_ic.set_ylabel("Monthly IC")
    ax_ic.set_title(
        "Cross-sectional IC of the recall probe, scored against realised returns",
        loc="left",
        pad=3,
    )

    # Bottom: template similarity, which never sees a return.
    xt, yt = _with_gaps(tmpl["period"], tmpl["template"].to_numpy(dtype=float))
    _shade_window(ax_t, tmpl["period"], tmpl["window"])
    ax_t.plot(xt, yt, color=INK, marker="o", markersize=1.8, zorder=2)
    ax_t.set_ylabel("Template\nsimilarity")
    ax_t.set_title(
        "Repetition in the model's own answers, computed without any realised return",
        loc="left",
        pad=3,
    )

    for ax in (ax_ic, ax_t):
        ax.axvline(cutoff.ordinal + 0.5, color=RULE, linestyle="--", linewidth=0.7)
        ax.axvline(
            est.estimated_cutoff.ordinal + 0.5,
            color=RULE,
            linestyle=":",
            linewidth=0.9,
        )
        ax.margins(x=0.01)

    _year_ticks(ax_t, tmpl["period"])

    top = ax_ic.get_ylim()[1]
    ax_ic.annotate(
        f"estimated boundary {est.estimated_cutoff}",
        xy=(est.estimated_cutoff.ordinal + 0.5, top),
        xytext=(-3, -1),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=6,
        color=RULE,
    )
    ax_ic.annotate(
        f"documented cutoff {cutoff}",
        xy=(cutoff.ordinal + 0.5, top),
        xytext=(3, -1),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=6,
        color=RULE,
    )

    fig.align_ylabels([ax_ic, ax_t])
    fig.tight_layout(pad=0.2, h_pad=0.9)
    fig.savefig(out, metadata=PDF_METADATA)
    plt.close(fig)
    return out


def figure_backtest(panel: pd.DataFrame, out: Path) -> Path:
    """Cumulative return of the dollar-neutral book, in window and out.

    Same construction as Table 4: rank the cross-section, centre the ranks,
    hold one month. Plotted as a cumulative sum of monthly returns because the
    book is rebalanced to constant gross exposure and not compounded.
    """
    subject = panel[panel["model_key"] == PRIMARY]
    rets = long_short_returns(subject, scoring="xs").dropna()
    windows = subject.groupby("period", observed=True)["window"].first()

    order = sorted(rets.index)
    vals = np.asarray([rets[p] for p in order], dtype=float)
    labels = [windows.get(p, "buffer") for p in order]

    # The two Sharpe ratios are annotated on the chart rather than left to the
    # caption, and they come from the same backtest() the table calls, so the
    # figure cannot print a number the table contradicts.
    sharpe = {
        w: backtest(
            rets[[p for p, lab in zip(order, labels, strict=True) if lab == w]],
            PRIMARY,
            w,
            "xs",
        ).sharpe
        for w in ("pre", "post")
    }

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.24))
    _shade_window(ax, pd.Series(order), pd.Series(labels))
    ax.axhline(0.0, color=MUTED, linewidth=0.5, zorder=1)
    xg, yg = _with_gaps(pd.Series(order), np.cumsum(vals))
    ax.plot(xg, yg, color=INK, zorder=2)
    ax.set_ylabel("Cumulative return (%)")
    _year_ticks(ax, pd.Series(order))
    ax.margins(x=0.01)

    # Name each stretch on the chart, so it reads without the caption.
    head = float(np.nanmax(yg))
    ax.set_ylim(top=head * 1.42)
    for window, text in (
        ("pre", "in window"),
        ("post", "out of window"),
    ):
        xs_w = [x for x, lab in zip(order, labels, strict=True) if lab == window]
        if not xs_w:
            continue
        mid = float(xs_w[0].ordinal + xs_w[-1].ordinal) / 2.0
        ax.annotate(
            f"{text}\nSharpe {sharpe[window]:+.2f}",
            xy=(mid, head * 1.06),
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=RULE,
            linespacing=1.15,
        )

    fig.tight_layout(pad=0.2)
    fig.savefig(out, metadata=PDF_METADATA)
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--panels", type=Path, default=Path("results/panels"))
    parser.add_argument("--registry", type=Path, default=root / "configs/models.yaml")
    parser.add_argument("--out", type=Path, default=Path("paper/generated"))
    args = parser.parse_args()

    _style()
    args.out.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(args.panels / f"{PRIMARY}.parquet")
    panel["period"] = pd.PeriodIndex(panel["period"], freq="M")
    registry = load_registry(args.registry)
    cutoff = pd.Period(registry[PRIMARY].training_cutoff, freq="M")

    written = [
        figure_boundary(panel, cutoff, args.out / "fig_boundary.pdf"),
        figure_backtest(panel, args.out / "fig_backtest.pdf"),
    ]
    names = ", ".join(p.name for p in written)
    print(f"wrote {len(written)} figure(s) to {args.out}: {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
