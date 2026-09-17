"""Generate every v2 number from the panels, offline and reproducibly.

Reads the tidy panels written by ``scripts/run_grid.py``, runs the whole
analysis and writes machine-readable artefacts under ``results/v2/``. No network
and no API key: every published figure regenerates from cached responses, which
is what lets a subject that its provider has since retired still be reported.

The order matters and is not arbitrary. The label-free collapse detector runs
*first* and locates each subject's behavioural boundary from its responses
alone. Only then are segments assigned and the return-scored statistics
computed. Doing it this way means the segmentation cannot have been chosen to
flatter the IC contrast it is later used to explain — the detector never sees a
realised return.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_leakage.experiment.ablations import (
    counterfactual_date,
    counterfactual_sharpe,
)
from llm_leakage.experiment.did import (
    add_event_time,
    build_did_frame,
    did_estimate,
    event_study,
)
from llm_leakage.grid import load_grid
from llm_leakage.panel import add_demeaned
from llm_leakage.registry import load_registry
from llm_leakage.stats.collapse import (
    assign_segments,
    collapse_statistics,
    estimate_cutoff,
    repetition_by_segment,
    template_similarity,
)
from llm_leakage.stats.crosssec import (
    crosssec_leakage,
    level_call_accuracy,
    monthly_ic,
)
from llm_leakage.stats.portfolio import leakage_backtest
from llm_leakage.stats.refusal import refusal_frame, refusal_statistics

# A behavioural boundary is only used to segment a window when the changepoint
# search clears this level; otherwise the window stays whole.
SEGMENT_ALPHA = 0.05


def _jsonable(obj: object) -> object:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, pd.Period):
        return str(obj)
    if isinstance(obj, pd.DataFrame):
        return json.loads(
            obj.assign(
                **{
                    c: obj[c].astype(str)
                    for c in obj.columns
                    if obj[c].dtype == "period[M]"
                }
            ).to_json(orient="records")
        )
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    return obj


def _load_panel(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame["period"] = frame["period"].apply(lambda s: pd.Period(str(s), freq="M"))
    return frame


def main(argv: list[str] | None = None) -> int:
    """Regenerate every v2 artefact from the committed panels, offline."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, default=root / "results/panels")
    parser.add_argument("--grid", type=Path, default=root / "configs/grid.yaml")
    parser.add_argument("--registry", type=Path, default=root / "configs/models.yaml")
    parser.add_argument("--out-dir", type=Path, default=root / "results/v2")
    args = parser.parse_args(argv)

    grid = load_grid(args.grid)
    registry = load_registry(args.registry)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    panels = sorted(args.panels.glob("*.parquet"))
    if not panels:
        raise SystemExit(f"no panels in {args.panels}; run scripts/run_grid.py first")

    per_model: dict[str, dict[str, object]] = {}
    segmented: list[pd.DataFrame] = []
    refusals: list[pd.DataFrame] = []

    for path in panels:
        key = path.stem
        spec = registry[key]
        panel = _load_panel(path)
        documented = pd.Period(spec.training_cutoff, freq="M")

        # Refusals first: they cover every grid month, answered or not, so a
        # subject that declines its whole post-cutoff window still reports here.
        refusal_path = path.with_suffix(".refusals.json")
        refused = (
            [
                pd.Period(m, freq="M")
                for m in json.loads(refusal_path.read_text())["refused_months"]
            ]
            if refusal_path.exists()
            else []
        )
        refusal = refusal_frame(
            sorted(panel["period"].unique()), refused, grid, spec.training_cutoff, key
        )
        refusals.append(refusal)
        refusal_stats = refusal_statistics(refusal, key)

        # 1. Label-free detector, run before anything touches a realised return.
        collapse = collapse_statistics(panel, key)
        try:
            cutoff_est = estimate_cutoff(panel, key, documented_cutoff=documented)
        except ValueError:  # too few months for a changepoint search
            cutoff_est = None

        # Segment only on a changepoint the permutation calibration actually
        # supports. Splitting on an insignificant one would carve a window into
        # stretches that differ by nothing, and the per-segment ICs would then
        # be read as "recall here, template there" when the detector never found
        # a regime change at all.
        boundary = (
            cutoff_est.estimated_cutoff + 1
            if cutoff_est is not None and cutoff_est.p_value < SEGMENT_ALPHA
            else None
        )

        # 2. Segment on the located boundary, then recompute the demeaning so
        #    name effects are removed within homogeneous stretches.
        panel = add_demeaned(
            assign_segments(panel, key, boundary) if boundary is not None else panel
        )
        segmented.append(panel)

        # 3. Return-scored statistics.
        ic_by_scoring = {
            s: crosssec_leakage(panel, key, scoring=s) for s in ("xs", "2w")
        }
        # The headline contrast: the stretch the detector says was genuinely
        # recalled, against the genuine out-of-sample window.
        if boundary is not None and (panel["segment"] == "pre_deep").any():
            for scoring in ("xs", "2w"):
                ic_by_scoring[f"{scoring}_deep"] = crosssec_leakage(
                    panel,
                    key,
                    scoring=scoring,
                    pre_label="pre_deep",
                    post_label="post",
                    label_column="segment",
                )
        # Segment table across every scoring, so the claim that a segment is
        # recall rather than a standing tilt can be checked against the same
        # three columns the methodology quotes. The window-level column is the
        # estimator that gets this wrong, kept so the contrast is visible.
        segment_of = panel.groupby("period", observed=True)["segment"].first()
        window_level = add_demeaned(panel.assign(segment=panel["window"]))
        by_segment: pd.DataFrame | None = None
        for label, source, scoring in (
            ("ic_xs", panel, "xs"),
            ("ic_2w", panel, "2w"),
            ("ic_2w_window_level", window_level, "2w"),
        ):
            column = (
                monthly_ic(source, scoring)
                .assign(segment=lambda d, m=segment_of: d["period"].map(m))
                .groupby("segment")["ic"]
                .agg(["mean", "size"])
                .rename(columns={"mean": label, "size": "n_months"})
                .reset_index()
            )
            by_segment = (
                column
                if by_segment is None
                else by_segment.merge(column, on=["segment", "n_months"], how="outer")
            )
        assert by_segment is not None  # the loop above always runs at least once
        by_segment = by_segment.merge(
            repetition_by_segment(panel, key)[["segment", "repetition"]],
            on="segment",
            how="left",
        )

        backtests = {s: leakage_backtest(panel, key, scoring=s) for s in ("raw", "2w")}

        def _has(window: str, frame: pd.DataFrame = panel) -> bool:
            """Whether this subject has enough months in ``window`` to resample.

            ``frame`` is bound at definition time rather than captured from the
            enclosing loop, so the helper cannot silently read a later subject's
            panel if the call site ever moves.
            """
            return bool(
                (frame["window"] == window).any()
                and frame.loc[frame["window"] == window, "period"].nunique() >= 3
            )

        ablation = {
            w: counterfactual_date(panel, key, window=w, scoring="xs")
            for w in ("pre", "post")
            if _has(w)
        }
        sharpe_null = {
            w: counterfactual_sharpe(panel, key, window=w, scoring="raw")
            for w in ("pre", "post")
            if _has(w)
        }

        payload = _jsonable(
            {
                "model_key": key,
                "model_id": spec.model_id,
                "provider": spec.provider,
                "available": spec.available,
                "documented_cutoff": str(documented),
                "cutoff_source": spec.cutoff_source,
                "collapse": collapse,
                "refusal": refusal_stats,
                "level_call": level_call_accuracy(panel, key),
                # The segment labels the analysis used, so the segment table is
                # reproducible from committed data without re-deriving the
                # changepoint. The panel parquet stores the unrefined labels.
                "segments": {
                    str(period): str(segment)
                    for period, segment in segment_of.sort_index().items()
                },
                "cutoff_estimate": cutoff_est,
                "behavioural_boundary": boundary,
                "segmented": boundary is not None,
                "ic": ic_by_scoring,
                "ic_by_segment": by_segment,
                "backtest": backtests,
                "counterfactual_date": ablation,
                "counterfactual_sharpe": sharpe_null,
            }
        )
        assert isinstance(payload, dict)
        per_model[key] = payload
        (args.out_dir / f"{key}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        print(f"wrote {(args.out_dir / f'{key}.json').relative_to(root)}")

    # 4. Cross-model designs, which need at least two distinct cutoffs.
    combined = pd.concat(segmented, ignore_index=True)
    cutoffs = {
        k: pd.Period(registry[k].training_cutoff, freq="M")
        for k in combined["model_key"].unique()
    }
    did_payload: dict[str, object] = {
        "subjects": _jsonable(cutoffs),
        "n_distinct_cutoffs": len(set(cutoffs.values())),
    }

    if len(set(cutoffs.values())) >= 2:
        ic = monthly_ic(combined, "2w").rename(columns={"ic": "ic_2w"})
        tmpl = pd.concat(
            [template_similarity(combined, k) for k in cutoffs], ignore_index=True
        )
        outcomes = ic.merge(
            tmpl[["model_key", "period", "template"]],
            on=["model_key", "period"],
            how="outer",
        )
        outcomes["window"] = outcomes["window"].fillna(
            outcomes.apply(
                lambda r: combined.loc[
                    (combined.model_key == r.model_key) & (combined.period == r.period),
                    "window",
                ].iloc[0]
                if (
                    (combined.model_key == r.model_key) & (combined.period == r.period)
                ).any()
                else "buffer",
                axis=1,
            )
        )
        outcomes = add_event_time(outcomes, cutoffs)

        refusal_all = pd.concat(refusals, ignore_index=True)
        outcomes = outcomes.merge(
            refusal_all, on=["model_key", "period", "window"], how="outer"
        )
        outcomes = add_event_time(outcomes.dropna(subset=["window"]), cutoffs)

        for outcome in ("ic_2w", "template", "refused"):
            frame = build_did_frame(outcomes, outcome)
            try:
                did_payload[outcome] = _jsonable(did_estimate(frame, outcome))
                did_payload[f"{outcome}_event_study"] = _jsonable(
                    event_study(add_event_time(frame, cutoffs), outcome)
                )
            except ValueError as exc:
                # Under-identification is a reportable state, not a crash: the
                # design is registered and the data do not yet support it.
                did_payload[outcome] = {
                    "identified": False,
                    "reason": str(exc),
                    "n_identifying_months": int(frame["period"].nunique()),
                }

    (args.out_dir / "did.json").write_text(
        json.dumps(_jsonable(did_payload), indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {(args.out_dir / 'did.json').relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
