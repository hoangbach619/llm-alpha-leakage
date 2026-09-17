"""Run one subject's recall probe across the whole pre-registered grid.

v1's runner queried each model on its own hand-written pre/post date lists. This
one queries every subject on the *same* months (configs/grid.yaml), including
the buffer months either side of the cutoff, because the label-free collapse
detector has to read straight through the boundary to locate it.

Cost discipline is unchanged from v1: nothing is sent without an explicit
``--full-run``, a ``--smoke`` mode proves the wiring on a handful of months
first, and every response is cached by (model, prompt, system prompt) so a rerun
is free. The script reports exactly how many uncached calls a run would make
before it makes any of them.

Output is a tidy panel parquet under ``results/panels/<model-key>.parquet``,
which is the single input to every v2 statistic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_leakage.clients.base import LLMClient
from llm_leakage.clients.offline import OfflineClient
from llm_leakage.clients.openai_compat import OpenAICompatClient
from llm_leakage.data.prices import load_prices
from llm_leakage.experiment.recall_test import (
    RECALL_SYSTEM_PROMPT,
    build_recall_prompt,
)
from llm_leakage.grid import load_grid
from llm_leakage.panel import build_panel, coverage
from llm_leakage.registry import load_registry


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    """Run one subject across the grid, or rebuild its panel from cache."""
    root = _repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--grid", type=Path, default=root / "configs/grid.yaml")
    parser.add_argument("--registry", type=Path, default=root / "configs/models.yaml")
    parser.add_argument(
        "--cache-dir", type=Path, default=root / "notebooks/cache/responses"
    )
    parser.add_argument(
        "--price-cache-dir", type=Path, default=root / "notebooks/data_cache/prices"
    )
    parser.add_argument("--out-dir", type=Path, default=root / "results/panels")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", type=int, metavar="N", help="query only N months")
    mode.add_argument("--full-run", action="store_true", help="query every grid month")
    mode.add_argument(
        "--offline", action="store_true", help="build from cache only; never call out"
    )
    parser.add_argument(
        "--months",
        metavar="FIRST:LAST",
        default=None,
        help=(
            "restrict the run to a month range, e.g. 2024-06:2025-12. Provider "
            "free tiers cap daily requests, so a subject may have to be filled in "
            "over several sessions, prioritising the months around its own cutoff."
        ),
    )
    args = parser.parse_args(argv)

    load_dotenv(root / ".env")
    grid = load_grid(args.grid)
    spec = load_registry(args.registry)[args.model_key]

    probe = OfflineClient(spec.model_id, args.cache_dir, RECALL_SYSTEM_PROMPT)
    months = list(grid.months)
    if args.months:
        first, last = (pd.Period(x, freq="M") for x in args.months.split(":"))
        months = [m for m in months if first <= m <= last]
    missing = [
        m
        for m in months
        if not probe.has(build_recall_prompt(m.year, m.month, grid.universe))
    ]
    print(
        f"{args.model_key}: {len(months)} grid months, "
        f"{len(months) - len(missing)} cached, {len(missing)} uncached"
    )

    client: LLMClient
    if args.offline:
        client, wanted = probe, [m for m in months if m not in set(missing)]
    else:
        if args.smoke:
            wanted = [m for m in months if m in set(missing)][: args.smoke] or months[
                : args.smoke
            ]
            print(
                f"SMOKE: querying {len(wanted)} month(s) -> {[str(m) for m in wanted]}"
            )
        else:
            wanted = months
            print(f"FULL RUN: will make {len(missing)} uncached call(s)")
        info = spec.provider_info
        client = OpenAICompatClient(
            cache_dir=args.cache_dir,
            model_name=spec.model_id,
            base_url=info.base_url,
            api_key_env=info.api_key_env,
            system_prompt=RECALL_SYSTEM_PROMPT,
        )

    prices = load_prices(
        tickers=grid.universe,
        start=(grid.first_month.to_timestamp() - pd.offsets.MonthBegin(2)).date(),
        end=(grid.last_month.to_timestamp(how="end") + pd.offsets.MonthEnd(1)).date(),
        cache_dir=args.price_cache_dir,
    )
    panel = build_panel(
        client,
        grid,
        spec.training_cutoff,
        args.model_key,
        prices.adj_close,
        months=wanted,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.model_key}.parquet"
    if args.smoke:
        print(panel.head(10).to_string(index=False))
        print(f"SMOKE OK — {panel['period'].nunique()} month(s) parsed, not written")
        return 0
    panel.assign(period=panel["period"].astype(str)).to_parquet(out, index=False)

    # Parquet does not carry DataFrame.attrs, so refusals — which are a finding,
    # not a failure — are written beside the panel rather than lost on save.
    refused = panel.attrs.get("refused_months", [])
    (out.with_suffix(".refusals.json")).write_text(
        json.dumps(
            {
                "model_key": args.model_key,
                "n_refused": len(refused),
                "refused_months": refused,
                "refused_windows": panel.attrs.get("refused_windows", []),
            },
            indent=2,
        )
        + "\n"
    )
    print(coverage(panel).to_string(index=False))
    if refused:
        print(f"refusals: {len(refused)} month(s) -> {refused}")
    print(f"wrote {out.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
