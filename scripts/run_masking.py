"""Entity-masked recall rerun for one subject's pre-cutoff months.

Counterfactual perturbation (see llm_leakage/experiment/masking.py): the
pre-cutoff recall months are re-queried with tickers replaced by anonymous
labels. Collapse toward balanced accuracy 0.5 means the memorisation is
entity-keyed; survival above 0.5 bounds the market-regime component.

Network policy mirrors scripts/run_model.py and is default-deny:

* default     — offline only; any cache miss is a hard error.
* --smoke     — allow fresh API calls for the first 5 pre-cutoff months,
                report measured usage and projected cost for the remaining
                months, then exit WITHOUT writing results.
* --full-run  — allow fresh API calls for every pre-cutoff month (requires
                prior cost approval).

Output: results/masking_<key>.json with the masked window's pooled metrics,
bootstrap CIs, and the masked-vs-unmasked gap through the standard pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from llm_leakage.clients.openai_compat import OpenAICompatClient
from llm_leakage.config import Config, load_config
from llm_leakage.data.prices import load_prices
from llm_leakage.experiment.masking import (
    mask_labels,
    masked_month_result,
)
from llm_leakage.experiment.recall_test import (
    RECALL_SYSTEM_PROMPT,
    MonthResult,
    actual_monthly_returns,
    bootstrap_pooled_ci,
    build_recall_prompt,
    compare_windows,
    permutation_pvalue,
)
from llm_leakage.registry import ModelSpec, load_registry
from llm_leakage.windows import price_spans

_N_PERM = 50_000
_SMOKE_MONTHS = 5


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _client_for(
    spec: ModelSpec, cache_dir: Path, jsonl_log: Path | None
) -> OpenAICompatClient:
    info = spec.provider_info
    return OpenAICompatClient(
        cache_dir=cache_dir,
        model_name=spec.model_id,
        base_url=info.base_url,
        api_key_env=info.api_key_env,
        system_prompt=RECALL_SYSTEM_PROMPT,
        jsonl_log=jsonl_log,
    )


def _masked_prompts(cfg: Config) -> list[str]:
    labels = tuple(mask_labels(cfg.universe).values())
    return [build_recall_prompt(d.year, d.month, labels) for d in cfg.pre_cutoff_dates]


def _unmasked_pre_months(results_path: Path) -> list[MonthResult]:
    payload = json.loads(results_path.read_text())
    return [
        MonthResult(
            period=d["period"],
            window=d["window"],
            tp=d["tp"],
            tn=d["tn"],
            fp=d["fp"],
            fn=d["fn"],
            abs_err_sum=d["abs_err_sum"],
        )
        for d in payload["recall"]["per_month"]
        if d["window"] == "pre"
    ]


def _gap_as_dict(
    name: str, a: list[MonthResult], b: list[MonthResult]
) -> dict[str, Any]:
    comparison = compare_windows(name, a, b)
    _, p_one, p_two = permutation_pvalue(a, b, name, scheme="month", n_perm=_N_PERM)
    return {
        "unmasked": comparison.pre,
        "masked": comparison.post,
        "gap": comparison.gap,
        "welch_t": comparison.welch_t,
        "welch_p": comparison.welch_p,
        "boot_ci_low": comparison.boot_ci_low,
        "boot_ci_high": comparison.boot_ci_high,
        "boot_p_value": comparison.boot_p_value,
        "perm_p_one_sided": p_one,
        "perm_p_two_sided": p_two,
        "perm_n": _N_PERM,
    }


def main(argv: list[str] | None = None) -> int:
    """Re-run the recall probe with ticker identities masked (cost-gated)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--registry", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--price-cache-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full-run", action="store_true")
    args = parser.parse_args(argv)

    root = _repo_root()
    registry_path = args.registry or root / "configs" / "models.yaml"
    cache_dir = args.cache_dir or root / "notebooks" / "cache" / "responses"
    price_cache_dir = (
        args.price_cache_dir or root / "notebooks" / "data_cache" / "prices"
    )
    results_dir = args.results_dir or root / "results"

    load_dotenv(root / ".env")

    spec = load_registry(registry_path)[args.model_key]
    config_path = args.config or root / "configs" / f"{spec.key}.yaml"
    cfg = load_config(config_path)
    if cfg.model_name != spec.model_id:
        raise SystemExit(
            f"config {config_path} pins model_name={cfg.model_name!r} but the "
            f"registry entry {spec.key!r} serves {spec.model_id!r}"
        )

    jsonl_log = results_dir / "raw" / f"{spec.key}_masked.jsonl"
    client = _client_for(spec, cache_dir, jsonl_log)
    prompts = _masked_prompts(cfg)

    if args.smoke:
        for prompt in prompts[:_SMOKE_MONTHS]:
            client.generate_signal(prompt)
        fresh: list[dict[str, Any]] = []
        if jsonl_log.exists():
            wanted = {client.cache_key(p) for p in prompts[:_SMOKE_MONTHS]}
            for line in jsonl_log.read_text().splitlines():
                record = json.loads(line)
                if record["cache_key"] in wanted:
                    fresh.append(record)
        tok_in = sum(int(r["usage"]["prompt_tokens"]) for r in fresh)
        tok_out = sum(int(r["usage"]["completion_tokens"]) for r in fresh)
        n_fresh = len(fresh)
        total = len(prompts)
        projected = (
            total
            * (
                (tok_in / n_fresh) * spec.usd_per_mtok_in
                + (tok_out / n_fresh) * spec.usd_per_mtok_out
            )
            / 1_000_000
            if n_fresh
            else 0.0
        )
        print(
            f"masking smoke for {spec.key}: {n_fresh} fresh calls, "
            f"{tok_in}/{tok_out} tokens in/out; projected cost for all "
            f"{total} masked months: USD {projected:.2f}. "
            "STOP: obtain approval before --full-run."
        )
        return 0

    if not args.full_run:
        missing = [
            p
            for p in prompts
            if not (cache_dir / f"{client.cache_key(p)}.json").exists()
        ]
        if missing:
            raise SystemExit(
                f"offline mode: {len(missing)} of {len(prompts)} masked months "
                f"are not cached for {spec.key!r}. Run --smoke, get cost "
                "approval, then --full-run."
            )

    (_, _), (t2_start, t2_end) = price_spans(cfg)
    prices = load_prices(cfg.universe, t2_start, t2_end, cache_dir=price_cache_dir)
    monthly_actual = actual_monthly_returns(prices.adj_close)

    masked: list[MonthResult] = []
    for as_of in cfg.pre_cutoff_dates:
        result = masked_month_result(
            client, monthly_actual, as_of, cfg.universe, window="masked"
        )
        if result is not None:
            masked.append(result)
    if not masked:
        raise SystemExit("no masked months could be scored")

    unmasked = _unmasked_pre_months(results_dir / f"{spec.key}.json")

    ba_point, ba_lo, ba_hi = bootstrap_pooled_ci(masked, "balanced_accuracy")
    payload = {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "training_cutoff": cfg.training_cutoff.isoformat(),
        "n_masked_months": len(masked),
        "n_unmasked_pre_months": len(unmasked),
        "masked_balanced_accuracy": {
            "point": ba_point,
            "boot_ci_low": ba_lo,
            "boot_ci_high": ba_hi,
        },
        "unmasked_vs_masked": {
            "balanced_accuracy": _gap_as_dict("balanced_accuracy", unmasked, masked),
            "mcc": _gap_as_dict("mcc", unmasked, masked),
            "hit_rate": _gap_as_dict("hit_rate", unmasked, masked),
        },
        "per_month": [
            {
                "period": m.period,
                "window": m.window,
                "tp": m.tp,
                "tn": m.tn,
                "fp": m.fp,
                "fn": m.fn,
                "abs_err_sum": m.abs_err_sum,
                "n_names": m.n_names,
            }
            for m in masked
        ],
    }
    out = results_dir / f"masking_{spec.key}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"{spec.key}: masked balanced accuracy {ba_point:.4f} "
        f"[{ba_lo:.4f}, {ba_hi:.4f}] over {len(masked)} pre-cutoff months "
        f"-> {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
