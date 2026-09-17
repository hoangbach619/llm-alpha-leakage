"""Run the registered leakage protocol for one subject; write results JSON.

The subject is named by its registry key (configs/models.yaml) and its locked
window config (configs/<key>.yaml). Both tests — the cross-sectional IC probe
and the direct recall probe — run through the shared disk cache, so a fully
cached subject (the registered Llama run) regenerates its results offline,
byte-for-byte, with no API call and no key.

Network policy is explicit and default-deny:

* default            — offline only; any cache miss is a hard error.
* --smoke            — allow fresh API calls for the first 5 pre + 5 post
                       dates of each task (20 requests); afterwards report the
                       measured token usage and the projected full-run cost,
                       then exit WITHOUT writing results. The full run must be
                       separately approved.
* --full-run         — allow fresh API calls for every registered date.

Every fresh response is appended to results/raw/<key>.jsonl (prompt, verbatim
response, token usage) and cached to disk, so runs are idempotent and
resumable: a rerun skips every already-answered sample.

Output: results/<key>.json — machine-readable, deterministic (no timestamps),
containing every number the paper tables consume. Nothing downstream hand-types
a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from llm_leakage.clients.base import DEFAULT_SYSTEM_PROMPT, LLMClient
from llm_leakage.clients.openai_compat import OpenAICompatClient
from llm_leakage.config import Config, load_config
from llm_leakage.data.prices import load_prices
from llm_leakage.experiment.core_test import run_leakage_test
from llm_leakage.experiment.recall_test import (
    RECALL_SYSTEM_PROMPT,
    GapInference,
    MonthResult,
    build_recall_prompt,
    compare_windows,
    metric_by_bucket,
    permutation_pvalue,
    run_recall_test,
)
from llm_leakage.experiment.signals import build_prompt
from llm_leakage.registry import ModelSpec, load_registry
from llm_leakage.stats.leakage import LeakageResult
from llm_leakage.windows import price_spans

# The methodology's permutation null uses fifty thousand draws (the library
# default of 10,000 gives a visibly coarser p); pinned here so a regenerated
# results file reproduces the registered figures exactly.
_N_PERM = 50_000

_SMOKE_PER_WINDOW = 5  # 5 pre + 5 post dates x 2 tasks = 20 smoke requests

_DIRECTIONAL_METRICS = ("balanced_accuracy", "mcc", "hit_rate")


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _client_for(
    spec: ModelSpec, cache_dir: Path, system_prompt: str, jsonl_log: Path | None
) -> OpenAICompatClient:
    info = spec.provider_info
    return OpenAICompatClient(
        cache_dir=cache_dir,
        model_name=spec.model_id,
        base_url=info.base_url,
        api_key_env=info.api_key_env,
        system_prompt=system_prompt,
        jsonl_log=jsonl_log,
    )


def _all_prompts(cfg: Config) -> dict[str, list[tuple[str, str]]]:
    """Every (system_prompt, user_prompt) pair the full protocol sends."""
    ic = [
        (
            DEFAULT_SYSTEM_PROMPT,
            build_prompt(d, list(cfg.universe), cfg.forward_horizon_days),
        )
        for d in cfg.all_dates
    ]
    recall = [
        (RECALL_SYSTEM_PROMPT, build_recall_prompt(d.year, d.month, cfg.universe))
        for d in cfg.all_dates
    ]
    return {"ic": ic, "recall": recall}


def _missing_cache_keys(
    client_by_system: dict[str, LLMClient], cfg: Config, cache_dir: Path
) -> list[str]:
    """Cache keys the full protocol needs but the disk cache lacks."""
    missing: list[str] = []
    for prompts in _all_prompts(cfg).values():
        for system, prompt in prompts:
            key = client_by_system[system].cache_key(prompt)
            if not (cache_dir / f"{key}.json").exists():
                missing.append(key)
    return missing


def _gap_as_dict(g: GapInference) -> dict[str, float]:
    return {
        "pre": g.pre,
        "post": g.post,
        "gap": g.gap,
        "welch_t": g.welch_t,
        "welch_p": g.welch_p,
        "boot_ci_low": g.boot_ci_low,
        "boot_ci_high": g.boot_ci_high,
        "boot_p_value": g.boot_p_value,
    }


def _ic_as_dict(r: LeakageResult) -> dict[str, float | int]:
    return {
        "ic_pre": r.ic_pre,
        "ic_post": r.ic_post,
        "gap": r.gap,
        "welch_t": r.welch_t,
        "welch_p": r.p_value,
        "n_pre": r.n_pre,
        "n_post": r.n_post,
        "boot_ci_low": r.boot_ci_low,
        "boot_ci_high": r.boot_ci_high,
        "boot_p_value": r.boot_p_value,
        "boot_block_length": r.boot_block_length,
        "boot_n_rep": r.boot_n_rep,
    }


def _perm_as_dict(
    pre: list[MonthResult], post: list[MonthResult], name: str, scheme: str
) -> dict[str, float | int | str]:
    observed, p_one, p_two = permutation_pvalue(
        pre, post, name, scheme=scheme, n_perm=_N_PERM
    )
    return {
        "metric": name,
        "scheme": scheme,
        "n_perm": _N_PERM,
        "observed_gap": observed,
        "p_one_sided": p_one,
        "p_two_sided": p_two,
    }


def _month_as_dict(m: MonthResult) -> dict[str, Any]:
    return {
        "period": m.period,
        "window": m.window,
        "tp": m.tp,
        "tn": m.tn,
        "fp": m.fp,
        "fn": m.fn,
        "abs_err_sum": m.abs_err_sum,
        "n_names": m.n_names,
    }


def _run_full(
    spec: ModelSpec,
    cfg: Config,
    cache_dir: Path,
    price_cache_dir: Path,
    jsonl_log: Path | None,
) -> dict[str, Any]:
    (t1_start, t1_end), (t2_start, t2_end) = price_spans(cfg)

    ic_client = _client_for(spec, cache_dir, DEFAULT_SYSTEM_PROMPT, jsonl_log)
    recall_client = _client_for(spec, cache_dir, RECALL_SYSTEM_PROMPT, jsonl_log)

    ic_prices = load_prices(cfg.universe, t1_start, t1_end, cache_dir=price_cache_dir)
    ic_result, _per_date = run_leakage_test(ic_client, cfg, ic_prices)

    recall_prices = load_prices(
        cfg.universe, t2_start, t2_end, cache_dir=price_cache_dir
    )
    recall_result, per_month = run_recall_test(recall_client, cfg, recall_prices)

    pre = [m for m in per_month if m.window == "pre"]
    post = [m for m in per_month if m.window == "post"]
    split = len(post) // 2

    by_year = metric_by_bucket(per_month, "balanced_accuracy", by="year")

    placebo_first, placebo_second = post[:split], post[split:]
    placebo_gap = compare_windows("balanced_accuracy", placebo_first, placebo_second)

    return {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "provider": spec.provider,
        "parameters_b": spec.parameters_b,
        "licence": spec.licence,
        "training_cutoff": cfg.training_cutoff.isoformat(),
        "cutoff_source": spec.cutoff_source,
        "buffer_days": cfg.buffer_days,
        "seed": cfg.seed,
        "universe_size": len(cfg.universe),
        "windows": {
            "pre": [d.isoformat() for d in cfg.pre_cutoff_dates],
            "post": [d.isoformat() for d in cfg.post_cutoff_dates],
        },
        "ic": {
            **_ic_as_dict(ic_result),
            "panel_trading_days": int(len(ic_prices.adj_close)),
        },
        "recall": {
            "n_pre_months": recall_result.n_pre,
            "n_post_months": recall_result.n_post,
            "base_rate_pre": recall_result.base_rate_pre,
            "base_rate_post": recall_result.base_rate_post,
            "boot_block_length": recall_result.boot_block_length,
            "boot_n_rep": recall_result.boot_n_rep,
            "panel_trading_days": int(len(recall_prices.adj_close)),
            "metrics": {
                "balanced_accuracy": _gap_as_dict(recall_result.balanced_accuracy),
                "mcc": _gap_as_dict(recall_result.mcc),
                "hit_rate": _gap_as_dict(recall_result.hit_rate),
                "abs_error": _gap_as_dict(recall_result.abs_error),
            },
            "permutation": {
                name: _perm_as_dict(pre, post, name, "month")
                for name in _DIRECTIONAL_METRICS
            },
            "permutation_free": {
                "balanced_accuracy": _perm_as_dict(
                    pre, post, "balanced_accuracy", "free"
                )
            },
            "by_year": by_year.to_dict(orient="records"),
            "placebo_post_split": {
                "first_half_months": len(placebo_first),
                "second_half_months": len(placebo_second),
                "balanced_accuracy": _gap_as_dict(placebo_gap),
                "permutation": _perm_as_dict(
                    placebo_first, placebo_second, "balanced_accuracy", "month"
                ),
            },
            "per_month": [_month_as_dict(m) for m in per_month],
        },
    }


def _run_smoke(
    spec: ModelSpec, cfg: Config, cache_dir: Path, jsonl_log: Path
) -> dict[str, Any]:
    """Send the first 5 pre + 5 post prompts of each task; project full cost."""
    dates = list(cfg.pre_cutoff_dates[:_SMOKE_PER_WINDOW]) + list(
        cfg.post_cutoff_dates[:_SMOKE_PER_WINDOW]
    )
    ic_client = _client_for(spec, cache_dir, DEFAULT_SYSTEM_PROMPT, jsonl_log)
    recall_client = _client_for(spec, cache_dir, RECALL_SYSTEM_PROMPT, jsonl_log)

    smoke_keys: list[str] = []
    for d in dates:
        ic_prompt = build_prompt(d, list(cfg.universe), cfg.forward_horizon_days)
        ic_client.generate_signal(ic_prompt)
        smoke_keys.append(ic_client.cache_key(ic_prompt))
        recall_prompt = build_recall_prompt(d.year, d.month, cfg.universe)
        recall_client.generate_signal(recall_prompt)
        smoke_keys.append(recall_client.cache_key(recall_prompt))

    # Usage lives in the JSONL audit log; only fresh (billed) calls appear.
    fresh: list[dict[str, Any]] = []
    if jsonl_log.exists():
        wanted = set(smoke_keys)
        for line in jsonl_log.read_text().splitlines():
            record = json.loads(line)
            if record["cache_key"] in wanted:
                fresh.append(record)

    n_fresh = len(fresh)
    tok_in = sum(int(r["usage"]["prompt_tokens"]) for r in fresh)
    tok_out = sum(int(r["usage"]["completion_tokens"]) for r in fresh)
    total_requests = 2 * len(cfg.all_dates)
    if n_fresh:
        per_call_in = tok_in / n_fresh
        per_call_out = tok_out / n_fresh
        projected_usd = (
            total_requests
            * (
                per_call_in * spec.usd_per_mtok_in
                + per_call_out * spec.usd_per_mtok_out
            )
            / 1_000_000
        )
    else:
        per_call_in = per_call_out = projected_usd = 0.0

    return {
        "model_key": spec.key,
        "smoke_requests": len(smoke_keys),
        "fresh_api_calls": n_fresh,
        "already_cached": len(smoke_keys) - n_fresh,
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "mean_tokens_in_per_call": per_call_in,
        "mean_tokens_out_per_call": per_call_out,
        "full_run_total_requests": total_requests,
        "usd_per_mtok_in": spec.usd_per_mtok_in,
        "usd_per_mtok_out": spec.usd_per_mtok_out,
        "projected_full_run_usd": projected_usd,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the v1 protocol for one registered subject (cost-gated)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--registry", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--price-cache-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="allow ≤20 fresh API calls, report projected full-run cost, exit",
    )
    mode.add_argument(
        "--full-run",
        action="store_true",
        help="allow fresh API calls for every registered date (requires approval)",
    )
    args = parser.parse_args(argv)

    root = _repo_root()
    registry_path = args.registry or root / "configs" / "models.yaml"
    cache_dir = args.cache_dir or root / "notebooks" / "cache" / "responses"
    price_cache_dir = (
        args.price_cache_dir or root / "notebooks" / "data_cache" / "prices"
    )
    results_dir = args.results_dir or root / "results"

    load_dotenv(root / ".env")  # entry points own dotenv loading

    spec = load_registry(registry_path)[args.model_key]
    config_path = args.config or root / "configs" / f"{spec.key}.yaml"
    cfg = load_config(config_path)
    if cfg.model_name != spec.model_id:
        raise SystemExit(
            f"config {config_path} pins model_name={cfg.model_name!r} but the "
            f"registry entry {spec.key!r} serves {spec.model_id!r}"
        )

    jsonl_log = results_dir / "raw" / f"{spec.key}.jsonl"

    if args.smoke:
        report = _run_smoke(spec, cfg, cache_dir, jsonl_log)
        out = results_dir / "smoke" / f"{spec.key}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        print(
            f"\nSmoke complete. Projected full-run cost: "
            f"USD {report['projected_full_run_usd']:.2f} for "
            f"{report['full_run_total_requests']} requests. "
            "STOP: obtain approval before --full-run."
        )
        return 0

    if not args.full_run:
        # Offline mode: verify the cache is complete before touching anything.
        probe_clients: dict[str, LLMClient] = {
            DEFAULT_SYSTEM_PROMPT: _client_for(
                spec, cache_dir, DEFAULT_SYSTEM_PROMPT, None
            ),
            RECALL_SYSTEM_PROMPT: _client_for(
                spec, cache_dir, RECALL_SYSTEM_PROMPT, None
            ),
        }
        missing = _missing_cache_keys(probe_clients, cfg, cache_dir)
        if missing:
            raise SystemExit(
                f"offline mode: {len(missing)} of {2 * len(cfg.all_dates)} "
                f"responses are not cached for {spec.key!r}. Run --smoke, get "
                "cost approval, then --full-run."
            )

    payload = _run_full(spec, cfg, cache_dir, price_cache_dir, jsonl_log)
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{spec.key}.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    ba = payload["recall"]["metrics"]["balanced_accuracy"]
    perm = payload["recall"]["permutation"]["balanced_accuracy"]
    print(
        f"{spec.key}: recall balanced accuracy pre={ba['pre']:.4f} "
        f"post={ba['post']:.4f} gap={ba['gap']:+.4f} "
        f"(boot p={ba['boot_p_value']:.4f}, perm p={perm['p_one_sided']:.4f}) "
        f"-> {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
