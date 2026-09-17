"""Generate every LaTeX table, macro and figure include for the paper.

Single source of truth for the paper's numbers: this script reads the model
registry, the locked window configs, and every machine-readable result under
results/ (results/<key>.json, results/placebo_<key>.json,
results/masking_<key>.json), and emits paper/tables/*.tex plus a macro file
consumed by the prose. NOTHING numeric in the paper is hand-typed:

* a result that exists renders as a formatted number;
* a result that does not exist yet renders as a visible red
  ``\\todo{PENDING: <command to produce it>}``.

Output is deterministic (no timestamps), so regenerating with unchanged
inputs is byte-stable.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

from llm_leakage.config import load_config
from llm_leakage.registry import ModelSpec, load_registry

_ROOT = Path(__file__).resolve().parent.parent

# Display order of subjects in every cross-model table.
_SUBJECT_ORDER = ["llama-3.3-70b-versatile", "gpt-oss-120b", "llama-4-scout"]

_DETAIL_METRICS = [
    ("balanced_accuracy", "Balanced accuracy"),
    ("mcc", "Matthews correlation"),
    ("hit_rate", "Hit rate"),
    ("abs_error", "Absolute error (pct pts)"),
]


def _config_path(key: str) -> Path:
    # The registered Llama run predates the <key>.yaml naming convention.
    if key == "llama-3.3-70b-versatile":
        return _ROOT / "configs" / "groq.yaml"
    return _ROOT / "configs" / f"{key}.yaml"


def _slug(key: str) -> str:
    """LaTeX-safe file/macro fragment: letters and digits only."""
    return "".join(c for c in key if c.isalnum())


# LaTeX command names allow letters only, so each subject gets a short fixed
# prefix; the prose reads \llamaBApre rather than a spelled-out model id.
_MACRO_PREFIX = {
    "llama-3.3-70b-versatile": "llama",
    "gpt-oss-120b": "gptoss",
    "llama-4-scout": "scout",
}


def _macro_slug(key: str) -> str:
    return _MACRO_PREFIX[key]


def _tex_escape(text: str) -> str:
    for char, repl in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("$", r"\$"),
    ):
        text = text.replace(char, repl)
    return text


def _fmt(value: float, nd: int = 4) -> str:
    return f"{value:.{nd}f}"


def _pending(command: str) -> str:
    return r"\todo{PENDING: " + _tex_escape(command) + "}"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload: dict[str, Any] = json.loads(path.read_text())
    return payload


def _short_name(spec: ModelSpec) -> str:
    return _tex_escape(spec.key)


# --- table emitters -------------------------------------------------------


def _subjects_table(registry: dict[str, ModelSpec]) -> str:
    lines = [
        r"\begin{tabular}{lllrl}",
        r"\toprule",
        r"Subject & Hosted id & Provider & Params (B) & Licence \\",
        r"\midrule",
    ]
    for key in _SUBJECT_ORDER:
        spec = registry[key]
        lines.append(
            f"{_short_name(spec)} & {_tex_escape(spec.model_id)} & "
            f"{_tex_escape(spec.provider)} & {spec.parameters_b:g} & "
            f"{_tex_escape(spec.licence)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _windows_table() -> str:
    lines = [
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Subject & Documented cutoff & Pre window & Post window \\",
        r"\midrule",
    ]
    for key in _SUBJECT_ORDER:
        cfg = load_config(_config_path(key))
        pre = cfg.pre_cutoff_dates
        post = cfg.post_cutoff_dates
        lines.append(
            f"{_tex_escape(key)} & {cfg.training_cutoff.isoformat()} & "
            f"{len(pre)} months, {pre[0].isoformat()} to {pre[-1].isoformat()} & "
            f"{len(post)} months, {post[0].isoformat()} to {post[-1].isoformat()} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _cross_recall_table(results: dict[str, dict[str, Any] | None]) -> str:
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Subject & BA pre & BA post & Gap & Boot $p$ & Perm.\ $p$ & Welch $p$ \\",
        r"\midrule",
    ]
    for key in _SUBJECT_ORDER:
        payload = results[key]
        if payload is None:
            lines.append(
                f"{_tex_escape(key)} & \\multicolumn{{6}}{{c}}{{"
                + _pending(f"scripts/run_model.py --model-key {key} --full-run")
                + "} \\\\"
            )
            continue
        ba = payload["recall"]["metrics"]["balanced_accuracy"]
        perm = payload["recall"]["permutation"]["balanced_accuracy"]
        lines.append(
            f"{_tex_escape(key)} & {_fmt(ba['pre'])} & {_fmt(ba['post'])} & "
            f"{_fmt(ba['gap'])} & {_fmt(ba['boot_p_value'])} & "
            f"{_fmt(perm['p_two_sided'])} & {_fmt(ba['welch_p'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _cross_ic_table(results: dict[str, dict[str, Any] | None]) -> str:
    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Subject & IC pre & IC post & Gap & Boot $p$ & Welch $p$ \\",
        r"\midrule",
    ]
    for key in _SUBJECT_ORDER:
        payload = results[key]
        if payload is None:
            lines.append(
                f"{_tex_escape(key)} & \\multicolumn{{5}}{{c}}{{"
                + _pending(f"scripts/run_model.py --model-key {key} --full-run")
                + "} \\\\"
            )
            continue
        ic = payload["ic"]
        lines.append(
            f"{_tex_escape(key)} & {_fmt(ic['ic_pre'])} & {_fmt(ic['ic_post'])} & "
            f"{_fmt(ic['gap'])} & {_fmt(ic['boot_p_value'])} & "
            f"{_fmt(ic['welch_p'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _recall_detail_table(key: str, payload: dict[str, Any] | None) -> str:
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Metric & Pre & Post & Gap & Boot 95\% CI & Boot $p$ & Welch $p$ \\",
        r"\midrule",
    ]
    if payload is None:
        lines.append(
            r"\multicolumn{7}{c}{"
            + _pending(f"scripts/run_model.py --model-key {key} --full-run")
            + r"} \\"
        )
    else:
        metrics = payload["recall"]["metrics"]
        for name, label in _DETAIL_METRICS:
            g = metrics[name]
            nd = 2 if name == "abs_error" else 4
            lines.append(
                f"{label} & {_fmt(g['pre'], nd)} & {_fmt(g['post'], nd)} & "
                f"{_fmt(g['gap'], nd)} & "
                f"[{_fmt(g['boot_ci_low'], nd)}, {_fmt(g['boot_ci_high'], nd)}] & "
                f"{_fmt(g['boot_p_value'])} & {_fmt(g['welch_p'])} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _by_year_table(key: str, payload: dict[str, Any] | None) -> str:
    lines = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Year & Window & Balanced accuracy & Base rate & Name-months \\",
        r"\midrule",
    ]
    if payload is None:
        lines.append(
            r"\multicolumn{5}{c}{"
            + _pending(f"scripts/run_model.py --model-key {key} --full-run")
            + r"} \\"
        )
    else:
        for row in payload["recall"]["by_year"]:
            lines.append(
                f"{_tex_escape(str(row['bucket']))} & "
                f"{_tex_escape(str(row['window']))} & "
                f"{_fmt(row['balanced_accuracy'])} & {_fmt(row['base_rate'])} & "
                f"{row['n_pairs']} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _placebo_split_table(results: dict[str, dict[str, Any] | None]) -> str:
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        (
            r"Subject & First half & Second half & Gap & Boot $p$ & "
            r"Perm.\ $p$ & Welch $p$ \\"
        ),
        r"\midrule",
    ]
    for key in _SUBJECT_ORDER:
        payload = results[key]
        if payload is None:
            lines.append(
                f"{_tex_escape(key)} & \\multicolumn{{6}}{{c}}{{"
                + _pending(f"scripts/run_model.py --model-key {key} --full-run")
                + "} \\\\"
            )
            continue
        placebo = payload["recall"]["placebo_post_split"]
        ba = placebo["balanced_accuracy"]
        lines.append(
            f"{_tex_escape(key)} & {_fmt(ba['pre'])} & {_fmt(ba['post'])} & "
            f"{_fmt(ba['gap'])} & {_fmt(ba['boot_p_value'])} & "
            f"{_fmt(placebo['permutation']['p_two_sided'])} & "
            f"{_fmt(ba['welch_p'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _masking_table(maskings: dict[str, dict[str, Any] | None]) -> str:
    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        (
            r"Subject & Unmasked pre BA & Masked BA & Masked 95\% CI & "
            r"Gap & Boot $p$ \\"
        ),
        r"\midrule",
    ]
    for key in _SUBJECT_ORDER:
        payload = maskings[key]
        if payload is None:
            lines.append(
                f"{_tex_escape(key)} & \\multicolumn{{5}}{{c}}{{"
                + _pending(f"scripts/run_masking.py --model-key {key} --full-run")
                + "} \\\\"
            )
            continue
        masked = payload["masked_balanced_accuracy"]
        gap = payload["unmasked_vs_masked"]["balanced_accuracy"]
        lines.append(
            f"{_tex_escape(key)} & {_fmt(gap['unmasked'])} & {_fmt(masked['point'])} & "
            f"[{_fmt(masked['boot_ci_low'])}, {_fmt(masked['boot_ci_high'])}] & "
            f"{_fmt(gap['gap'])} & {_fmt(gap['boot_p_value'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --- macro emitter --------------------------------------------------------


def _macros(
    results: dict[str, dict[str, Any] | None],
    placebos: dict[str, dict[str, Any] | None],
    maskings: dict[str, dict[str, Any] | None],
    registry: dict[str, ModelSpec],
) -> str:
    out: list[str] = [
        "% AUTOGENERATED by scripts/make_tables.py; do not edit by hand.",
        "% One macro per number used in the prose; a missing result renders",
        "% as a visible PENDING todo.",
    ]

    def define(name: str, value: str) -> None:
        out.append(rf"\newcommand{{\{name}}}{{{value}}}")

    for key in _SUBJECT_ORDER:
        prefix = _macro_slug(key)
        run_cmd = f"scripts/run_model.py --model-key {key} --full-run"
        payload = results[key]

        def num(value: float, nd: int = 4) -> str:
            return _fmt(value, nd)

        if payload is None:
            for suffix in (
                "BApre",
                "BApost",
                "BAgap",
                "BAbootp",
                "BApermp",
                "BAwelchp",
                "BAciLow",
                "BAciHigh",
                "BaseRatePre",
                "BaseRatePost",
                "ICpre",
                "ICpost",
                "ICgap",
                "ICbootp",
                "ICwelchp",
                "ICciLow",
                "ICciHigh",
                "AEpre",
                "AEpost",
                "AEbootp",
                "Npre",
                "Npost",
                "PanelIC",
                "PanelRecall",
                "PlaceboFirst",
                "PlaceboSecond",
                "PlaceboGap",
                "PlaceboBootP",
                "PlaceboPermP",
                "PlaceboWelchP",
                "PermFreeP",
                "MCCpre",
                "MCCpost",
                "MCCbootp",
                "HRpre",
                "HRpost",
                "HRbootp",
                "HRwelchp",
            ):
                define(prefix + suffix, _pending(run_cmd))
        else:
            recall = payload["recall"]
            ba = recall["metrics"]["balanced_accuracy"]
            mcc = recall["metrics"]["mcc"]
            hr = recall["metrics"]["hit_rate"]
            ae = recall["metrics"]["abs_error"]
            ic = payload["ic"]
            placebo = recall["placebo_post_split"]
            define(prefix + "BApre", num(ba["pre"]))
            define(prefix + "BApost", num(ba["post"]))
            define(prefix + "BAgap", num(ba["gap"]))
            define(prefix + "BAbootp", num(ba["boot_p_value"]))
            define(
                prefix + "BApermp",
                num(recall["permutation"]["balanced_accuracy"]["p_two_sided"]),
            )
            define(prefix + "BAwelchp", num(ba["welch_p"]))
            define(prefix + "BAciLow", num(ba["boot_ci_low"]))
            define(prefix + "BAciHigh", num(ba["boot_ci_high"]))
            define(prefix + "BaseRatePre", num(recall["base_rate_pre"]))
            define(prefix + "BaseRatePost", num(recall["base_rate_post"]))
            define(prefix + "MCCpre", num(mcc["pre"]))
            define(prefix + "MCCpost", num(mcc["post"]))
            define(prefix + "MCCbootp", num(mcc["boot_p_value"]))
            define(prefix + "HRpre", num(hr["pre"]))
            define(prefix + "HRpost", num(hr["post"]))
            define(prefix + "HRbootp", num(hr["boot_p_value"]))
            define(prefix + "HRwelchp", num(hr["welch_p"]))
            define(prefix + "AEpre", num(ae["pre"], 2))
            define(prefix + "AEpost", num(ae["post"], 2))
            define(prefix + "AEbootp", num(ae["boot_p_value"]))
            define(prefix + "ICpre", num(ic["ic_pre"]))
            define(prefix + "ICpost", num(ic["ic_post"]))
            define(prefix + "ICgap", num(ic["gap"]))
            define(prefix + "ICbootp", num(ic["boot_p_value"]))
            define(prefix + "ICwelchp", num(ic["welch_p"]))
            define(prefix + "ICciLow", num(ic["boot_ci_low"]))
            define(prefix + "ICciHigh", num(ic["boot_ci_high"]))
            define(prefix + "Npre", str(recall["n_pre_months"]))
            define(prefix + "Npost", str(recall["n_post_months"]))
            define(prefix + "PanelIC", str(ic["panel_trading_days"]))
            define(prefix + "PanelRecall", str(recall["panel_trading_days"]))
            define(prefix + "PlaceboFirst", num(placebo["balanced_accuracy"]["pre"]))
            define(prefix + "PlaceboSecond", num(placebo["balanced_accuracy"]["post"]))
            define(prefix + "PlaceboGap", num(placebo["balanced_accuracy"]["gap"]))
            define(
                prefix + "PlaceboBootP",
                num(placebo["balanced_accuracy"]["boot_p_value"]),
            )
            define(prefix + "PlaceboPermP", num(placebo["permutation"]["p_two_sided"]))
            define(
                prefix + "PlaceboWelchP", num(placebo["balanced_accuracy"]["welch_p"])
            )
            define(
                prefix + "PermFreeP",
                num(recall["permutation_free"]["balanced_accuracy"]["p_one_sided"], 5),
            )

        sweep = placebos[key]
        sweep_cmd = f"scripts/placebo_sweep.py --model-key {key}"
        if sweep is None:
            for suffix in (
                "SweepN",
                "SweepMaxGap",
                "SweepMaxBoundary",
                "SweepCutoffGap",
                "SweepCutoffBootP",
            ):
                define(prefix + suffix, _pending(sweep_cmd))
        else:
            at_cutoff = next(
                (
                    p
                    for p in sweep["sweep"]
                    if p["boundary"] == sweep["true_cutoff_boundary"]
                ),
                None,
            )
            define(prefix + "SweepN", str(sweep["n_candidates"]))
            define(prefix + "SweepMaxGap", _fmt(sweep["max_gap"]))
            define(
                prefix + "SweepMaxBoundary",
                _tex_escape(str(sweep["max_gap_boundary"])[:7]),
            )
            if at_cutoff is None:
                define(prefix + "SweepCutoffGap", _pending(sweep_cmd))
                define(prefix + "SweepCutoffBootP", _pending(sweep_cmd))
            else:
                define(prefix + "SweepCutoffGap", _fmt(at_cutoff["gap"]))
                define(prefix + "SweepCutoffBootP", _fmt(at_cutoff["boot_p_value"]))

        masking = maskings[key]
        mask_cmd = f"scripts/run_masking.py --model-key {key} --full-run"
        if masking is None:
            for suffix in ("MaskedBA", "MaskedCiLow", "MaskedCiHigh", "MaskedGapBootP"):
                define(prefix + suffix, _pending(mask_cmd))
        else:
            masked = masking["masked_balanced_accuracy"]
            define(prefix + "MaskedBA", _fmt(masked["point"]))
            define(prefix + "MaskedCiLow", _fmt(masked["boot_ci_low"]))
            define(prefix + "MaskedCiHigh", _fmt(masked["boot_ci_high"]))
            define(
                prefix + "MaskedGapBootP",
                _fmt(
                    masking["unmasked_vs_masked"]["balanced_accuracy"]["boot_p_value"]
                ),
            )

        spec = registry[key]
        define(prefix + "Cutoff", spec.training_cutoff.isoformat())
        define(prefix + "Params", f"{spec.parameters_b:g}")

    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Render the paper's LaTeX tables and macros from the results artefacts."""
    del argv
    registry = load_registry(_ROOT / "configs" / "models.yaml")
    missing_keys = [k for k in _SUBJECT_ORDER if k not in registry]
    if missing_keys:
        raise SystemExit(f"registry lacks expected subjects: {missing_keys}")

    results_dir = _ROOT / "results"
    results = {k: _load_json(results_dir / f"{k}.json") for k in _SUBJECT_ORDER}
    placebos = {
        k: _load_json(results_dir / f"placebo_{k}.json") for k in _SUBJECT_ORDER
    }
    maskings = {
        k: _load_json(results_dir / f"masking_{k}.json") for k in _SUBJECT_ORDER
    }

    tables_dir = _ROOT / "paper" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    (tables_dir / "subjects.tex").write_text(_subjects_table(registry))
    (tables_dir / "windows.tex").write_text(_windows_table())
    (tables_dir / "cross_recall.tex").write_text(_cross_recall_table(results))
    (tables_dir / "cross_ic.tex").write_text(_cross_ic_table(results))
    (tables_dir / "placebo_split.tex").write_text(_placebo_split_table(results))
    (tables_dir / "masking.tex").write_text(_masking_table(maskings))
    for key in _SUBJECT_ORDER:
        slug = _slug(key)
        (tables_dir / f"recall_detail_{slug}.tex").write_text(
            _recall_detail_table(key, results[key])
        )
        (tables_dir / f"by_year_{slug}.tex").write_text(
            _by_year_table(key, results[key])
        )
    (tables_dir / "macros.tex").write_text(
        _macros(results, placebos, maskings, registry)
    )

    # Copy sweep figures to LaTeX-safe names (no dots except the extension).
    figures_dir = _ROOT / "paper" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for key in _SUBJECT_ORDER:
        source = figures_dir / f"placebo_{key}.pdf"
        if source.exists():
            shutil.copyfile(source, figures_dir / f"sweep_{_slug(key)}.pdf")

    present = [k for k in _SUBJECT_ORDER if results[k] is not None]
    print(
        f"wrote paper/tables (+macros) for {len(_SUBJECT_ORDER)} subjects; "
        f"results present: {present or 'none'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
