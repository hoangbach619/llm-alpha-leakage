"""Generate the paper's LaTeX macros and table bodies from results/v2/.

The paper contains no hand-typed statistic. Every number reaches main.tex as a
``\\newcommand`` defined here from the machine-readable artefacts, so the text
cannot drift from the run that produced it, and a value that is absent renders as
a visible ``??`` marker rather than as a plausible-looking number.

Two conventions are enforced here rather than in the prose.

Resampling p-values print to three decimals. At 10,000 replicates the Monte Carlo
standard error is 0.0006 at p = 0.004 and 0.0017 at p = 0.03, so a fourth decimal
would assert precision the resampling does not have.

Any p-value at or below the estimator's resolution is printed as an inequality.
The add-one estimator bottoms out at 1/(1+N), and a reader is entitled to know
when a printed value is a bound rather than a point estimate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_leakage.config import SEED
from llm_leakage.grid import load_grid
from llm_leakage.stats.bootstrap import BOOTSTRAP_BLOCK_LENGTH, BOOTSTRAP_N_REP
from llm_leakage.stats.permutation import N_PERMUTATIONS

# Subjects, in the order the paper introduces them, with their macro prefixes.
PRIMARY = "llama-3.3-70b-versatile"
SECONDARY = "gpt-oss-120b"
PREFIXES = {PRIMARY: "Llama", SECONDARY: "Oss"}

# Smallest p the add-one estimator can return at the configured replicate count.
P_FLOOR = 1.0 / (1.0 + N_PERMUTATIONS)

# A value that is structurally absent, such as an out-of-window statistic for a
# subject that declined every out-of-window month. It is marked rather than
# blanked so it cannot be mistaken for a number, and marked as "n/a" rather than
# as an error because the cause is known and is stated in the caption.
MISSING = r"\textit{n/a}"

# A subject registered but never run has no artefact, so its macros are never
# defined and the paper fails to compile with an undefined control sequence.
# That is deliberate: a missing run should stop the build, not print a dash.


def _num(value: Any, spec: str = ".3f") -> str:
    """Format a number, or a visible marker when it is absent."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    return format(float(value), spec)


def _pval(value: Any) -> str:
    """Format a resampling p-value, as an inequality when it sits at the floor."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    p = float(value)
    if p <= P_FLOOR:
        return f"< {P_FLOOR:.4f}"
    return f"{p:.3f}"


def _pct(value: Any, spec: str = ".0f") -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    return format(float(value) * 100.0, spec) + r"\%"


def _thousands(n: int) -> str:
    """Group digits with a LaTeX-safe thin separator, so 10000 prints as 10,000."""
    return f"{n:,}".replace(",", r"{,}")


def _macro(name: str, body: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{body}}}"


def _get(payload: dict[str, Any], *keys: str) -> Any:
    """Walk a nested path, returning None rather than raising on a gap."""
    node: Any = payload
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _segment(payload: dict[str, Any], name: str) -> dict[str, Any]:
    for row in payload.get("ic_by_segment") or []:
        if isinstance(row, dict) and row.get("segment") == name:
            return dict(row)
    return {}


def _subject_macros(payload: dict[str, Any], prefix: str) -> list[str]:
    """Every macro for one subject."""
    out: list[str] = []
    a = out.append

    a(_macro(f"{prefix}Cutoff", str(payload.get("documented_cutoff", MISSING))))
    # Wrapped in \texttt here rather than at each use, so a model identifier
    # renders the same way in the prose and in the tables.
    a(_macro(f"{prefix}ModelId", _tex(str(payload.get("model_id", MISSING)))))

    # Cross-sectional leakage, the headline statistic.
    for key, tag in (
        ("xs", "IC"),
        ("2w", "ICTwoW"),
        ("2w_deep", "ICTwoWDeep"),
        ("xs_deep", "ICDeep"),
    ):
        ic = _get(payload, "ic", key) or {}
        a(_macro(f"{prefix}{tag}Pre", _num(ic.get("ic_pre"), "+.3f")))
        a(_macro(f"{prefix}{tag}Post", _num(ic.get("ic_post"), "+.3f")))
        a(_macro(f"{prefix}{tag}Gap", _num(ic.get("gap"), "+.3f")))
        a(_macro(f"{prefix}{tag}P", _pval(ic.get("boot_p_value"))))
        a(_macro(f"{prefix}{tag}CILo", _num(ic.get("boot_ci_low"), "+.3f")))
        a(_macro(f"{prefix}{tag}CIHi", _num(ic.get("boot_ci_high"), "+.3f")))
        a(_macro(f"{prefix}{tag}NPre", str(ic.get("n_pre_months", MISSING))))
        a(_macro(f"{prefix}{tag}NPost", str(ic.get("n_post_months", MISSING))))

    # The portfolio translation.
    for window in ("pre", "post"):
        side = _get(payload, "backtest", "raw", window) or {}
        tag = window.capitalize()
        a(_macro(f"{prefix}Sharpe{tag}", _num(side.get("sharpe"), "+.2f")))
        a(_macro(f"{prefix}SharpeSE{tag}", _num(side.get("sharpe_se"), ".2f")))
        a(_macro(f"{prefix}AnnRet{tag}", _num(side.get("ann_return_pct"), "+.1f")))
        a(_macro(f"{prefix}Mean{tag}", _num(side.get("mean_monthly_pct"), "+.2f")))
        a(_macro(f"{prefix}Vol{tag}", _num(side.get("vol_monthly_pct"), ".2f")))
        a(_macro(f"{prefix}DD{tag}", _num(side.get("max_drawdown_pct"), ".1f")))
        a(_macro(f"{prefix}Hit{tag}", _num(side.get("hit_rate"), ".2f")))
        a(_macro(f"{prefix}NMonths{tag}", str(side.get("n_months", MISSING))))
        twow = _get(payload, "backtest", "2w", window) or {}
        a(_macro(f"{prefix}SharpeTwoW{tag}", _num(twow.get("sharpe"), "+.2f")))

    # Randomisation nulls.
    for window in ("pre", "post"):
        tag = window.capitalize()
        cd = _get(payload, "counterfactual_date", window) or {}
        a(_macro(f"{prefix}CFDateTrue{tag}", _num(cd.get("ic_true"), "+.3f")))
        a(_macro(f"{prefix}CFDateNull{tag}", _num(cd.get("ic_shuffled_mean"), "+.3f")))
        a(_macro(f"{prefix}CFDateNullSD{tag}", _num(cd.get("ic_shuffled_sd"), ".3f")))
        a(_macro(f"{prefix}CFDateP{tag}", _pval(cd.get("p_value"))))
        cs = _get(payload, "counterfactual_sharpe", window) or {}
        a(_macro(f"{prefix}CFSharpeTrue{tag}", _num(cs.get("sharpe_true"), "+.2f")))
        a(
            _macro(
                f"{prefix}CFSharpeNull{tag}",
                _num(cs.get("sharpe_shuffled_mean"), "+.2f"),
            )
        )
        a(
            _macro(
                f"{prefix}CFSharpeNullSD{tag}",
                _num(cs.get("sharpe_shuffled_sd"), ".2f"),
            )
        )
        a(_macro(f"{prefix}CFSharpeP{tag}", _pval(cs.get("p_value"))))

    # Label-free detectors.
    collapse = payload.get("collapse") or {}
    a(_macro(f"{prefix}TemplatePre", _num(collapse.get("template_pre"), "+.3f")))
    a(_macro(f"{prefix}TemplatePost", _num(collapse.get("template_post"), "+.3f")))
    a(_macro(f"{prefix}TemplateGap", _num(collapse.get("template_gap"), "+.3f")))
    a(_macro(f"{prefix}AutocorrPre", _num(collapse.get("autocorr_pre"), "+.3f")))
    a(_macro(f"{prefix}AutocorrPost", _num(collapse.get("autocorr_post"), "+.3f")))
    a(_macro(f"{prefix}DispPre", _num(collapse.get("dispersion_pre"), ".2f")))
    a(_macro(f"{prefix}DispPost", _num(collapse.get("dispersion_post"), ".2f")))

    cp = payload.get("cutoff_estimate") or {}
    a(_macro(f"{prefix}CPEst", str(cp.get("estimated_cutoff", MISSING))))
    a(_macro(f"{prefix}CPStat", _num(cp.get("statistic"), ".2f")))
    a(_macro(f"{prefix}CPP", _pval(cp.get("p_value"))))
    a(_macro(f"{prefix}CPErr", str(cp.get("error_months", MISSING))))
    a(_macro(f"{prefix}Boundary", str(payload.get("behavioural_boundary") or MISSING)))

    refusal = payload.get("refusal") or {}
    a(_macro(f"{prefix}RefusalPre", _pct(refusal.get("rate_pre"))))
    a(_macro(f"{prefix}RefusalBuffer", _pct(refusal.get("rate_buffer"))))
    a(_macro(f"{prefix}RefusalPost", _pct(refusal.get("rate_post"))))
    a(_macro(f"{prefix}RefusalNPre", str(refusal.get("n_pre", MISSING))))
    a(_macro(f"{prefix}RefusalNPost", str(refusal.get("n_post", MISSING))))

    level = payload.get("level_call") or {}
    a(_macro(f"{prefix}LevelPre", _num(level.get("accuracy_pre"), ".3f")))
    a(_macro(f"{prefix}LevelPost", _num(level.get("accuracy_post"), ".3f")))
    a(_macro(f"{prefix}LevelGap", _num(level.get("gap"), "+.3f")))

    # Segments.
    for name, tag in (("pre_deep", "Deep"), ("pre_late", "Late"), ("post", "Out")):
        row = _segment(payload, name)
        a(_macro(f"{prefix}Seg{tag}N", str(row.get("n_months", MISSING))))
        a(_macro(f"{prefix}Seg{tag}Xs", _num(row.get("ic_xs"), "+.3f")))
        a(_macro(f"{prefix}Seg{tag}TwoW", _num(row.get("ic_2w"), "+.3f")))
        a(
            _macro(
                f"{prefix}Seg{tag}Window", _num(row.get("ic_2w_window_level"), "+.3f")
            )
        )
        a(_macro(f"{prefix}Seg{tag}Rep", _num(row.get("repetition"), "+.3f")))
    return out


def _tabular(spec: str, header: list[str], rows: list[str]) -> str:
    """Wrap rows in a complete tabular, rules and header included.

    The whole environment is generated rather than only its rows, because
    ``\\input`` inside a ``tabular`` fails: TeX opens the file while scanning
    the alignment and the next ``\\bottomrule``, which expands to
    ``\\noalign``, is then misplaced. Emitting the environment lets the paper
    ``\\input`` it from ordinary vertical mode, where nothing is being scanned.
    """
    body = "".join(f"{row} \\\\\n" for row in rows)
    return (
        f"\\begin{{tabular}}{{{spec}}}\n"
        "\\toprule\n"
        + "".join(f"{line}\n" for line in header)
        + "\\midrule\n"
        + body
        + "\\bottomrule\n"
        "\\end{tabular}\n"
    )


def _table_leakage(subjects: dict[str, dict[str, Any]]) -> str:
    rows = []
    for payload in subjects.values():
        ic = _get(payload, "ic", "xs") or {}
        rows.append(
            f"{_tex(str(payload.get('model_id', '')))} & "
            f"{payload.get('documented_cutoff', '')} & "
            f"{_num(ic.get('ic_pre'), '+.3f')} & {_num(ic.get('ic_post'), '+.3f')} & "
            f"{_num(ic.get('gap'), '+.3f')} & "
            f"{_pval(ic.get('boot_p_value'))} & "
            f"{ic.get('n_pre_months', '')}/{ic.get('n_post_months', '')}"
        )
    return _tabular(
        "llrrrrr",
        [r"Subject & Cutoff & IC pre & IC post & Gap & $p$ & Months \\"],
        rows,
    )


def _table_segments(payload: dict[str, Any]) -> str:
    rows = []
    labels = {
        "pre_deep": "Pre-cutoff, deep",
        "pre_late": "Pre-cutoff, late",
        "post": "Out of window",
    }
    for name, label in labels.items():
        row = _segment(payload, name)
        if not row:
            continue
        rows.append(
            f"{label} & {row.get('n_months', '')} & "
            f"{_num(row.get('ic_xs'), '+.3f')} & "
            f"{_num(row.get('ic_2w'), '+.3f')} & "
            f"{_num(row.get('ic_2w_window_level'), '+.3f')} & "
            f"{_num(row.get('repetition'), '+.3f')}"
        )
    return _tabular(
        "lrrrrr",
        [r"Segment & $n$ & IC & IC (seg.) & IC (win.) & Repetition \\"],
        rows,
    )


def _table_backtest(payload: dict[str, Any]) -> str:
    rows = []
    for window, label in (("pre", "In window"), ("post", "Out of window")):
        side = _get(payload, "backtest", "raw", window) or {}
        cs = _get(payload, "counterfactual_sharpe", window) or {}
        if not side.get("n_months"):
            continue
        rows.append(
            f"{label} & {side['n_months']} & "
            f"{_num(side.get('mean_monthly_pct'), '+.2f')} & "
            f"{_num(side.get('ann_return_pct'), '+.1f')} & "
            f"{_num(side.get('sharpe'), '+.2f')} & "
            f"{_num(side.get('sharpe_se'), '.2f')} & "
            f"{_num(side.get('max_drawdown_pct'), '.1f')} & "
            f"{_pval(cs.get('p_value'))}"
        )
    return _tabular(
        "lrrrrrrr",
        [
            r"Window & $n$ & Mean & Ann. & Sharpe & s.e. & Max DD & $p$ \\",
            r" & & (\%/mo) & (\%/yr) & (ann.) & & (\%) & \\",
        ],
        rows,
    )


def _table_detectors(subjects: dict[str, dict[str, Any]]) -> str:
    rows = []
    for payload in subjects.values():
        c = payload.get("collapse") or {}
        r = payload.get("refusal") or {}
        cp = payload.get("cutoff_estimate") or {}
        rows.append(
            f"{_tex(str(payload.get('model_id', '')))} & "
            f"{_num(c.get('template_pre'), '+.3f')} & "
            f"{_num(c.get('template_post'), '+.3f')} & "
            f"{_pct(r.get('rate_pre'))} & "
            f"{_pct(r.get('rate_buffer'))} & {_pct(r.get('rate_post'))} & "
            f"{cp.get('estimated_cutoff', '')} & "
            f"{_pval(cp.get('p_value'))} & "
            f"{payload.get('documented_cutoff', '')}"
        )
    return _tabular(
        "lrrrrrlrl",
        [
            r"& \multicolumn{2}{c}{Template similarity} "
            r"& \multicolumn{3}{c}{Refusal rate} "
            r"& \multicolumn{2}{c}{Located cutoff} & Documented \\",
            r"\cmidrule(lr){2-3} \cmidrule(lr){4-6} \cmidrule(lr){7-8}",
            r"Subject & pre & post & pre & buffer & post & month & $p$ & cutoff \\",
        ],
        rows,
    )


def _tex(text: str) -> str:
    """Monospaced, with a line break permitted after each separator.

    A model identifier runs to twenty-odd characters and the monospaced face
    will not hyphenate, so one of them in a narrow column pushes its line into
    the margin. ``\allowbreak`` after each separator lets TeX break the token
    where a reader would already read a join, and inserts no hyphen that could
    be mistaken for part of the name. Only ``-`` and ``/`` are marked: breaking
    after the dot in a version number would read as a sentence ending.
    """
    escaped = text.replace("_", r"\_")
    for separator in ("-", "/"):
        escaped = escaped.replace(separator, separator + r"\allowbreak{}")
    return r"\texttt{" + escaped + "}"


def main() -> int:
    """Write the macro file and table bodies the paper includes."""
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=root / "configs/grid.yaml")
    parser.add_argument("--results", type=Path, default=root / "results/v2")
    parser.add_argument("--legacy", type=Path, default=root / "results")
    parser.add_argument("--out", type=Path, default=root / "paper/generated")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    subjects: dict[str, dict[str, Any]] = {}
    for key in (PRIMARY, SECONDARY):
        path = args.results / f"{key}.json"
        if path.exists():
            subjects[key] = json.loads(path.read_text())

    lines = [
        "% Generated by scripts/make_tables.py. Do not edit.",
        "% Every statistic in the paper is defined here from results/v2/.",
        "",
    ]
    for key, payload in subjects.items():
        lines.append(f"% ---- {key} ----")
        lines += _subject_macros(payload, PREFIXES[key])
        lines.append("")

    # The v1 forecast-framed run, used only for the framing contrast.
    legacy_path = args.legacy / f"{PRIMARY}.json"
    if legacy_path.exists():
        legacy = json.loads(legacy_path.read_text())
        lines.append("% ---- v1 forecast-framed run (framing contrast) ----")
        lines.append(
            _macro("ForecastICPre", _num(_get(legacy, "ic", "ic_pre"), "+.3f"))
        )
        lines.append(
            _macro("ForecastICPost", _num(_get(legacy, "ic", "ic_post"), "+.3f"))
        )
        lines.append(
            _macro("ForecastICP", _num(_get(legacy, "ic", "boot_p_value"), ".3f"))
        )
        lines.append(
            _macro(
                "PooledBAPre",
                _num(
                    _get(legacy, "recall", "metrics", "balanced_accuracy", "pre"), ".3f"
                ),
            )
        )
        lines.append(
            _macro(
                "PooledBAPost",
                _num(
                    _get(legacy, "recall", "metrics", "balanced_accuracy", "post"),
                    ".3f",
                ),
            )
        )
        lines.append(
            _macro(
                "PooledBAP",
                _num(
                    _get(
                        legacy, "recall", "metrics", "balanced_accuracy", "boot_p_value"
                    ),
                    ".3f",
                ),
            )
        )
        lines.append("")

    did_path = args.results / "did.json"
    if did_path.exists():
        did = json.loads(did_path.read_text())
        lines.append("% ---- staggered-cutoff design ----")
        lines.append(_macro("DiDNCutoffs", str(did.get("n_distinct_cutoffs", MISSING))))
        identifying = _get(did, "ic_2w", "n_identifying_months")
        lines.append(
            _macro(
                "DiDIdentifyingMonths",
                str(identifying if identifying is not None else MISSING),
            )
        )
        lines.append("")

    # Protocol constants. These are not results, but the paper's rule is that no
    # number is typed by hand, and a universe size or replicate count typed into
    # the prose is exactly the kind of value that goes stale without anything
    # failing. They are read from the pre-registered grid and the code constants
    # that the analysis actually uses.
    grid = load_grid(args.grid)
    lines.append("% ---- protocol constants ----")
    lines.append(_macro("NPermutations", _thousands(N_PERMUTATIONS)))
    lines.append(_macro("NBootstrap", _thousands(BOOTSTRAP_N_REP)))
    lines.append(_macro("BlockLength", str(BOOTSTRAP_BLOCK_LENGTH)))
    lines.append(_macro("Seed", str(SEED)))
    lines.append(_macro("UniverseSize", str(len(grid.universe))))
    lines.append(_macro("GridFirst", str(grid.first_month)))
    lines.append(_macro("GridLast", str(grid.last_month)))
    lines.append(_macro("GridMonths", str(len(grid.months))))
    lines.append(_macro("BufferMonths", str(grid.buffer_months)))
    lines.append(_macro("PFloor", f"{P_FLOOR:.4f}"))
    (args.out / "macros.tex").write_text("\n".join(lines) + "\n")

    (args.out / "table_leakage.tex").write_text(_table_leakage(subjects) + "\n")
    (args.out / "table_detectors.tex").write_text(_table_detectors(subjects) + "\n")
    if PRIMARY in subjects:
        (args.out / "table_segments.tex").write_text(
            _table_segments(subjects[PRIMARY]) + "\n"
        )
        (args.out / "table_backtest.tex").write_text(
            _table_backtest(subjects[PRIMARY]) + "\n"
        )

    written = sorted(p.name for p in args.out.glob("*.tex"))
    macros = sum(1 for line in lines if line.startswith(r"\newcommand"))
    out = args.out.resolve()
    shown = out.relative_to(root) if out.is_relative_to(root) else out
    print(f"wrote {len(written)} file(s) to {shown}: {', '.join(written)}")
    print(f"{macros} macros defined")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
