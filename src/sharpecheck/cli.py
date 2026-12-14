"""Command-line interface: ``sharpecheck sr | compare | mc | data | portfolio | ledger``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sharpecheck import __version__
from sharpecheck.checkpoint import MAX_WORKERS, worker_limit


def _workers(text: str) -> int:
    """``--workers``: 1 to :func:`worker_limit`; a larger request fails instead of shrinking."""
    n = int(text)
    if not 1 <= n <= worker_limit():
        raise argparse.ArgumentTypeError(f"must be between 1 and {worker_limit()} on this machine")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sharpecheck",
        description="Sharpe-ratio inference with Monte Carlo-checked intervals.",
    )
    parser.add_argument("--version", action="version", version=f"sharpecheck {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_sr = sub.add_parser("sr", help="all single-SR intervals, PSR and MinTRL for a CSV column")
    p_sr.add_argument("csv", type=Path, help="CSV file with a header row")
    p_sr.add_argument("--column", help="column name (default: the last column)")
    p_sr.add_argument("--level", type=float, default=0.95)
    p_sr.add_argument("--sr0", type=float, default=0.0, help="benchmark SR for PSR/MinTRL")
    p_sr.add_argument("--n-boot", type=int, default=999)
    p_sr.add_argument("--seed", type=int, default=0)
    p_sr.add_argument("--percent", action="store_true", help="values are in percent")
    p_sr.add_argument("--json", action="store_true", help="print JSON instead of a table")

    p_cmp = sub.add_parser("compare", help="Sharpe-ratio difference tests for two CSV columns")
    p_cmp.add_argument("csv", type=Path)
    p_cmp.add_argument("col1")
    p_cmp.add_argument("col2")
    p_cmp.add_argument("--n-boot", type=int, default=4999)
    p_cmp.add_argument("--block", type=int, default=None)
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.add_argument("--json", action="store_true")

    p_mc = sub.add_parser("mc", help="Monte Carlo coverage and size study")
    mc_sub = p_mc.add_subparsers(dest="action", required=True)
    for name, help_text in (
        ("run", "run or resume all units of a config"),
        ("pilot", "timing pilot: project the run time, write calibration.json"),
        ("report", "aggregate a finished run into results/<name>/"),
    ):
        p = mc_sub.add_parser(name, help=help_text)
        p.add_argument("--config", type=Path, required=True)
        if name != "report":
            p.add_argument("--workers", type=_workers, default=MAX_WORKERS)
        if name == "run":
            p.add_argument("--force-new", action="store_true")
            p.add_argument("--max-minutes", type=float, default=None)
            p.add_argument(
                "--experiments",
                default="coverage,difference,dsr",
                help="comma-separated subset of coverage,difference,dsr",
            )
        if name == "report":
            p.add_argument("--out", type=Path, default=None)

    p_data = sub.add_parser("data", help="download and cache Ken French data")
    data_sub = p_data.add_subparsers(dest="action", required=True)
    p = data_sub.add_parser("fetch", help="download the datasets named in a portfolio config")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--force", action="store_true")

    p_pf = sub.add_parser("portfolio", help="1/N versus optimised rolling study")
    pf_sub = p_pf.add_subparsers(dest="action", required=True)
    for name in ("run", "report"):
        p = pf_sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        if name == "run":
            p.add_argument("--workers", type=_workers, default=MAX_WORKERS)
        else:
            p.add_argument("--out", type=Path, default=None)

    p_led = sub.add_parser(
        "ledger", help="exact rational performance metrics and convention-divergence audit"
    )
    led_sub = p_led.add_subparsers(dest="action", required=True)

    p_lm = led_sub.add_parser("metrics", help="exact rational metrics for a CSV return column")
    p_lm.add_argument("csv", type=Path, help="CSV file with a header row")
    p_lm.add_argument("--column", help="return column name (default: last column)")
    p_lm.add_argument("--rf-column", help="optional risk-free column name in the same CSV")
    p_lm.add_argument("--rf", default="0", help="constant per-period risk-free rate (exact string)")
    p_lm.add_argument("--periods-per-year", default="252", help="annualization periods per year")
    p_lm.add_argument("--ddof", type=int, choices=(0, 1), default=0)
    p_lm.add_argument("--mar", default="0", help="per-period MAR for Sortino and Omega")
    p_lm.add_argument(
        "--sharpe-mode", choices=("excess", "annualized_rf", "cagr_rf"), default="excess"
    )
    p_lm.add_argument(
        "--sortino-mode",
        choices=("full", "negative_only", "negative_only_centered"),
        default="full",
    )
    p_lm.add_argument("--percent", action="store_true", help="values are in percent")
    p_lm.add_argument("--json", action="store_true", help="print JSON instead of a table")

    p_la = led_sub.add_parser(
        "audit", help="exact convention-divergence audit on a CSV column or Ken French datasets"
    )
    p_la.add_argument("csv", type=Path, nargs="?", help="CSV file with a header row")
    p_la.add_argument("--column", help="return column name (default: last column)")
    p_la.add_argument("--rf-column", help="optional risk-free column name in the same CSV")
    p_la.add_argument("--rf", default="0", help="constant per-period risk-free rate (exact string)")
    p_la.add_argument("--periods-per-year", default="252", help="annualization periods per year")
    p_la.add_argument("--percent", action="store_true", help="values are in percent")
    p_la.add_argument(
        "--ken-french",
        action="store_true",
        help="audit cached Ken French datasets in --data-dir instead of a single CSV",
    )
    p_la.add_argument("--data-dir", type=Path, default=Path("data"))
    p_la.add_argument(
        "--datasets",
        default="ff3,ind10,ff25",
        help="comma-separated Ken French datasets (default: ff3,ind10,ff25)",
    )
    p_la.add_argument(
        "--section",
        choices=("value-weighted", "equal-weighted"),
        default="value-weighted",
    )
    p_la.add_argument("--start", default=None, help="optional start month YYYY-MM")
    p_la.add_argument("--end", default=None, help="optional end month YYYY-MM")
    p_la.add_argument("--out", type=Path, default=None, help="directory for derived CSV/JSON")
    p_la.add_argument("--figure", type=Path, default=None, help="path for 300 DPI PNG figure")
    p_la.add_argument("--json", action="store_true", help="print JSON instead of a table")
    return parser


def _print_json(obj: Any) -> None:
    """Print strict JSON: NaN becomes null, as bare ``NaN`` breaks other JSON parsers."""
    from sharpecheck.checkpoint import _jsonable

    print(json.dumps(_jsonable(obj), indent=2, default=str, allow_nan=False))


def _read_column(path: Path, column: str | None) -> tuple[str, Any]:
    import pandas as pd

    df = pd.read_csv(path)
    col = column if column is not None else str(df.columns[-1])
    if col not in df.columns:
        raise SystemExit(f"column {col!r} not found; available: {list(df.columns)}")
    return col, pd.to_numeric(df[col], errors="raise").dropna().to_numpy(dtype=float)


def _read_pair(path: Path, col1: str, col2: str) -> tuple[Any, Any]:
    """Both columns, keeping only rows where both are present (dates stay aligned)."""
    import pandas as pd

    df = pd.read_csv(path)
    for col in (col1, col2):
        if col not in df.columns:
            raise SystemExit(f"column {col!r} not found; available: {list(df.columns)}")
    both = df[[col1, col2]].apply(pd.to_numeric, errors="raise")
    dropped = int(both.isna().any(axis=1).sum())
    both = both.dropna()
    if dropped:
        print(
            f"note: dropped {dropped} row(s) with a missing value in either column",
            file=sys.stderr,
        )
    return both[col1].to_numpy(dtype=float), both[col2].to_numpy(dtype=float)


def _cmd_sr(args: argparse.Namespace) -> int:
    from sharpecheck.moments import sample_moments
    from sharpecheck.single import METHODS, min_track_record_length, psr_test, sharpe_ci

    col, x = _read_column(args.csv, args.column)
    if args.percent:
        x = x / 100.0
    m = sample_moments(x)
    rows = []
    for method in METHODS:
        ci = sharpe_ci(x, method, args.level, n_boot=args.n_boot, seed=args.seed)
        rows.append(ci.to_dict())
    psr_o = psr_test(x, args.sr0, variance_at="observed")
    psr_n = psr_test(x, args.sr0, variance_at="null")
    alpha = 1.0 - args.level
    out = {
        "column": col,
        "moments": m.__dict__,
        "intervals": rows,
        "psr_observed_BLdP2012": psr_o.statistic,
        "psr_null_LZL2025": psr_n.statistic,
        "mintrl_observed": min_track_record_length(m.sr, args.sr0, m.g3, m.g4, alpha=alpha),
        "mintrl_null": min_track_record_length(
            m.sr, args.sr0, m.g3, m.g4, alpha=alpha, variance_at="null"
        ),
    }
    if args.json:
        _print_json(out)
        return 0
    print(f"{col}: T = {m.nobs}, per-period SR = {m.sr:.4f} (mean {m.mean:.4g}, sd {m.sd:.4g})")
    print(f"skewness {m.g3:.3f}, kurtosis {m.g4:.3f} (non-excess), lag-1 autocorr {m.rho1:.3f}")
    print(f"\n{args.level * 100:g}% two-sided intervals for the per-period SR:")
    print(f"  {'method':<11} {'lower':>9} {'upper':>9} {'se':>9}")
    for r in rows:
        print(f"  {r['method']:<11} {r['lower']:>9.4f} {r['upper']:>9.4f} {r['se']:>9.4f}")
    print(
        f"\nPSR(SR0 = {args.sr0:g}): {out['psr_observed_BLdP2012']:.4f} (BLdP 2012, observed "
        f"variance), {out['psr_null_LZL2025']:.4f} (LZL 2025, null variance)"
    )
    print(
        f"MinTRL at {args.level * 100:g}%: {out['mintrl_observed']:.1f} (observed), "
        f"{out['mintrl_null']:.1f} (null) periods"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from sharpecheck.compare import jkm_test, lw_boot_test, lw_hac_test

    a, b = _read_pair(args.csv, args.col1, args.col2)
    res = [
        jkm_test(a, b),
        lw_hac_test(a, b, prewhiten=False),
        lw_hac_test(a, b, prewhiten=True),
        lw_boot_test(a, b, block=args.block, n_boot=args.n_boot, seed=args.seed),
    ]
    if args.json:
        _print_json([r.to_dict() for r in res])
        return 0
    d = res[1].details["delta"]
    print(f"SR({args.col1}) - SR({args.col2}) = {d:.4f} per period, T = {a.size}")
    print(f"  {'test':<10} {'statistic':>10} {'p-value':>9}")
    for r in res:
        print(f"  {r.test:<10} {r.statistic:>10.3f} {r.pvalue:>9.4f}")
    bt = res[-1].details
    if "ci_lower" in bt:
        print(
            f"LW bootstrap 95% interval: [{bt['ci_lower']:.4f}, {bt['ci_upper']:.4f}] "
            f"(block {bt['block']}, {bt['n_boot']} resamples)"
        )
    return 0


def _cmd_mc(args: argparse.Namespace) -> int:
    from sharpecheck.montecarlo import report, runner

    if args.action == "run":
        exps = tuple(e.strip() for e in args.experiments.split(",") if e.strip())
        root = runner.run(
            args.config,
            workers=args.workers,
            force_new=args.force_new,
            max_minutes=args.max_minutes,
            experiments=exps,
        )
        print(f"run directory: {root.as_posix()}")
        return 0
    if args.action == "pilot":
        print(json.dumps(runner.pilot(args.config, workers=args.workers), indent=2))
        return 0
    out = report.build_report(args.config, args.out)
    print(f"report written to {out.as_posix()}")
    return 0


def _cmd_data(args: argparse.Namespace) -> int:
    from sharpecheck.portfolio.study import fetch_all

    for name, info in fetch_all(args.config, force=args.force).items():
        print(f"{name}: sha256 {info['sha256'][:16]}..., vintage {info.get('vintage')}")
    return 0


def _cmd_portfolio(args: argparse.Namespace) -> int:
    from sharpecheck.portfolio import study

    if args.action == "run":
        root = study.run(args.config, workers=args.workers)
        print(f"run directory: {root.as_posix()}")
        return 0
    out = study.build_report(args.config, args.out)
    print(f"report written to {out.as_posix()}")
    return 0


def _read_exact_columns(
    path: Path, column: str | None, rf_column: str | None, *, percent: bool
) -> tuple[str, list[Any], list[Any] | None]:
    """Read CSV columns directly as exact ``Fraction``s without intermediate float64 rounding."""
    import csv as _csv
    from fractions import Fraction

    from sharpecheck.ledger import to_fraction

    with path.open(encoding="utf-8", newline="") as fh:
        reader = _csv.DictReader(fh)
        if not reader.fieldnames:
            raise SystemExit(f"empty CSV header in {path}")
        cols = list(reader.fieldnames)
        col = column if column is not None else cols[-1]
        if col not in cols:
            raise SystemExit(f"column {col!r} not found; available: {cols}")
        if rf_column is not None and rf_column not in cols:
            raise SystemExit(f"rf column {rf_column!r} not found; available: {cols}")
        scale = Fraction(1, 100) if percent else Fraction(1)
        r_vals: list[Fraction] = []
        rf_vals: list[Fraction] = []
        for row in reader:
            raw_r = (row.get(col) or "").strip()
            raw_rf = (row.get(rf_column) or "").strip() if rf_column is not None else ""
            if not raw_r or (rf_column is not None and not raw_rf):
                continue
            r_vals.append(to_fraction(raw_r) * scale)
            if rf_column is not None:
                rf_vals.append(to_fraction(raw_rf) * scale)
    if not r_vals:
        raise SystemExit(f"no valid rows found in column {col!r}")
    return col, r_vals, (rf_vals if rf_column is not None else None)


def _cmd_ledger(args: argparse.Namespace) -> int:
    from fractions import Fraction

    from sharpecheck.ledger import (
        audit_conventions,
        audit_ken_french,
        evaluate_returns,
        plot_convention_audit,
        to_fraction,
        write_ken_french_audit,
    )

    if args.action == "metrics":
        col, r_vals, rf_vals = _read_exact_columns(
            args.csv, args.column, args.rf_column, percent=args.percent
        )
        rf_arg: Any = (
            rf_vals
            if rf_vals is not None
            else (to_fraction(args.rf) / 100 if args.percent else to_fraction(args.rf))
        )
        mar_val = to_fraction(args.mar) / 100 if args.percent else to_fraction(args.mar)
        res = evaluate_returns(
            r_vals,
            rf=rf_arg,
            periods_per_year=to_fraction(args.periods_per_year),
            ddof=args.ddof,
            mar=mar_val,
            sharpe_mode=args.sharpe_mode,
            sortino_mode=args.sortino_mode,
        )
        out = {"column": col, **res.to_dict()}
        if args.json:
            _print_json(out)
            return 0
        print(
            f"{col}: T = {res.nobs}, periods/yr = {res.periods_per_year}, "
            f"ddof = {res.ddof}, sharpe = {res.sharpe_mode}, sortino = {res.sortino_mode}"
        )
        print(f"  cumulative return : {float(res.cumulative_return):+.6f} (exact)")
        print(f"  CAGR              : {res.cagr.to_float():+.6f}")
        print(f"  arithmetic mean   : {float(res.arithmetic_mean):+.6f} (exact)")
        print(f"  geometric mean    : {res.geometric_mean.to_float():+.6f}")
        print(f"  annualized vol    : {res.annualized_volatility.to_float():.6f}")
        print(
            f"  Sharpe (ann / pp) : {res.annualized_sharpe.to_float():.6f} / "
            f"{res.sharpe.to_float():.6f}"
        )
        print(
            f"  Sortino (ann / pp): {res.annualized_sortino.to_float():.6f} / "
            f"{res.sortino.to_float():.6f}"
        )
        print(
            f"  max drawdown      : {float(res.drawdown.max_drawdown):.6f} "
            f"(peak {res.drawdown.peak_index} -> trough {res.drawdown.trough_index}, "
            f"recovery {res.drawdown.recovery_index})"
        )
        print(f"  Calmar            : {res.calmar.to_float():.6f}")
        print(f"  Omega             : {res.omega.to_float():.6f}")
        return 0

    if args.ken_french:
        ds_list = tuple(d.strip() for d in args.datasets.split(",") if d.strip())
        kf = audit_ken_french(
            args.data_dir,
            datasets=ds_list,
            section=args.section,
            start=args.start,
            end=args.end,
        )
        if args.out is not None:
            write_ken_french_audit(kf, args.out)
        if args.figure is not None:
            plot_convention_audit(kf, args.figure)
        summary = kf.summary_dict()
        if args.json:
            _print_json(summary)
            return 0
        print(
            f"Ken French convention audit: {summary['n_portfolios']} portfolios, "
            f"T = {summary['nobs']} ({summary['start_month']} to {summary['end_month']})"
        )
        print(f"  {'convention':<26} {'median':>9} {'min':>9} {'max':>9}")
        for conv, stats in summary["conventions"].items():
            print(
                f"  {conv:<26} {stats['rel_diff_pct_median']:+8.2f}% "
                f"{stats['rel_diff_pct_min']:+8.2f}% {stats['rel_diff_pct_max']:+8.2f}%"
            )
        fd = summary["float64_drift_summary"]
        print(
            f"  float64 max drift: {fd['max_abs_ulp']} ULPs "
            f"(rel {fd['max_abs_rel_error']:.3e}, "
            f"${fd['max_abs_dollar_drift_per_million']:.6f} per $1M)"
        )
        return 0

    if args.csv is None:
        raise SystemExit("provide a CSV path or pass --ken-french")
    col, r_vals, rf_vals = _read_exact_columns(
        args.csv, args.column, args.rf_column, percent=args.percent
    )
    rf_arg = (
        rf_vals
        if rf_vals is not None
        else (to_fraction(args.rf) / Fraction(100) if args.percent else to_fraction(args.rf))
    )
    audit = audit_conventions(
        r_vals,
        rf=rf_arg,
        periods_per_year=to_fraction(args.periods_per_year),
        name=col,
    )
    if args.json:
        _print_json(audit.to_dict())
        return 0
    print(f"Convention audit for {col}: T = {audit.nobs}, periods/yr = {audit.periods_per_year}")
    print(f"  {'convention':<26} {'ref':>10} {'alt':>10} {'rel diff':>10}")
    for d in audit.deltas:
        rel_str = (
            f"{100.0 * d.rel_diff.to_float():+9.2f}%" if d.rel_diff.is_defined else "       nan"
        )
        print(
            f"  {d.convention:<26} {d.reference.to_float():>10.4f} "
            f"{d.alternative.to_float():>10.4f} {rel_str}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    handlers = {
        "sr": _cmd_sr,
        "compare": _cmd_compare,
        "mc": _cmd_mc,
        "data": _cmd_data,
        "portfolio": _cmd_portfolio,
        "ledger": _cmd_ledger,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
