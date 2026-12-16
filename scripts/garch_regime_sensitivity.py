"""HAC bandwidth and block-bootstrap sensitivity for GARCH and regime under-coverage.

Investigates the headline surprise in REPORT.md section 2: at SR = 0.3, neither Andrews (1991)
HAC nor cube-root block bootstrap reaches nominal 95% coverage under ``garch-t7`` or ``regime``
even at T = 2,520. Compares:

- HAC bandwidth rules: Andrews (1991), Andrews-Monahan prewhitened, Newey-West (1994)
  (QS and Bartlett, with and without prewhitening), and fixed QS bandwidths
  (T^{1/3}, T^{1/2}, 2 T^{1/2}).
- Circular block bootstrap (``boot_ts``) across block sizes (T^{1/3}, 2 T^{1/3}, T^{1/2},
  2 T^{1/2}) with both the default prewhitened HAC SE and a matched Goetze-Kuensch block SE
  on the original data.

Run:
    uv run python scripts/garch_regime_sensitivity.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sharpecheck.bootstrap import block_se_sr, default_block, sr_tstar
from sharpecheck.checkpoint import worker_limit
from sharpecheck.hac import andrews_bandwidth, long_run_cov, newey_west_bandwidth
from sharpecheck.montecarlo.dgps import simulate
from sharpecheck.montecarlo.report import wilson_interval
from sharpecheck.montecarlo.runner import unit_seed

DEFAULT_SEED = 20261216
DEFAULT_REPS = 1000
DEFAULT_N_BOOT = 499
DEFAULT_LEVEL = 0.95

CELLS: tuple[tuple[str, float, int], ...] = (
    ("garch-t7", 0.3, 250),
    ("garch-t7", 0.3, 1000),
    ("garch-t7", 0.3, 2520),
    ("regime", 0.3, 250),
    ("regime", 0.3, 1000),
    ("regime", 0.3, 2520),
    ("ar1-0.2", 0.3, 2520),
)


def _hac_se_and_bw(
    r: np.ndarray,
    *,
    kernel: str = "qs",
    bandwidth: float | str | None = None,
    prewhiten: bool = False,
) -> tuple[float, float]:
    """Return (se, effective_bandwidth) for a single return series."""
    t = r.size
    mu = float(r.mean())
    gam = float(np.mean(r * r))
    var = gam - mu * mu
    if not var > 0:
        return math.nan, math.nan
    grad = np.array([gam / var**1.5, -mu / (2 * var**1.5)])
    y = np.column_stack([r - mu, r * r - gam])
    if isinstance(bandwidth, (int, float)):
        bw = float(bandwidth)
    elif bandwidth == "newey_west":
        bw = newey_west_bandwidth(y, kernel)  # type: ignore[arg-type]
    else:
        bw = andrews_bandwidth(y, kernel)  # type: ignore[arg-type]
    try:
        psi = long_run_cov(
            y,
            kernel,  # type: ignore[arg-type]
            bandwidth=bandwidth,  # type: ignore[arg-type]
            prewhiten=prewhiten,
            dof_adjust=2,
        )
    except np.linalg.LinAlgError:
        return math.nan, bw
    q = float(grad @ psi @ grad)
    if not (math.isfinite(q) and q > 0):
        return math.nan, bw
    return math.sqrt(q / t), bw


def _block_sizes(t: int) -> dict[str, int]:
    cbrt = default_block(t)
    sqrt_t = max(2, round(math.sqrt(t)))
    return {
        "cbrt": cbrt,
        "2cbrt": min(t // 2, 2 * cbrt),
        "sqrt": min(t // 2, sqrt_t),
        "2sqrt": min(t // 2, round(2 * math.sqrt(t))),
    }


def run_cell(
    dgp: str,
    sr: float,
    nobs: int,
    *,
    reps: int = DEFAULT_REPS,
    n_boot: int = DEFAULT_N_BOOT,
    level: float = DEFAULT_LEVEL,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Run all HAC and bootstrap sensitivity variants on one (dgp, sr, T) cell."""
    t0 = time.perf_counter()
    uid = f"sensitivity|{dgp}|sr={sr}|T={nobs}"
    rng = np.random.default_rng(unit_seed(seed, uid))
    x = simulate(dgp, sr, nobs, reps, rng)  # type: ignore[arg-type]
    boot_rng = np.random.default_rng(rng.integers(2**63))

    mu = x.mean(axis=1)
    sd = x.std(axis=1)
    sr_hat = mu / sd
    emp_sd = float(np.std(sr_hat, ddof=1))
    z2 = float(stats.norm.ppf(1 - (1 - level) / 2))

    blks = _block_sizes(nobs)
    hac_specs: list[tuple[str, str, float | str | None, bool]] = [
        ("hac_andrews", "qs", "andrews", False),
        ("hac_pw_andrews", "qs", "andrews", True),
        ("hac_nw94", "qs", "newey_west", False),
        ("hac_pw_nw94", "qs", "newey_west", True),
        ("hac_bartlett_nw94", "bartlett", "newey_west", False),
        ("hac_bw_cbrt", "qs", float(blks["cbrt"]), False),
        ("hac_bw_sqrt", "qs", float(blks["sqrt"]), False),
        ("hac_bw_2sqrt", "qs", float(blks["2sqrt"]), False),
    ]

    rows: list[dict[str, Any]] = []
    se_pw_andrews = np.full(reps, np.nan)

    for name, kernel, bw_spec, pw in hac_specs:
        ses = np.full(reps, np.nan)
        bws = np.full(reps, np.nan)
        for i in range(reps):
            ses[i], bws[i] = _hac_se_and_bw(x[i], kernel=kernel, bandwidth=bw_spec, prewhiten=pw)
        if name == "hac_pw_andrews":
            se_pw_andrews = ses
        ok = np.isfinite(ses) & (ses > 0) & np.isfinite(sr_hat)
        lo = np.where(ok, sr_hat - z2 * ses, np.nan)
        hi = np.where(ok, sr_hat + z2 * ses, np.nan)
        cov_k = int(np.sum(ok & (lo <= sr) & (sr <= hi)))
        cov_lo, cov_hi = wilson_interval(cov_k, reps)
        mean_se = float(np.nanmean(ses[ok])) if ok.any() else math.nan
        rows.append(
            {
                "dgp": dgp,
                "sr": sr,
                "nobs": nobs,
                "family": "hac",
                "variant": name,
                "param": float(np.nanmean(bws)),
                "reps": reps,
                "coverage": cov_k / reps,
                "coverage_lo": cov_lo,
                "coverage_hi": cov_hi,
                "mean_se": mean_se,
                "empirical_sd": emp_sd,
                "se_ratio": mean_se / emp_sd if emp_sd > 0 else math.nan,
                "mean_width": float(np.nanmean((hi - lo)[ok])) if ok.any() else math.nan,
                "nan": int(np.sum(~ok)),
                "seconds": round(time.perf_counter() - t0, 2),
            }
        )

    for b_label, blk in blks.items():
        q2 = np.full(reps, np.nan)
        se_blk = np.full(reps, np.nan)
        for i in range(reps):
            if not np.isfinite(sr_hat[i]):
                continue
            ts = sr_tstar(x[i], blk, n_boot, boot_rng, float(sr_hat[i]))
            ts = ts[np.isfinite(ts)]
            if ts.size == 0:
                continue
            q2[i] = float(np.quantile(np.abs(ts), level))
            se_blk[i] = block_se_sr(x[i], blk)

        for variant_prefix, se_vec in (
            ("boot_ts_hacse", se_pw_andrews),
            ("boot_ts_blockse", se_blk),
        ):
            ok = np.isfinite(q2) & np.isfinite(se_vec) & (se_vec > 0) & np.isfinite(sr_hat)
            lo = np.where(ok, sr_hat - q2 * se_vec, np.nan)
            hi = np.where(ok, sr_hat + q2 * se_vec, np.nan)
            cov_k = int(np.sum(ok & (lo <= sr) & (sr <= hi)))
            cov_lo, cov_hi = wilson_interval(cov_k, reps)
            mean_se = float(np.nanmean(se_vec[ok])) if ok.any() else math.nan
            rows.append(
                {
                    "dgp": dgp,
                    "sr": sr,
                    "nobs": nobs,
                    "family": "boot_ts",
                    "variant": f"{variant_prefix}_{b_label}",
                    "param": float(blk),
                    "reps": reps,
                    "coverage": cov_k / reps,
                    "coverage_lo": cov_lo,
                    "coverage_hi": cov_hi,
                    "mean_se": mean_se,
                    "empirical_sd": emp_sd,
                    "se_ratio": mean_se / emp_sd if emp_sd > 0 else math.nan,
                    "mean_width": float(np.nanmean((hi - lo)[ok])) if ok.any() else math.nan,
                    "nan": int(np.sum(~ok)),
                    "seconds": round(time.perf_counter() - t0, 2),
                }
            )
    return rows


def _work(args: tuple[str, float, int, int, int, float, int]) -> list[dict[str, Any]]:
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    dgp, sr, nobs, reps, n_boot, level, seed = args
    return run_cell(dgp, sr, nobs, reps=reps, n_boot=n_boot, level=level, seed=seed)


def make_plot(df: pd.DataFrame, path: Path) -> bool:
    """Two-panel figure comparing HAC bandwidth rules and Boot-TS block sizes at T=2,520."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
    except ImportError:  # pragma: no cover
        return False

    sub = df[(df["nobs"] == 2520) & (df["dgp"].isin(["garch-t7", "regime"]))].copy()
    if sub.empty:
        return False

    variant_order = [
        ("hac_andrews", "HAC QS (Andrews)"),
        ("hac_pw_andrews", "HAC-PW QS (Andrews)"),
        ("hac_nw94", "HAC QS (NW 1994)"),
        ("hac_pw_nw94", "HAC-PW QS (NW 1994)"),
        ("hac_bartlett_nw94", "HAC Bartlett (NW 1994)"),
        ("hac_bw_cbrt", r"HAC QS ($S_T = T^{1/3}$)"),
        ("hac_bw_sqrt", r"HAC QS ($S_T = T^{1/2}$)"),
        ("hac_bw_2sqrt", r"HAC QS ($S_T = 2T^{1/2}$)"),
        ("boot_ts_hacse_cbrt", r"Boot-TS HAC-SE ($b = T^{1/3}$)"),
        ("boot_ts_hacse_sqrt", r"Boot-TS HAC-SE ($b = T^{1/2}$)"),
        ("boot_ts_hacse_2sqrt", r"Boot-TS HAC-SE ($b = 2T^{1/2}$)"),
        ("boot_ts_blockse_cbrt", r"Boot-TS Block-SE ($b = T^{1/3}$)"),
        ("boot_ts_blockse_sqrt", r"Boot-TS Block-SE ($b = T^{1/2}$)"),
        ("boot_ts_blockse_2sqrt", r"Boot-TS Block-SE ($b = 2T^{1/2}$)"),
    ]
    present = set(sub["variant"])
    items = [(v, lab) for v, lab in variant_order if v in present]
    dgps = [
        ("garch-t7", r"GARCH(1,1)-$t_7$ (SR = 0.3, T = 2,520)"),
        ("regime", "Regime switch (SR = 0.3, T = 2,520)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True, facecolor="#fcfcfb")
    y_pos = np.arange(len(items))[::-1]
    lookup = {(str(r["dgp"]), str(r["variant"])): r for r in sub.to_dict("records")}

    for ax, (dgp, title) in zip(axes, dgps, strict=True):
        ax.set_facecolor("#fcfcfb")
        ax.axvline(0.95, color="#555550", linestyle="--", linewidth=1.1, zorder=1)
        ax.axvline(0.93, color="#c83737", linestyle=":", linewidth=0.9, alpha=0.7, zorder=1)
        ax.axhline(len(items) - 8.5, color="#d0d0ca", linewidth=0.8, zorder=0)
        for idx, (var, _) in enumerate(items):
            row = lookup.get((dgp, var))
            if row is None:
                continue
            y = float(y_pos[idx])
            cov = float(row["coverage"])
            lo = float(row["coverage_lo"])
            hi = float(row["coverage_hi"])
            color = (
                "#1c5496"
                if row["family"] == "hac"
                else ("#d95f02" if "hacse" in var else "#1b7837")
            )
            ax.errorbar(
                cov,
                y,
                xerr=[[max(0.0, cov - lo)], [max(0.0, hi - cov)]],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1.4,
                capsize=2.6,
                markersize=5.4,
                zorder=4,
            )
            ax.text(
                hi + 0.005,
                y,
                f"{100 * cov:.1f}%",
                va="center",
                ha="left",
                fontsize=7.8,
                color="#222220",
            )
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlim(0.74, 1.01)
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.set_xlabel("Two-sided 95% CI coverage", fontsize=8.8, color="#333330")
        ax.grid(axis="x", color="#e4e4de", linewidth=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#b8b8b2")
        ax.spines["bottom"].set_color("#b8b8b2")

    axes[0].set_yticks(y_pos, [lab for _, lab in items], fontsize=8.4)
    reps = int(sub["reps"].max())
    fig.suptitle(
        "HAC Bandwidth & Block-Bootstrap Sensitivity Under GARCH and Regime Switching",
        fontsize=12.0,
        fontweight="bold",
        color="#1a1a18",
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        f"R = {reps:,} replications per cell (95% Wilson CIs)  ·  "
        "Blue: HAC  ·  Orange: Boot-TS (HAC SE)  ·  Green: Boot-TS (matched block SE)",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#4a4a46",
    )
    fig.subplots_adjust(top=0.85, bottom=0.11, left=0.23, right=0.97, wspace=0.08)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=Path("results/sensitivity"))
    args = parser.parse_args()

    w = max(1, min(args.workers, worker_limit()))
    t0 = time.perf_counter()
    tasks = [
        (dgp, sr, nobs, args.reps, args.n_boot, DEFAULT_LEVEL, args.seed) for dgp, sr, nobs in CELLS
    ]
    all_rows: list[dict[str, Any]] = []
    if w == 1:
        for task in tasks:
            all_rows.extend(_work(task))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=w) as ex:
            for res in ex.map(_work, tasks):
                all_rows.extend(res)

    wall = round(time.perf_counter() - t0, 1)
    df = (
        pd.DataFrame(all_rows)
        .sort_values(["dgp", "nobs", "family", "variant"])
        .reset_index(drop=True)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "garch_regime_sensitivity.csv", index=False, float_format="%.6g")
    plotted = make_plot(df, args.out_dir / "garch_regime_sensitivity.png")

    summary = {
        "seed": args.seed,
        "reps": args.reps,
        "n_boot": args.n_boot,
        "level": DEFAULT_LEVEL,
        "workers": w,
        "wall_seconds": wall,
        "plot": plotted,
        "cells": [{"dgp": d, "sr": s, "nobs": t} for d, s, t in CELLS],
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"sensitivity written to {args.out_dir} in {wall}s ({len(df)} rows)")


if __name__ == "__main__":
    main()
