"""Monte Carlo report: tables with Wilson intervals and the coverage heatmap (M6). DESIGN 6.5.

Read-only on the run directory; writes ``results/<name>/`` (CSV, JSON summary, PNG
heatmap when matplotlib is available). Fails cleanly when the run is not finished.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sharpecheck.checkpoint import UnitStore, config_hash
from sharpecheck.multiple import holm

#: Ledoit and Wolf (2008) Table 1, nominal 1%, 5%, and 10%, T = 120, 5000 replications (percent).
#: Columns: JKM, HAC, HACPW, Boot-IID, Boot-TS (calibrated block size).
LW_TABLE1: dict[float, dict[str, dict[str, float]]] = {
    0.01: {
        "normal-iid": {"jkm": 1.2, "hac": 1.2, "hac_pw": 1.2, "boot_iid": 1.1, "boot_ts": 1.0},
        "t6-iid": {"jkm": 3.5, "hac": 1.9, "hac_pw": 2.1, "boot_iid": 1.4, "boot_ts": 1.3},
        "normal-garch": {"jkm": 1.7, "hac": 1.8, "hac_pw": 1.8, "boot_iid": 1.5, "boot_ts": 1.1},
        "t6-garch": {"jkm": 1.8, "hac": 2.0, "hac_pw": 2.0, "boot_iid": 1.6, "boot_ts": 1.2},
        "normal-var": {"jkm": 2.5, "hac": 2.2, "hac_pw": 1.8, "boot_iid": 2.7, "boot_ts": 1.2},
        "t6-var": {"jkm": 6.4, "hac": 2.6, "hac_pw": 2.2, "boot_iid": 1.8, "boot_ts": 1.1},
    },
    0.05: {
        "normal-iid": {"jkm": 5.0, "hac": 5.3, "hac_pw": 5.4, "boot_iid": 4.9, "boot_ts": 4.8},
        "t6-iid": {"jkm": 10.7, "hac": 6.7, "hac_pw": 6.9, "boot_iid": 5.2, "boot_ts": 5.0},
        "normal-garch": {"jkm": 7.2, "hac": 7.1, "hac_pw": 7.2, "boot_iid": 6.0, "boot_ts": 5.5},
        "t6-garch": {"jkm": 7.4, "hac": 7.7, "hac_pw": 7.5, "boot_iid": 6.9, "boot_ts": 5.7},
        "normal-var": {"jkm": 9.5, "hac": 6.9, "hac_pw": 6.1, "boot_iid": 8.5, "boot_ts": 5.0},
        "t6-var": {"jkm": 14.5, "hac": 7.9, "hac_pw": 7.3, "boot_iid": 7.3, "boot_ts": 5.1},
    },
    0.10: {
        "normal-iid": {"jkm": 10.3, "hac": 10.3, "hac_pw": 10.7, "boot_iid": 10.1, "boot_ts": 9.6},
        "t6-iid": {"jkm": 17.9, "hac": 12.4, "hac_pw": 12.5, "boot_iid": 10.3, "boot_ts": 9.9},
        "normal-garch": {
            "jkm": 12.8,
            "hac": 12.5,
            "hac_pw": 12.3,
            "boot_iid": 12.4,
            "boot_ts": 10.5,
        },
        "t6-garch": {"jkm": 13.7, "hac": 13.3, "hac_pw": 13.1, "boot_iid": 13.1, "boot_ts": 11.1},
        "normal-var": {"jkm": 15.6, "hac": 12.4, "hac_pw": 10.8, "boot_iid": 15.6, "boot_ts": 9.7},
        "t6-var": {"jkm": 22.5, "hac": 13.3, "hac_pw": 12.0, "boot_iid": 13.3, "boot_ts": 9.8},
    },
}
LW_TABLE1_5PCT: dict[str, dict[str, float]] = LW_TABLE1[0.05]
LW_REPS = 5000

UNDER_MATERIAL = 0.93
OVER_MATERIAL = 0.97


def wilson_interval(successes: int, trials: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials <= 0:
        return math.nan, math.nan
    if not 0 <= successes <= trials:
        raise ValueError("successes must be in [0, trials]")
    z = float(stats.norm.ppf(1 - (1 - level) / 2))
    p = successes / trials
    den = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / den
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / den
    lo = 0.0 if successes == 0 else max(0.0, centre - half)
    hi = 1.0 if successes == trials else min(1.0, centre + half)
    return lo, hi


def _rate(k: int, n: int, prefix: str) -> dict[str, float]:
    lo, hi = wilson_interval(k, n)
    return {prefix: k / n if n else math.nan, f"{prefix}_lo": lo, f"{prefix}_hi": hi}


def _load(config_path: Path) -> tuple[dict[str, Any], UnitStore, list[tuple[str, dict[str, Any]]]]:
    from sharpecheck.montecarlo.runner import build_units, load_config, run_dir

    cfg = load_config(config_path)
    store = UnitStore(run_dir(cfg), config_hash(cfg), read_only=True)
    units = build_units(cfg)
    missing = [u for u, _ in units if not store.done(u)]
    if missing:
        raise RuntimeError(
            f"run not finished: {len(missing)} of {len(units)} units missing (e.g. {missing[0]})"
        )
    return cfg, store, units


def coverage_table(
    store: UnitStore, units: list[tuple[str, dict[str, Any]]], *, level: float = 0.95
) -> pd.DataFrame:
    """One row per (dgp, sr, T, method) with coverage, one-sided size, widths and flags."""
    under_material = level - 0.02
    over_material = level + 0.02
    agg: dict[tuple[Any, ...], dict[str, float]] = {}
    psr: dict[tuple[Any, ...], dict[str, float]] = {}
    fallback: dict[tuple[Any, ...], int] = {}
    for uid, a in units:
        if a["experiment"] != "coverage":
            continue
        rec = store.read(uid)
        cell = (a["dgp"], a["sr"], a["nobs"])
        fallback[cell] = fallback.get(cell, 0) + int(rec.get("nct_fallback", 0))
        for m, c in rec["methods"].items():
            acc = agg.setdefault((*cell, m), {})
            for k, v in c.items():
                acc[k] = acc.get(k, 0) + v
        for conv, c in rec["psr"].items():
            acc = psr.setdefault((*cell, f"psr_{conv}"), {})
            for k, v in c.items():
                acc[k] = acc.get(k, 0) + v
    rows = []
    for (dgp, sr, t, m), c in agg.items():
        n = int(c["n"])
        row: dict[str, Any] = {"dgp": dgp, "sr": sr, "nobs": t, "method": m, "reps": n}
        row.update(_rate(int(c["cover"]), n, "coverage"))
        row["miss_low"] = c["miss_low"] / n
        row["miss_high"] = c["miss_high"] / n
        row.update(_rate(int(c["lower_viol"]), n, "onesided_size"))
        row["nan"] = int(c["nan"])
        # exact_nct bounds that fell back to the normal approximation (of 3 per replication)
        row["fallback_bounds"] = fallback.get((dgp, sr, t), 0) if m == "exact_nct" else 0
        ok = n - c["nan"]
        row["mean_width"] = c["width_sum"] / ok if ok else math.nan
        row["mean_width_ratio_vs_iid"] = c["ratio_sum"] / c["ratio_n"] if c["ratio_n"] else math.nan
        row["p_under"] = float(stats.binom.cdf(int(c["cover"]), n, level))
        row["p_over"] = float(stats.binom.sf(int(c["cover"]) - 1, n, level))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["p_under_holm"] = holm(df["p_under"].to_numpy())
    df["p_over_holm"] = holm(df["p_over"].to_numpy())
    df["flag_under"] = (df["p_under_holm"] < 0.05) & (df["coverage"] < under_material)
    df["flag_over"] = (df["p_over_holm"] < 0.05) & (df["coverage"] > over_material)
    psr_rows = []
    for (dgp, sr, t, m), c in psr.items():
        n = int(c["n"])
        r: dict[str, Any] = {"dgp": dgp, "sr": sr, "nobs": t, "method": m, "reps": n}
        r.update(_rate(int(c["reject"]), n, "onesided_size"))
        r["nan"] = int(c["nan"])
        psr_rows.append(r)
    df.attrs["psr"] = pd.DataFrame(psr_rows)
    return df.sort_values(["dgp", "sr", "nobs", "method"]).reset_index(drop=True)


def onesided_table(cov: pd.DataFrame) -> pd.DataFrame:
    """One-sided 95% lower-bound violation rates (size of H0: SR <= SR_true), incl. PSR."""
    a = cov[
        [
            "dgp",
            "sr",
            "nobs",
            "method",
            "reps",
            "onesided_size",
            "onesided_size_lo",
            "onesided_size_hi",
            "nan",
        ]
    ]
    b: pd.DataFrame = cov.attrs["psr"]
    out = pd.concat([a, b], ignore_index=True)
    return out.sort_values(["dgp", "sr", "nobs", "method"]).reset_index(drop=True)


def difference_table(store: UnitStore, units: list[tuple[str, dict[str, Any]]]) -> pd.DataFrame:
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for uid, a in units:
        if a["experiment"] != "difference":
            continue
        rec = store.read(uid)
        for m, c in rec["methods"].items():
            acc = agg.setdefault((a["dgp"], m), {"n": 0, "nan": 0, "reject": {}})
            acc["n"] += c["n"]
            acc["nan"] += c["nan"]
            for al, k in c["reject"].items():
                acc["reject"][al] = acc["reject"].get(al, 0) + k
    rows = []
    for (dgp, m), c in agg.items():
        for al, k in c["reject"].items():
            row: dict[str, Any] = {"dgp": dgp, "method": m, "alpha": float(al), "reps": c["n"]}
            row.update(_rate(int(k), int(c["n"]), "rejection_rate"))
            row["nan"] = c["nan"]
            lw_key = "boot_ts" if m.startswith("boot_ts") else m
            al_f = float(al)
            lw_table = next(
                (tbl for ref_al, tbl in LW_TABLE1.items() if abs(al_f - ref_al) < 1e-12),
                None,
            )
            lw = lw_table.get(dgp, {}).get(lw_key) if lw_table is not None else None
            if lw is not None:
                ours = k / c["n"]
                p = (ours + lw / 100) / 2
                tol = 3 * math.sqrt(p * (1 - p) * (1 / c["n"] + 1 / LW_REPS))
                row["lw2008"] = lw / 100
                row["agree_tol"] = tol
                row["agree"] = bool(abs(ours - lw / 100) <= tol)
                row["note"] = (
                    "LW Boot-TS used a calibrated block; ours is fixed"
                    if lw_key == "boot_ts"
                    else ""
                )
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["dgp", "method", "alpha"]).reset_index(drop=True)


def dsr_table(store: UnitStore, units: list[tuple[str, dict[str, Any]]]) -> pd.DataFrame:
    agg: dict[tuple[Any, ...], dict[str, float]] = {}
    imp: dict[tuple[Any, ...], list[float]] = {}
    for uid, a in units:
        if a["experiment"] != "dsr":
            continue
        rec = store.read(uid)
        cell = (a["n_trials"], a["rho"], a["nobs"], a["dist"])
        imp.setdefault(cell, []).append(float(rec["implied_n_mean"]) * a["reps"])
        imp.setdefault((*cell, "n"), []).append(a["reps"])
        for r, c in rec["rules"].items():
            acc = agg.setdefault((*cell, r), {})
            for k, v in c.items():
                acc[k] = acc.get(k, 0) + v
    rows = []
    for (n_t, rho, t, dist, rule), c in agg.items():
        cell = (n_t, rho, t, dist)
        row: dict[str, Any] = {
            "n_trials": n_t,
            "rho": rho,
            "nobs": t,
            "dist": dist,
            "rule": rule,
            "reps": int(c["n"]),
        }
        row.update(_rate(int(c["reject"]), int(c["n"]), "fwer"))
        row["nan"] = int(c["nan"])
        row["implied_n_mean"] = sum(imp[cell]) / sum(imp[(*cell, "n")])
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values(["n_trials", "rho", "nobs", "dist", "rule"])
        .reset_index(drop=True)
    )


def variance_table(store: UnitStore, units: list[tuple[str, dict[str, Any]]]) -> pd.DataFrame:
    """Empirical ``T Var(SR_hat)`` and bias per coverage cell next to the iid formulas.

    ``V_mertens`` and ``V_ar1`` are evaluated at the population moments, so a gap between
    them and the empirical value is dependence the formula does not model.
    """
    from sharpecheck.montecarlo.dgps import population_moments
    from sharpecheck.single import sr_variance

    acc: dict[tuple[Any, ...], list[float]] = {}
    for uid, a in units:
        if a["experiment"] != "coverage":
            continue
        s = store.read(uid)["sr_hat"]
        v = acc.setdefault((a["dgp"], a["sr"], a["nobs"]), [0.0, 0.0, 0.0])
        v[0] += s["n"]
        v[1] += s["sum"]
        v[2] += s["sumsq"]
    rows = []
    for (dgp, sr, t), (n, sm, ss) in acc.items():
        pm = population_moments(dgp, sr)
        mean = sm / n
        rows.append(
            {
                "dgp": dgp,
                "sr": sr,
                "nobs": t,
                "reps": int(n),
                "mean_sr_hat": mean,
                "bias": mean - sr,
                "T_var_empirical": (ss / n - mean * mean) * t,
                "V_iid_normal": 1 + sr * sr / 2,
                "V_mertens": sr_variance(sr, 1, pm.g3, pm.g4),
                "V_ar1": sr_variance(sr, 1, pm.g3, pm.g4, pm.rho1),
            }
        )
    return pd.DataFrame(rows).sort_values(["dgp", "sr", "nobs"]).reset_index(drop=True)


_DGP_LABELS: dict[str, str] = {
    "normal": "Normal",
    "t5": "Student $t_5$",
    "garch-t7": "GARCH(1,1)-$t_7$",
    "ar1-0.2": r"AR(1) ($\phi$=0.2)",
    "regime": "Regime switch",
    "crash": "Crash mixture",
}

_PAIR_DGP_LABELS: dict[str, str] = {
    "normal-iid": "Normal-IID",
    "t6-iid": "$t_6$-IID",
    "normal-garch": "Normal-GARCH",
    "t6-garch": "$t_6$-GARCH",
    "normal-var": "Normal-VAR",
    "t6-var": "$t_6$-VAR",
}

_DIFF_METHOD_ORDER: tuple[str, ...] = (
    "jkm",
    "hac",
    "hac_pw",
    "boot_iid",
    "boot_ts_b1",
    "boot_ts_b2",
    "boot_ts_b4",
    "boot_ts_b6",
    "boot_ts_b8",
    "boot_ts_b10",
)


def _diff_method_label(method: str) -> str:
    labels = {
        "jkm": "JKM",
        "hac": "LW HAC",
        "hac_pw": "LW HAC-PW",
        "boot_iid": "Boot-IID",
    }
    if method in labels:
        return labels[method]
    if method.startswith("boot_ts_b"):
        return f"Boot-TS (b={method.rsplit('_b', 1)[1]})"
    return method


def heatmap(cov: pd.DataFrame, path: Path, *, level: float = 0.95) -> bool:
    """Coverage heatmap: rows method, columns dgp x sr, one panel per T. Returns success."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
        from matplotlib.ticker import PercentFormatter
    except ImportError:  # pragma: no cover - optional dependency
        return False
    from sharpecheck.montecarlo.dgps import DGPS
    from sharpecheck.montecarlo.runner import COVERAGE_METHODS

    cmap = LinearSegmentedColormap.from_list(
        "cov", ["#c83737", "#e89a8c", "#f3f2ee", "#84b4e6", "#2368be"]
    )
    vmin, vmax = max(0.0, level - 0.15), 1.0
    norm = TwoSlopeNorm(vmin=vmin, vcenter=level, vmax=vmax)
    methods = [m for m in COVERAGE_METHODS if m in set(cov["method"])]
    present = set(cov["dgp"])
    dgps = [d for d in DGPS if d in present]
    srs = sorted(set(cov["sr"]))
    cols = [(d, s) for d in dgps for s in srs]
    ts = sorted(set(cov["nobs"]))
    fig_h = 1.65 * len(ts) + 1.35
    fig = plt.figure(figsize=(13.2, fig_h), facecolor="#fcfcfb")
    gs = fig.add_gridspec(
        len(ts),
        2,
        width_ratios=[1.0, 0.018],
        wspace=0.055,
        hspace=0.14,
        left=0.085,
        right=0.925,
        top=0.86 if len(ts) >= 4 else 0.77,
        bottom=0.065 if len(ts) >= 4 else 0.14,
    )
    axes = [fig.add_subplot(gs[r, 0]) for r in range(len(ts))]
    cax = fig.add_subplot(gs[:, 1])
    idx = cov.set_index(["dgp", "sr", "nobs", "method"])
    im = None
    for r_i, (ax, t) in enumerate(zip(axes, ts, strict=True)):
        z = np.full((len(methods), len(cols)), np.nan)
        flag = np.zeros_like(z, dtype=bool)
        for i, m in enumerate(methods):
            for j, (d, s) in enumerate(cols):
                key = (d, s, t, m)
                if key in idx.index:
                    z[i, j] = idx.loc[key, "coverage"]
                    flag[i, j] = bool(idx.loc[key, "flag_under"])
        im = ax.imshow(np.clip(z, vmin, vmax), cmap=cmap, norm=norm, aspect="auto")
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                val = z[i, j]
                if np.isfinite(val):
                    txt = f"{100 * val:.0f}" + ("*" if flag[i, j] else "")
                    dark_bg = val < level - 0.095 or val > level + 0.032
                    ax.text(
                        j,
                        i,
                        txt,
                        ha="center",
                        va="center",
                        fontsize=7.6,
                        fontweight="bold" if flag[i, j] else "normal",
                        color="#ffffff" if dark_bg else "#222220",
                    )
        ax.set_yticks(range(len(methods)), methods, fontsize=8.2, color="#222220")
        ax.yaxis.set_label_position("right")
        ax.set_ylabel(
            f"T = {t:,}",
            rotation=270,
            labelpad=14,
            fontsize=9.2,
            fontweight="bold",
            color="#222220",
        )
        if r_i == 0:
            for g_i, d in enumerate(dgps):
                center = g_i * len(srs) + (len(srs) - 1) / 2.0
                ax.text(
                    center,
                    1.08,
                    _DGP_LABELS.get(d, d),
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=9.0,
                    fontweight="bold",
                    color="#222220",
                )
        if r_i == len(ts) - 1:
            ax.set_xticks(
                range(len(cols)),
                [f"SR={s:g}" for _, s in cols],
                fontsize=7.6,
                color="#333330",
            )
        else:
            ax.set_xticks([])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(cols), len(srs)), minor=True)
        ax.grid(which="minor", axis="x", color="#fcfcfb", linewidth=2.6)
    reps_min = int(cov["reps"].min())
    reps_max = int(cov["reps"].max())
    rep_str = (
        f"R = {reps_max:,} replications per cell (all methods)"
        if reps_min == reps_max
        else f"R = {reps_max:,} per cell (boot_ts: {reps_min:,})"
    )
    under_pct = round(100 * (level - 0.02))
    fig.suptitle(
        f"Two-sided {level * 100:g}% Confidence Interval Coverage (%) Across Return Processes",
        fontsize=12.5,
        fontweight="bold",
        color="#1a1a18",
        y=0.968 if len(ts) >= 4 else 0.96,
    )
    fig.text(
        0.5,
        0.928 if len(ts) >= 4 else 0.87,
        f"{rep_str}  ·  * = Holm-significant under-coverage and below {under_pct}%",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#4a4a46",
    )
    if im is not None:
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Empirical coverage", fontsize=9.0, color="#222220", labelpad=8)
        ticks = [vmin, vmin + 0.05, vmin + 0.10, level, vmax]
        cb.set_ticks(ticks)
        cb.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        cb.ax.tick_params(labelsize=8.2, colors="#222220")
        cb.outline.set_linewidth(0.6)
        cb.outline.set_edgecolor("#b0b0aa")
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return True


def difference_plot(dif: pd.DataFrame, path: Path) -> bool:
    """Ledoit-Wolf (2008) Table 1 replication at 5%: our rates with 95% Wilson CIs vs LW."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
    except ImportError:  # pragma: no cover - optional dependency
        return False
    from sharpecheck.montecarlo.dgps import PAIR_DGPS

    sub = dif[np.isclose(dif["alpha"], 0.05)].copy()
    if sub.empty:
        return False
    present_dgps = set(sub["dgp"])
    dgps = [d for d in PAIR_DGPS if d in present_dgps]
    present_methods = set(sub["method"])
    methods = [m for m in _DIFF_METHOD_ORDER if m in present_methods]
    if not dgps or not methods:
        return False
    ncols = min(3, len(dgps))
    nrows = math.ceil(len(dgps) / ncols)
    fig, axes_arr = plt.subplots(
        nrows,
        ncols,
        figsize=(4.1 * ncols + 0.7, 3.0 * nrows + 1.15),
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor="#fcfcfb",
    )
    xmax = max(0.172, float(sub["rejection_rate_hi"].max()) + 0.032)
    if "lw2008" in sub:
        lw_max = float(sub["lw2008"].dropna().max()) if sub["lw2008"].notna().any() else 0.0
        xmax = max(xmax, lw_max + 0.030)
    y_pos = np.arange(len(methods))[::-1]
    lookup: dict[tuple[str, str], dict[Any, Any]] = {
        (str(rec["dgp"]), str(rec["method"])): rec for rec in sub.to_dict("records")
    }
    for p_i, dgp in enumerate(dgps):
        ax = axes_arr[p_i // ncols, p_i % ncols]
        ax.set_facecolor("#fcfcfb")
        ax.axvspan(0.04, 0.06, color="#eaf0f6", alpha=0.85, zorder=0)
        ax.axvline(0.05, color="#555550", linestyle="--", linewidth=1.1, zorder=1)
        for m_i, m in enumerate(methods):
            row = lookup.get((dgp, m))
            if row is None:
                continue
            y = float(y_pos[m_i])
            rate = float(row["rejection_rate"])
            lo = float(row["rejection_rate_lo"])
            hi = float(row["rejection_rate_hi"])
            ax.errorbar(
                rate,
                y,
                xerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]],
                fmt="o",
                color="#1c5496",
                ecolor="#1c5496",
                elinewidth=1.4,
                capsize=2.8,
                markersize=5.6,
                zorder=4,
                label="sharpecheck (95% Wilson CI)" if p_i == 0 and m_i == 0 else None,
            )
            lw_raw = row.get("lw2008")
            lw_val = float(lw_raw) if lw_raw is not None and pd.notna(lw_raw) else None
            if lw_val is not None:
                ax.scatter(
                    [lw_val],
                    [y],
                    marker="D",
                    s=36,
                    facecolors="white",
                    edgecolors="#d95f02",
                    linewidths=1.5,
                    zorder=5,
                    label="Ledoit & Wolf (2008) Table 1" if p_i == 0 and m_i == 0 else None,
                )
            txt_x = max(hi, lw_val if lw_val is not None else hi) + 0.0045
            ax.text(
                txt_x,
                y,
                f"{100 * rate:.1f}%",
                va="center",
                ha="left",
                fontsize=7.6,
                color="#2c2c2a",
            )
        ax.set_title(_PAIR_DGP_LABELS.get(dgp, dgp), fontsize=10.0, fontweight="bold", pad=6)
        ax.set_yticks(y_pos, [_diff_method_label(m) for m in methods], fontsize=8.4)
        ax.set_xlim(0.0, xmax)
        ax.set_ylim(-0.65, len(methods) - 0.35)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.tick_params(axis="both", labelsize=8.2, colors="#2c2c2a")
        ax.grid(axis="x", color="#e4e4de", linewidth=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#b8b8b2")
        ax.spines["bottom"].set_color("#b8b8b2")
        if p_i // ncols == nrows - 1:
            ax.set_xlabel("Empirical rejection rate (nominal 5%)", fontsize=8.6, color="#333330")
    for p_i in range(len(dgps), nrows * ncols):
        axes_arr[p_i // ncols, p_i % ncols].set_visible(False)
    reps = int(sub["reps"].max())
    agree_str = ""
    if "agree" in sub and sub["agree"].notna().any():
        ag = sub.dropna(subset=["agree"])
        agree_str = f"  ·  {int(ag['agree'].sum())}/{len(ag)} entries agree within 3 SE"
    fig.suptitle(
        "Ledoit–Wolf (2008) Table 1 Size Replication (T = 120, α = 5%)",
        fontsize=12.0,
        fontweight="bold",
        color="#1a1a18",
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        f"R = {reps:,} replications per DGP{agree_str} (LW Boot-TS uses calibrated block)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#4a4a46",
    )
    handles, labels = axes_arr[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.895),
            ncol=2,
            frameon=False,
            fontsize=8.6,
        )
    fig.subplots_adjust(top=0.81, bottom=0.09, left=0.11, right=0.98, hspace=0.30, wspace=0.14)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return True


def dsr_plot(dsr: pd.DataFrame, path: Path) -> bool:
    """DSR experiment: FWER across correlated trials and decision rules at nominal 5%."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
    except ImportError:  # pragma: no cover - optional dependency
        return False

    if dsr.empty:
        return False
    t_show = int(dsr["nobs"].min())
    sub = dsr[dsr["nobs"] == t_show].copy()
    dists = [d for d in ("normal", "t5") if d in set(sub["dist"])]
    rhos = sorted(set(sub["rho"]))
    ns = sorted(set(sub["n_trials"]))
    if not dists or not rhos or not ns:
        return False
    rule_specs: list[tuple[str, str, str, str]] = [
        ("dsr_trueN_estV", "DSR (true N, est. V)", "#0072B2", "o"),
        ("dsr_impliedN", "DSR (implied N)", "#56B4E9", "s"),
        ("dsr_N/10", "DSR (N/10, undercounted)", "#D55E00", "^"),
        ("holm_psr", "Holm over PSR(0)", "#009E73", "D"),
        ("lzl_max", "Exact max (LZL, true ρ)", "#CC79A7", "P"),
    ]
    present_rules = set(sub["rule"])
    rule_specs = [r for r in rule_specs if r[0] in present_rules]
    if not rule_specs:
        return False

    fig, axes_arr = plt.subplots(
        len(dists),
        len(rhos),
        figsize=(3.85 * len(rhos) + 0.7, 2.95 * len(dists) + 1.35),
        sharex=True,
        sharey=True,
        squeeze=False,
        facecolor="#fcfcfb",
    )
    dist_titles = {"normal": "Normal returns", "t5": "Student $t_5$ returns"}
    x_idx = np.arange(len(ns), dtype=float)
    offsets = np.linspace(-0.14, 0.14, len(rule_specs)) if len(rule_specs) > 1 else [0.0]
    y_cap = 0.155
    dsr_lookup: dict[tuple[str, float, int, str], dict[Any, Any]] = {
        (str(rec["dist"]), float(rec["rho"]), int(rec["n_trials"]), str(rec["rule"])): rec
        for rec in sub.to_dict("records")
    }

    for r_i, dist in enumerate(dists):
        for c_i, rho in enumerate(rhos):
            ax = axes_arr[r_i, c_i]
            ax.set_facecolor("#fcfcfb")
            ax.axhline(0.05, color="#555550", linestyle="--", linewidth=1.1, zorder=1)
            for s_i, (rule, label, color, marker) in enumerate(rule_specs):
                xs, ys, lo_e, hi_e = [], [], [], []
                for n_i, n_val in enumerate(ns):
                    row = dsr_lookup.get((dist, float(rho), int(n_val), rule))
                    if row is None:
                        continue
                    val = float(row["fwer"])
                    if rule == "dsr_N/10" and val > y_cap:
                        continue  # N=10 -> N/10=1 equals undeflated PSR (annotated below)
                    lo = float(row["fwer_lo"])
                    hi = float(row["fwer_hi"])
                    xs.append(x_idx[n_i] + offsets[s_i])
                    ys.append(val)
                    lo_e.append(max(0.0, val - lo))
                    hi_e.append(max(0.0, hi - val))
                if xs:
                    ax.errorbar(
                        xs,
                        ys,
                        yerr=[lo_e, hi_e],
                        fmt=f"-{marker}",
                        color=color,
                        ecolor=color,
                        linewidth=1.35,
                        elinewidth=1.1,
                        capsize=2.4,
                        markersize=5.2,
                        zorder=3 + s_i,
                        label=label if r_i == 0 and c_i == 0 else None,
                    )
            if "psr_best" in present_rules:
                psr_vals = []
                for n_val in ns:
                    psr_row = dsr_lookup.get((dist, float(rho), int(n_val), "psr_best"))
                    if psr_row is not None:
                        psr_vals.append(f"{100 * float(psr_row['fwer']):.0f}%")
                if psr_vals:
                    ax.text(
                        0.03,
                        0.95,
                        "Undeflated PSR: " + " / ".join(psr_vals),
                        transform=ax.transAxes,
                        ha="left",
                        va="top",
                        fontsize=7.3,
                        color="#6b2d2d",
                        bbox={
                            "boxstyle": "round,pad=0.25",
                            "facecolor": "#fdf0ef",
                            "edgecolor": "#e6b8b5",
                            "linewidth": 0.7,
                        },
                    )
            if r_i == 0:
                ax.set_title(rf"$\rho = {rho:g}$", fontsize=10.2, fontweight="bold", pad=6)
            if c_i == 0:
                ax.set_ylabel(
                    f"{dist_titles.get(dist, dist)}\nFWER", fontsize=8.8, fontweight="bold"
                )
            if r_i == len(dists) - 1:
                ax.set_xlabel("Number of trials (N)", fontsize=8.6, color="#333330")
            ax.set_xticks(x_idx, [f"{n:,}" for n in ns], fontsize=8.4)
            ax.set_xlim(-0.42, len(ns) - 0.58)
            ax.set_ylim(-0.004, y_cap)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax.tick_params(axis="both", labelsize=8.2, colors="#2c2c2a")
            ax.grid(axis="y", color="#e4e4de", linewidth=0.6, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#b8b8b2")
            ax.spines["bottom"].set_color("#b8b8b2")

    reps = int(sub["reps"].max())
    fig.suptitle(
        f"Selection-Adjusted Family-Wise Error Rate Under Global Null (T = {t_show}, α = 5%)",
        fontsize=11.8,
        fontweight="bold",
        color="#1a1a18",
        y=0.985,
    )
    fig.text(
        0.5,
        0.93,
        f"R = {reps:,} replications per cell (95% Wilson CIs)  ·  "
        "DSR(N/10) at N=10 equals undeflated PSR and sits above axis",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#4a4a46",
    )
    handles, labels = axes_arr[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.895),
            ncol=min(5, len(handles)),
            frameon=False,
            fontsize=8.1,
            columnspacing=1.1,
            handletextpad=0.4,
        )
    fig.subplots_adjust(top=0.805, bottom=0.09, left=0.095, right=0.985, hspace=0.18, wspace=0.10)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)
    return True


def build_report(config_path: Path, out_dir: Path | None = None) -> Path:
    """Aggregate a finished run into ``results/<name>/``; return that directory."""
    cfg, store, units = _load(config_path)
    out = Path(out_dir) if out_dir is not None else Path("results") / str(cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "config": cfg,
        "config_hash": store.manifest.get("config_hash"),
        "versions": store.manifest.get("versions"),
        "started": store.manifest.get("started"),
    }
    seconds = sum(float(store.read(u)["seconds"]) for u, _ in units)
    summary["cpu_seconds_in_units"] = round(seconds, 1)
    summary["n_units"] = len(units)
    level = float(cfg["level"])
    under_material = level - 0.02
    if "coverage" in cfg:
        cov = coverage_table(store, units, level=level)
        cov.to_csv(out / "coverage.csv", index=False, float_format="%.6g")
        onesided_table(cov).to_csv(out / "onesided.csv", index=False, float_format="%.6g")
        summary["coverage_cells"] = int(len(cov))
        summary["flag_under"] = int(cov["flag_under"].sum())
        summary["flag_over"] = int(cov["flag_over"].sum())
        # Flags depend on power (boot_ts has fewer replications); report raw counts too.
        by_m = cov.groupby("method")
        summary["by_method"] = {
            str(m): {
                "reps_per_cell": int(g["reps"].max()),
                "flag_under": int(g["flag_under"].sum()),
                f"cells_below_{under_material:g}": int((g["coverage"] < under_material).sum()),
            }
            for m, g in by_m
        }
        summary["nct_fallback_bounds"] = int(cov["fallback_bounds"].sum())
        summary["heatmap"] = heatmap(cov, out / "coverage_heatmap.png", level=level)
        variance_table(store, units).to_csv(
            out / "sr_variance.csv", index=False, float_format="%.6g"
        )
    if "difference" in cfg:
        dif = difference_table(store, units)
        dif.to_csv(out / "difference.csv", index=False, float_format="%.6g")
        if "agree" in dif:
            sub = dif.dropna(subset=["agree"])
            sub5 = sub[np.isclose(sub["alpha"], 0.05)]
            summary["lw_table1_agree"] = f"{int(sub5['agree'].sum())}/{len(sub5)}"
            summary["lw_table1_agree_all"] = f"{int(sub['agree'].sum())}/{len(sub)}"
            summary["lw_table1_agree_by_alpha"] = {
                f"{float(str(al)):g}": f"{int(g['agree'].sum())}/{len(g)}"
                for al, g in sub.groupby("alpha")
            }
        summary["lw_plot"] = difference_plot(dif, out / "lw_table1_comparison.png")
    if "dsr" in cfg:
        dsr = dsr_table(store, units)
        dsr.to_csv(out / "dsr.csv", index=False, float_format="%.6g")
        summary["dsr_plot"] = dsr_plot(dsr, out / "dsr_fwer.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return out
