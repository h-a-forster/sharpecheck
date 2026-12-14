# sharpecheck

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**Sharpe-ratio inference for Python, with every interval checked by Monte Carlo.**

Published answers to *"is this Sharpe ratio real?"* live across papers, notebooks, and R
packages, each valid under different return assumptions. `sharpecheck` puts them behind one
strictly typed Python API—and measures how well each interval and test keeps its nominal
coverage or size across six return processes, from $T = 60$ to $T = 2{,}520$.

**Status: 0.1.0, alpha.** All methods are implemented, type-checked (`mypy --strict`), and
tested against published numeric examples and oracles. The Monte Carlo benchmark
($R = 2{,}000$ replications per coverage cell across all seven methods, $R = 5{,}000$ for
Ledoit–Wolf Table 1, $R = 2{,}000$ for DSR) and the 1/N portfolio study are published in
[REPORT.md](REPORT.md). The API may still change.

## Which interval should I trust?

Two-sided 95% empirical coverage from `results/mc-quick/coverage.csv` ($R = 2{,}000$
replications per cell for every method, MC SE $\approx 0.49$ pp at 95%; full details in
[REPORT.md](REPORT.md)):

| Method | Normal (all $T$, SR) | Student $t_5$ (all $T$, SR) | AR(1) $\phi{=}0.2$ (all $T$, SR) | Crash (SR=0.3, $T$=2520) | GARCH-$t_7$ (SR=0.3, $T$=2520) | Regime (SR=0.3, $T$=2520) | Flagged < 93% | Mean $\|\text{err}\|$ from 95% |
|---|---|---|---|---|---|---|---|---|
| `iid_normal` | 94–95% | 93–96% | 88–90% | 83% | 81% | 75% | 46 / 90 | 4.5 pp |
| `exact_nct` | 94–95% | 93–96% | 88–90% | 83% | 81% | 75% | 46 / 90 | 4.4 pp |
| `mertens` | 94–95% | 93–96% | 88–90% | 95% | 83% | 80% | 46 / 90 | 4.1 pp |
| `ar1` | 93–95% | 92–96% | 93–95% | 95% | 83% | 81% | 34 / 90 | 3.3 pp |
| `hac` | 94–95% | 93–96% | 92–95% | 95% | 83% | 85% | 35 / 90 | 3.0 pp |
| `hac_pw` | 94–95% | 92–96% | 93–95% | 95% | 83% | 83% | 33 / 90 | 3.0 pp |
| `boot_ts` | 94–97% | 95–96% | 94–96% | 96% | 84% | 83% | 26 / 90 | 2.1 pp |

*Flagged < 93%: cells significantly below 95% after Holm correction across all 630
(cell, method) tests and materially below 93%. Zero cells are flagged as over-covering.*

![Two-sided 95% confidence interval coverage heatmap across six return processes](results/mc-quick/coverage_heatmap.png)

Key takeaways and honest caveats:

- **Overall default.** The studentized circular block bootstrap (`boot_ts`) is closest to
  nominal overall (2.1 pp mean absolute error, 26/90 cells flagged), though mildly
  conservative at small $T$ (96.8% under normal returns at $T = 60$, SR = 0; 13% wider than
  `iid_normal`).
- **iid returns.** Analytic and HAC methods cover 92.4–96.0% from $T = 60$ upward (six small-$T$
  $t_5$ cells fall in 92–93%). `exact_nct` is exact under normality (94.0–95.4% across all 15
  cells).
- **Autocorrelated returns (AR(1), $\phi = 0.2$).** iid formulas (`iid_normal`, `exact_nct`,
  `mertens`) drop to 88–90% at every $T$. `ar1`, `hac_pw`, and `boot_ts` repair this
  (92.6–96.4%).
- **Skewed, crash-prone returns.** At SR = 0.3, `iid_normal` and `exact_nct` stay at 82–84%
  even at $T = 2{,}520$. `mertens`, `ar1`, and HAC recover at $T \ge 1{,}000$ (94–95%);
  `boot_ts` reaches 96%.
- **Volatility clustering (GARCH) and regime switching.** When $\text{SR} > 0$, **no tested
  method reaches 95%**, even at $T = 2{,}520$ (81–84% under GARCH-$t_7$, 75–85% under regime
  switching). Persistent squared-return dependence roughly doubles the true estimator variance
  relative to the iid/AR(1) formulas (`sr_variance.csv`), and the Andrews AR(1) plug-in
  bandwidth does not capture it. Treat every interval as too narrow under strongly persistent
  volatility or regimes when SR is away from zero.
- **Difference tests & multiple testing.** In the Ledoit–Wolf (2008) Table 1 replication
  ([lw_table1_comparison.png](results/mc-quick/lw_table1_comparison.png)), 34 of 36 entries
  agree within 3 SE (all 24 JKM, HAC, HACPW, and Boot-IID entries plus all six $b = 4$
  Boot-TS entries). In the DSR experiment
  ([dsr_fwer.png](results/mc-quick/dsr_fwer.png)), DSR with the true $N$ is very conservative
  (0–3.2% FWER), undeflated PSR reaches 96–100% FWER at $N = 1{,}000$, and Holm over per-trial
  PSR(0) p-values exceeds 5% under fat tails ($t_5$, up to 9.9% at $N = 1{,}000$, $T = 250$).
- **1/N portfolio study (Ken French data, 1973–2026).** No allocation rule's Sharpe ratio
  differs from 1/N at 5% after Romano–Wolf adjustment across the eight pre-registered
  comparisons (closest: Ledoit–Wolf minimum variance on 25 size/book-to-market portfolios,
  adjusted $p = 0.072$, raw $p = 0.014$).

## What is included

| Area | Methods & utilities |
|---|---|
| One Sharpe ratio | `iid_normal` (Lo 2002), `exact_nct` (noncentral $t$), `mertens` (Mertens/Opdyke), `ar1` (LZL 2025), `hac` & `hac_pw` (QS kernel, Andrews bandwidth, optional Andrews–Monahan prewhitening), `boot_ts` (studentized circular block bootstrap); PSR (`variance_at="observed"` BLdP 2012 and `"null"` LZL 2025), MinTRL, critical SR, power, Lo (2002) annualization |
| Two Sharpe ratios | Jobson–Korkie–Memmel (`jkm_test`), Ledoit–Wolf HAC (`lw_hac_test`), Ledoit–Wolf studentized block bootstrap (`lw_boot_test`), block-size calibration (LW Algorithm 3.1, `calibrate_block`) |
| Many strategies | Deflated Sharpe ratio (`deflated_sharpe_ratio`, `dsr_test`) with Gumbel and exact equicorrelated expected maximum, implied trials, pFDR/oFDR, Holm, Benjamini–Hochberg, Romano–Wolf stepdown (`romano_wolf`), model confidence set (via `arch`), CSCV probability of backtest overfitting and empirical stochastic dominance (`sharpecheck.pbo`, [docs/pbo.md](docs/pbo.md)) |
| Exact ledger & audit | Exact `Fraction` portfolio accounting (`PortfolioLedger`, `Trade`) and return-series reference (`evaluate_returns`) with certified rational/`Decimal`/`float64` enclosures (`Enclosure`), plus exact convention-divergence audit across Sharpe, Sortino, drawdown, CAGR, annualization, and `float64` drift (`audit_conventions`, `audit_ken_french`, [docs/ledger.md](docs/ledger.md)) |
| Validation | Checkpointed, resumable Monte Carlo runner with hashed per-unit seeds, coverage/size/variance tables, Wilson intervals, Holm flags, and publication figures (`coverage_heatmap.png`, `lw_table1_comparison.png`, `dsr_fwer.png`) |
| Application | Rolling 1/N vs inverse-volatility, sample GMV, Ledoit–Wolf GMV, and HRP backtest on Kenneth R. French Data Library series with joint Romano–Wolf inference |

## Install

`sharpecheck` is installed from GitHub (not yet on PyPI):

```sh
uv add git+https://github.com/h-a-forster/sharpecheck
# or, from a clone:
uv sync
```

Requires Python 3.11+, `numpy`, `scipy`, `pandas`, `arch`, and `threadpoolctl`. `matplotlib`
is optional (used only to generate the Monte Carlo figures).

## Quick start

Inputs are per-period **excess** returns in decimals. Every SR, standard error, and interval
is per period unless a function says otherwise.

```python
import numpy as np
from sharpecheck.single import sharpe_ci
from sharpecheck.compare import lw_boot_test

r = np.loadtxt("fund.csv")  # daily or monthly excess returns

# methods: "iid_normal", "exact_nct", "mertens", "ar1", "hac", "hac_pw", "boot_ts"
ci = sharpe_ci(r, "boot_ts", seed=1)
print(ci.estimate, ci.lower, ci.upper)

res = lw_boot_test(r, benchmark_returns, seed=1)  # H0: equal Sharpe ratios
print(res.statistic, res.pvalue)
```

From the command line, on a CSV with one column per return series (here the synthetic
example in `tests/fixtures/`):

```console
$ sharpecheck sr tests/fixtures/example_returns.csv --column fund
fund: T = 240, per-period SR = 0.0573 (mean 0.002103, sd 0.03671)
skewness 0.047, kurtosis 3.487 (non-excess), lag-1 autocorr -0.093

95% two-sided intervals for the per-period SR:
  method          lower     upper        se
  iid_normal    -0.0693    0.1839    0.0646
  exact_nct     -0.0695    0.1837       nan
  mertens       -0.0692    0.1838    0.0645
  ar1           -0.0579    0.1725    0.0588
  hac           -0.0594    0.1740    0.0595
  hac_pw        -0.0579    0.1725    0.0588
  boot_ts       -0.0534    0.1680    0.0588

PSR(SR0 = 0): 0.8122 (BLdP 2012, observed variance), 0.8126 (LZL 2025, null variance)
MinTRL at 95%: 825.0 (observed), 824.6 (null) periods

$ sharpecheck compare tests/fixtures/example_returns.csv fund bench
SR(fund) - SR(bench) = -0.0838 per period, T = 240
  test        statistic   p-value
  jkm            -1.257    0.2088
  lw_hac         -1.406    0.1597
  lw_hac_pw      -1.443    0.1491
  lw_boot        -1.443    0.1598
LW bootstrap 95% interval: [-0.2027, 0.0351] (block 6, 4999 resamples)
```

Add `--json` for strict machine-readable JSON output (`NaN` serialized as `null`). Other
subcommands: `sharpecheck ledger metrics|audit`, `sharpecheck mc run|pilot|report`,
`sharpecheck data fetch`, and `sharpecheck portfolio run|report`.

## Exact rational reference & convention audit

`sharpecheck.ledger` computes portfolio accounting (cash, positions, bps fees, fixed
commissions, turnover) and return-series metrics (cumulative return, CAGR, arithmetic and
geometric mean, volatility, Sharpe, Sortino, Calmar, max drawdown, and Omega) in exact
`fractions.Fraction` arithmetic with certified rational, `Decimal`, and IEEE-754 `float64`
enclosures for irrational quantities ([docs/ledger.md](docs/ledger.md)).

Audited across 36 Ken French portfolios over 100 years (1926–2026, 1,204 monthly returns),
naive `float64` compounding drifts by at most 44 ULPs ($6.1 \times 10^{-15}$ relative),
whereas unlabeled convention choices distort reported metrics by **20% to 333%** (e.g.,
-35.8% median Sortino bias from negative-only denominators and +141.7% median drawdown
overstatement from additive log drawdowns):

![Exact convention distortions on 36 Ken French portfolios](docs/figures/ledger_convention_audit.png)

## Validation & reproduction

- Unit tests reproduce the published numeric examples of Bailey & López de Prado (2012, 2014)
  and López de Prado, Lipton & Zoonekynd (2025); `scripts/reference_values.py` recomputes them
  independently without importing `sharpecheck`.
- The QS HAC estimator matches `arch` at fixed bandwidths to `1e-10`; Ledoit–Wolf covariance
  shrinkage matches `scikit-learn`'s `ledoit_wolf` to `1e-12`; CSCV/PBO is checked against
  exact noise laws and EVT oracles (`docs/pbo.md`).
- The Monte Carlo runner is checkpointed per unit with hashed per-unit seeds, produces
  identical results with 1 and multiple workers, and is verified replication by replication
  against the public `sharpe_ci` and `psr_test` APIs.

To reproduce the `mc-quick` study (~40 wall-minutes on 4 cores) and the portfolio study:

```sh
uv run sharpecheck mc pilot --config configs/mc_quick.toml --workers 4
uv run python scripts/run_with_retry.py --log runs/mc-quick/retry.log -- \
    uv run sharpecheck mc run --config configs/mc_quick.toml --workers 4
uv run sharpecheck mc report --config configs/mc_quick.toml

uv run sharpecheck data fetch --config configs/portfolio.toml
uv run sharpecheck portfolio run --config configs/portfolio.toml
uv run sharpecheck portfolio report --config configs/portfolio.toml
```

## Development

```sh
uv sync --group dev
uv run pytest                 # add --runslow for Monte Carlo coverage/DGP checks
uv run ruff check .
uv run ruff format --check .
uv run mypy                   # strict type check on src/
```

See [AGENTS.md](AGENTS.md) for conventions and [docs/DESIGN.md](docs/DESIGN.md) for formulas,
references, validation strategy, and study design.

## Citation

If you use `sharpecheck`, please cite it with the metadata in [CITATION.cff](CITATION.cff)
and cite the papers behind the methods you use (listed in `docs/DESIGN.md`).

## License

MIT. See [LICENSE](LICENSE). Ken French data are not redistributed; `sharpecheck data fetch`
downloads them from the Kenneth R. French Data Library and records SHA-256 checksums. That
includes the monthly return panel derived from them, so the portfolio p-values cannot be
regenerated after the library revises its files ([REPORT.md](REPORT.md), section 6).
