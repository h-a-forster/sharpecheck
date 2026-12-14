# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). This
project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `configs/mc_quick.toml` and `results/mc-quick/`: upgraded `coverage.boot_reps` from 500 to
  2,000 (equal 0.49 pp SE and Holm power across all seven coverage methods) and `dsr.reps`
  from 1,000 to 2,000.
- `montecarlo.report`: upgraded `coverage_heatmap.png` layout and contrast, added
  `lw_table1_comparison.png` and `dsr_fwer.png`, and parameterized coverage flagging by the
  configured `level`.

### Fixed

- `hac.andrews_bandwidth` and `hac.long_run_cov`: near-constant columns (floating-point
  residuals after demeaning) are now zeroed/ignored via `corrected_mean` and `zero_variance`
  instead of inflating the bandwidth or corrupting VAR(1) prewhitening.
- `single.min_track_record_length`, `critical_sr`, and `power`: return `nan` instead of
  negative values or `math domain error` when the LZL AR(1) variance formula is non-positive;
  `nct_interval` validates `nobs >= 2`.
- `deflated.max_normal_moments` and `expected_max_sr`: log-space `log_ndtr` quadrature with
  mode-centered bounds and `norm.isf` for Gumbel quantiles prevent overflow/negative variance
  at very large `n_trials`; `var_max_sr` validates `var_sr >= 0`.
- `bootstrap.calibrate_block`: validates against constant columns, caps fitted VAR(1)
  singular values at `0.97`, and avoids redundant HAC fits across candidate block sizes.
- `multiple.romano_wolf`: raises `ValueError` on empty (`B = 0`) bootstrap arrays.
- `montecarlo.report.wilson_interval`: returns exact `0.0` at 0 successes and `1.0` at
  `trials` successes.
- `cli`: `sharpecheck sr --level` now applies `alpha = 1 - level` to MinTRL as well as to the
  confidence intervals.

## [0.1.0] - 2026-10-30

First release. Release notes: `docs/release-notes-0.1.0.md`.

### Fixed before release

- `exact_nct` no longer raises on negative t statistics: SciPy's `nct.cdf` returns NaN far
  in the tails, so `single.nct_cdf` uses the reflection identity there; brentq failures
  fall back to the normal approximation as documented.
- The Andrews bandwidth and the prewhitening cap now work on standardised columns, so HAC
  and bootstrap intervals no longer depend on the units of the returns.
- Boot-IID (`block = 1`) studentizes the original statistic with the iid standard error,
  as in Ledoit and Wolf (2008) section 3.2.1.
- The t6-GARCH pair DGP uses bivariate t6 innovations with a shared mixing variable.
- `sharpecheck compare` drops rows with a missing value in either column instead of
  shifting one series against the other.
- The package version is no longer a run-store input, so a version bump does not block
  resuming or reporting; `portfolio report` opens the store read-only.
- `coverage.csv` reports `exact_nct` fallback counts; `summary.json` reports cells below
  0.93 next to the Holm flags per method.

### Added

- `single`: Sharpe-ratio intervals by iid-normal, exact noncentral t, Mertens/Opdyke,
  AR(1)-adjusted (Lopez de Prado, Lipton and Zoonekynd 2025), HAC (QS kernel, Andrews
  bandwidth, optional Andrews-Monahan prewhitening) and the studentized circular block
  bootstrap; PSR in both published variance conventions, MinTRL, critical SR, power,
  annualization.
- `hac`, `bootstrap`: kernel long-run covariance with FFT autocovariances; block
  bootstraps with gradient-projected block sums; LW (2008) Algorithm 3.1 block calibration.
- `compare`: Jobson-Korkie-Memmel, Ledoit-Wolf HAC (with and without prewhitening) and the
  Ledoit-Wolf studentized bootstrap test and interval.
- `deflated`: deflated Sharpe ratio with Gumbel or exact expected maximum and
  equicorrelated trials, implied number of trials, pFDR, oFDR.
- `multiple`: Holm, Benjamini-Hochberg, Romano-Wolf stepdown, model confidence set (via
  `arch`).
- `montecarlo`: six coverage DGPs with closed-form moments, the LW (2008) pair DGPs,
  checkpointed and resumable runner with hashed per-unit seeds, timing pilot, report with
  Wilson intervals, Holm-flagged under-coverage, LW Table 1 agreement and a heatmap.
- `data`, `portfolio`: Ken French downloads with SHA-256 manifest and vintage; 1/N,
  inverse-volatility, sample and Ledoit-Wolf minimum-variance and HRP rules; rolling
  backtest; pre-registered study with a joint Romano-Wolf-adjusted bootstrap.
- CLI: `sr`, `compare`, `mc run|pilot|report`, `data fetch`, `portfolio run|report`.
- `scripts/run_with_retry.py` (resume-on-failure wrapper) and
  `scripts/lw_bootiid_convention.py` (Boot-IID studentization sensitivity check).
- Results of the quick Monte Carlo profile (`results/mc-quick/`) and the portfolio study
  (`results/portfolio/`), summarised in `REPORT.md`.
- Project scaffold, `docs/DESIGN.md` and `scripts/reference_values.py` (independent
  recomputation of published numeric examples).
- Timing pilot of the full Monte Carlo profile (`results/mc-full/calibration.json`) and a
  note on the SciPy `nct.cdf` far-tail NaN (`docs/upstream/scipy-nct-cdf.md`).
- CI runs on pushes to `main` as well as pull requests, with actions pinned to commit
  SHAs.
