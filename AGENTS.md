# AGENTS.md

Guide for coding agents (and humans) working on sharpecheck. Read `docs/DESIGN.md` before
changing any statistics. It holds the formulas, reference values, Monte Carlo design and
milestones this file points to.

## What this is

A Python package for Sharpe-ratio inference (iid-normal, exact noncentral t,
Mertens/Opdyke, AR(1)-adjusted, HAC, studentized circular block bootstrap, PSR, MinTRL,
DSR, Ledoit-Wolf difference tests, Romano-Wolf stepdown), a pre-registered Monte Carlo of
interval coverage and test size (the headline deliverable), and a secondary "1/N versus
optimised portfolios" application on Ken French data.

## Conventions

- uv + hatchling, `src/` layout, Python >= 3.11 (local dev pinned to 3.13 by
  `.python-version`), typed code, `ruff check` + `ruff format` (line length 100), pytest
  (slow tests marked `@pytest.mark.slow`, excluded by default).
- Inputs are per-period excess returns in decimals. Every SR, standard error and interval
  is per period. `g4` is the non-excess kurtosis; moments use ddof 0 (DESIGN 3).
- Say which PSR convention a number uses (`variance_at="observed"`: BLdP 2012;
  `"null"`: LZL 2025). They differ materially at small T.
- Intervals return `SharpeInterval`, tests `TestResult`. Statistically undefined input gives
  `nan` plus `details["reason"]`; invalid input raises `ValueError`.
- Bootstrap and simulation p-values use `(1 + count)/(B + 1)`. Every stochastic function
  takes `seed` or a `numpy.random.Generator`.
- No LLM or model API calls. CPU only. 3 worker processes by default (`MAX_WORKERS`);
  `--workers` may go up to `os.cpu_count() - 2` (`checkpoint.worker_limit`) on a larger
  machine and fails above that; `[run] workers` in a config is validated but not used.
  BLAS threads set to 1 in each worker. Keep memory modest.
- Long jobs: every finished unit goes through `sharpecheck.checkpoint.UnitStore` (atomic
  file per unit, skip on rerun, `progress.log`). Never keep results only in memory. Keep
  each run under about 45 minutes of wall time; wrap it in `scripts/run_with_retry.py`
  (M6) and watch `runs/<name>/progress.log` for stalls.
- Data: only the Kenneth R. French Data Library, with timeouts; record SHA-256 and the CRSP
  vintage in `data/manifest.json`. Never commit raw downloads (`data/`, `cache/` and
  `runs/` are gitignored). Commit only small derived results under `results/`; monthly
  return series built from the library are redistribution, not summaries (DESIGN 13.16).
- The LZL (2025) replication code has no licence: cite its numbers, never copy its code.
- Scratch files go in `tmp/` (gitignored). Do not create `.bak` copies; use git.
- No personal names, local user paths or machine details in committed files; scrub logs
  before committing anything derived from them.
- The repository is public on GitHub; pushes, tags and releases are done by the maintainer
  after review.
- Statistical honesty: report sizes, seeds, versions, data vintage and intervals; apply the
  multiple-testing control DESIGN specifies; never overstate. Before calling anything a
  third-party bug, produce a minimal repro and rule out an adapter or convention mistake
  (DESIGN 7.3).

## Architecture map

| Path | Role | Milestone |
|---|---|---|
| `src/sharpecheck/results.py` | `SharpeInterval`, `TestResult` | done |
| `src/sharpecheck/_validation.py` | input checks | done |
| `src/sharpecheck/checkpoint.py` | unit store, progress log, capped pool | done (M1) |
| `src/sharpecheck/moments.py` | sample moments | done (M1) |
| `src/sharpecheck/single.py` | single-SR intervals, PSR, MinTRL, power, annualize | done (M1, M3) |
| `src/sharpecheck/hac.py` | kernels, Andrews/Newey-West bandwidths, prewhitening | done (M2+) |
| `src/sharpecheck/bootstrap.py` | circular block bootstrap, studentized stats, calibration | done (M3) |
| `src/sharpecheck/compare.py` | JKM, LW HAC, LW bootstrap | done (M3) |
| `src/sharpecheck/deflated.py` | expected max, DSR, implied N, pFDR/oFDR | done (M4) |
| `src/sharpecheck/multiple.py` | Holm, BH, Romano-Wolf, MCS wrapper | done (M4) |
| `src/sharpecheck/pbo.py` | CSCV PBO, EVT oracle, convention audit (`docs/pbo.md`, `docs/pbo-audit.md`) | added after 0.1.0 |
| `src/sharpecheck/ledger.py` | exact rational ledger, certified enclosures, convention audit (`docs/ledger.md`) | added after 0.1.0 |
| `src/sharpecheck/montecarlo/` | DGPs, runner, report | M5, M6 |
| `src/sharpecheck/data.py` | Ken French fetch, cache, parse | M7 |
| `src/sharpecheck/portfolio/` | allocation rules, rolling backtest | M7 |
| `src/sharpecheck/cli.py` | `sr`, `compare`, `mc`, `data`, `portfolio`, `ledger`, `pbo` | M5-M8+ |
| `configs/` | `mc_quick.toml`, `mc_full.toml`, `portfolio.toml` | - |
| `scripts/reference_values.py` | independent recomputation of DESIGN 7.1 values | done |

## How to test

```sh
uv sync --group dev
uv run pytest                 # fast suite (CI)
uv run pytest --runslow       # plus slow Monte Carlo checks
uv run ruff check .
uv run ruff format --check .
uv run mypy                   # strict, src/ (needs Python >= 3.12 for the stubs)
uv run python scripts/reference_values.py
```

## How to run the studies

```sh
uv run sharpecheck mc run --config configs/mc_quick.toml --workers 3     # target <= 35 min wall
uv run sharpecheck mc report --config configs/mc_quick.toml              # results/mc-quick/
uv run sharpecheck data fetch --config configs/portfolio.toml
uv run sharpecheck portfolio run --config configs/portfolio.toml
uv run sharpecheck portfolio report --config configs/portfolio.toml      # results/portfolio/
```

Full size: `configs/mc_full.toml` (timing pilot: about 69 CPU-hours, 23 wall-hours on 3
workers; resumes from `runs/mc-full/units/`; `--max-minutes 40` keeps each session
short). Before any long run, validate on a small sample, wrap it in the retry loop and
watch the progress log.

## Status and next steps

Updated: 2026-12-18.

Done:
- Scaffold: package layout with typed stubs, CI, hygiene files, configs.
- `docs/DESIGN.md`: scope review, conventions, formulas and references for every module,
  Monte Carlo design with pre-registered expectations (6.6), portfolio design with a
  pre-registered primary test (5.4), validation strategy, milestones M1-M8, risks, prior art.
- Research checks (2026-10-23/24): Ken French CSV zips download (HTTP 200, vintage 202608);
  published numeric examples of BLdP 2012/2014 and LZL 2025 reproduced by
  `scripts/reference_values.py` (all match to the published rounding); LW 2008 Table 1
  transcribed; `arch` 8.0.0's QS kernel uses the same weight function as Andrews (1991)
  but a Newey-West (1994) bandwidth, so it is an oracle for fixed bandwidths only.
- Scaffold microbenchmark: one studentized block bootstrap (B = 499) costs about 2/7/23/62
  ms at T = 60/250/1000/2520 on one thread.

- M1 (2026-10-24): `checkpoint` (ported from tailcheck, 3-worker cap), `moments`
  (scalar and batch), analytic `single` methods (iid_normal, mertens, ar1, exact_nct with
  brentq and a vectorised bisection), PSR in both conventions, MinTRL, critical SR, power,
  annualize. All DESIGN 7.1 single-SR values reproduced by package tests; slow exact_nct
  coverage test passes.
- M2 (2026-10-24): `hac` (Bartlett/Parzen/QS weights, FFT autocovariances, Andrews
  bandwidth, Andrews-Monahan prewhitening). QS equals `arch` at fixed bandwidth to 1e-10;
  Bartlett/Parzen equal `arch` with `S_T = arch bandwidth + 1` (arch's convention);
  prewhitened and plain QS within 3% of the true VAR(1) long-run covariance at T = 200,000.
- M3 (2026-10-24): `bootstrap` (circular block indices, studentized SR and joint
  SR-difference bootstraps via gradient-projected block sums, LW Algorithm 3.1 block
  calibration), `compare` (JKM-Memmel, LW HAC with/without prewhitening, LW bootstrap with
  eq. 9 p-value and symmetric interval), `single` hac/hac_pw/boot_ts. b = 1 block SE equals
  the sample-covariance delta method (= Mertens); HAC SE for Gaussian AR(1) within 3% of
  sqrt(1.505417/T) at T = 100,000. Timing (one thread, B = 499): bootstrap 2/8/30/64 ms,
  HAC + HAC-PW pair 0.8/1.2/1.7/3.4 ms at T = 60/250/1000/2520.
- M4 (2026-10-24): `deflated` (Gumbel and exact expected maximum with equicorrelation,
  variance of the maximum, DSR, `dsr_test`, implied trials, pFDR, oFDR) and `multiple`
  (Holm, BH, Romano-Wolf stepdown, `arch` MCS wrapper). BLdP 2014 DSR, E[max] and LZL
  pFDR/oFDR reference values reproduced; equicorrelated max moments agree with a
  10^5-draw simulation.
- M5 (2026-10-24): `montecarlo.dgps` (six coverage DGPs with closed-form moments, the six
  LW 2008 pair DGPs, equicorrelated trials), `montecarlo.runner` (unit builder, hashed
  per-unit seeds, coverage/difference/dsr work functions, timing pilot), `montecarlo.report`
  (Wilson intervals, Holm-flagged coverage, LW Table 1 agreement, heatmap), CLI `mc run |
  pilot | report`, `scripts/run_with_retry.py`. Identical unit results with 1 and 3
  workers; resume skips finished units. Pilot projected 117 CPU-min / 39 wall-min, over
  budget, so `coverage.boot_reps` went 1000 -> 500 (floor) and `dsr.reps` 2000 -> 1000
  (recorded in `results/mc-quick/calibration.json`).

- M6 (2026-10-24): quick Monte Carlo run (`configs/mc_quick.toml`, 984 units, 3 workers,
  27.7 min wall, no failures) and report (`results/mc-quick/`). 257 of 630 coverage rows
  flagged under-covering (Holm, < 0.93), none over; LW Table 1 agreement 32/36 (superseded
  by the corrections below). GARCH and
  regime under-coverage checked against the empirical T Var(SR_hat) (`sr_variance.csv`):
  real, not a bug. Boot-IID VAR gap traced to the studentizing SE (a deviation from LW,
  fixed below; `scripts/lw_bootiid_convention.py`).
- M7 (2026-10-24): `data` (Ken French fetch with SHA-256 manifest, vintage 202608),
  `portfolio` (rules, rolling backtest, study). Primary pre-registered test: no rule
  differs from 1/N after Romano-Wolf (best ff25 gmv_lw, raw p 0.014, adjusted 0.073).
- M8 (2026-10-24): REPORT.md, README, CHANGELOG 0.1.0, version 0.1.0 (not tagged).
- Pre-release corrections (2026-10-24, DESIGN 13 item 14): `single.nct_cdf` (SciPy
  1.18.1 `nct.cdf` returns NaN in the tails; exact_nct raised on negative t, MC fell back
  on 2.9% of bounds, now 0); Andrews bandwidth and prewhitening on standardised columns
  (HAC/bootstrap intervals were unit-dependent); Boot-IID uses the iid SE (LW 3.2.1);
  shared-chi-square t6-GARCH; `compare` CLI drops rows jointly; package version removed
  from run-store inputs (manifests migrated), `portfolio report` read-only; coverage.csv
  `fallback_bounds`, summary.json `by_method` raw counts. Coverage + difference units
  re-run (34.6 min wall), DSR units kept; portfolio report re-run. New results: 256 flags,
  LW Table 1 34/36 (only b = 6 Boot-TS misses), portfolio adjusted p 0.072 (primary
  claim unchanged; b = 1 sensitivity now has two comparisons below 0.05, reported).
  Regression tests for each fix (negative-t grid, scale invariance, Boot-IID SE,
  stepdown hand example, hac_se gradient at SR 0.5, CLI alignment, version bump).

- Release polish (2026-10-30): repository public on GitHub; CI pinned to action commit
  SHAs and also run on pushes to `main`; full-profile timing pilot measured about 69
  CPU-hours, 23 wall-hours on 3 workers (`results/mc-full/calibration.json`; the DSR
  experiment is 29% of it); SciPy `nct.cdf` far-tail NaN still reproduces on 1.18.1 and is
  known upstream (`docs/upstream/scipy-nct-cdf.md`); release notes
  `docs/release-notes-0.1.0.md`.

- Release audit (2026-11-06): stored Monte Carlo units replay identically on the current
  code, the Monte Carlo fast paths match `sharpe_ci` replication by replication, reports
  regenerate byte for byte, LW Table 1 matches the journal PDF. Fixes for constant series,
  `ofdr`, `--json`, the zero bandwidth, unknown experiments, ignored portfolio options and
  the stale README example: `docs/release-notes-0.1.0.md`.
- Numerical hardening & `mc-quick` upgrade (2026-12-14): fixed near-constant columns in HAC
  bandwidth/prewhitening, non-positive AR(1) variance in `min_track_record_length`/`critical_sr`/
  `power`, large-N `max_normal_moments`/`expected_max_sr`, `calibrate_block` stability and
  constant-column validation, `romano_wolf` empty bootstrap validation, `wilson_interval`
  exact endpoints, `coverage_table` level parameterization, and CLI `--level` MinTRL;
  upgraded `mc-quick` to `boot_reps = 2000` (equal power across all 7 coverage methods) and
  `dsr.reps = 2000`, regenerated `results/mc-quick/` (1,128 units, 39.9 wall-min on 4 workers,
  266/630 Holm flags, LW Table 1 34/36), added `lw_table1_comparison.png` and `dsr_fwer.png`,
  and refreshed `README.md` and `REPORT.md`.
- HAC sensitivity, LW Table 1 1%/10%, and portfolio Alg 3.1 + MCS (2026-12-16): added
  `hac.newey_west_bandwidth` and `kernel`/`bandwidth` options on `single.hac_se`/`sharpe_ci`,
  ran the GARCH/regime sensitivity study (`scripts/garch_regime_sensitivity.py`,
  `results/sensitivity/`), transcribed LW (2008) Table 1 1% and 10% columns (`report.LW_TABLE1`,
  100/108 agreement on `mc-quick`), and added secondary LW Algorithm 3.1 calibration and
  squared-return MCS to `portfolio.study` (`results/portfolio/`, vintage `202610`).
- PBO/CSCV convention audit & EVT study (2026-12-16): added configurable convention flags,
  Eq. 7.2 EVT oracle (`evt_pbo`), full 48-row Figure 6 reproduction (`K = 1,000`, `results/pbo/`),
  pinned-SHA differential specification audit + Ken French `ff25`/`ind10` empirical audit,
  CLI `sharpecheck pbo run|audit|study`, `docs/pbo-audit.md`, and `docs/figures/pbo_audit.png`.
- Post-merge verification fixes (2026-12-18): fixed `scripts/garch_regime_sensitivity.py` to
  report true post-prewhitening effective bandwidths via `hac._long_run_cov_with_bw`; hardened
  `pbo.prob_mc_single_split`, `pbo._run_edge_spec_cscv`, and `Figure6StudyResult.summary_dict`
  / `write_pbo_audit` / `plot_pbo_audit` on edge inputs; aligned `README.md` with `REPORT.md`.

Open questions recorded for later milestones:
- LW 2008 VAR DGPs: "mean 1, variance 1" read as the stationary law (DESIGN 6.3.2). The
  paper does not say which; its B matrix prints as `[[0.90, 0.89], [0.90, 0.89]]` and is
  read as symmetric, because the text says all diagonals are equal.
- A lead in the LZL replication code (`moments_Mk`, `(1 - rho)` vs `sqrt(1 - rho)`) is
  unverified and must not be reported without a repro (DESIGN 7.3).
