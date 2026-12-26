# sharpecheck report

Results of the `mc-quick` Monte Carlo profile and the 1/N portfolio study, traced directly to
the committed files under `results/`. The design, formulas, and pre-registered expectations
written before any run are in `docs/DESIGN.md` (sections 5, 6, and 6.6). Deviations from that
design are listed in `docs/DESIGN.md` section 13.

**Revisions.**
1. Pre-release fixes (DESIGN section 13, item 14): `exact_nct` tail reflection (`single.nct_cdf`),
   Boot-IID studentization with the iid SE (LW 3.2.1), scale-invariant Andrews bandwidth and
   prewhitening, shared-chi-square `t6-garch`, joint NaN row dropping in `sharpecheck compare`,
   and read-only portfolio reporting.
2. Replication upgrade (DESIGN section 13, item 18): `configs/mc_quick.toml` was upgraded so
   `boot_ts` runs on all 2,000 coverage replications per cell (up from 500, giving equal Holm
   power and 0.49 pp SE across all seven methods) and `dsr` runs on 2,000 replications per cell
   (up from 1,000, restoring the original DESIGN 6.4 spec). All Monte Carlo numbers and figures
   below come from this run.

**Summary.**

- Under iid returns (`normal`, `t5`), analytic and HAC methods cover 92.4–96.0% from $T = 60$
  upward. Six small-$T$ `t5` cells (all at $T = 60$) are flagged (section 2). The studentized
  block bootstrap (`boot_ts`) is mildly conservative at small $T$: 96.8% at $T = 60$ under
  normal returns, SR = 0 (not flagged as materially over-covering).
- With serial dependence (`ar1-0.2`), iid formulas fail as theory predicts: 88.0–90.1%
  coverage across all $T$ and SR. `ar1`, `hac_pw`, and `boot_ts` repair this (92.6–96.4%).
- At $\text{SR} > 0$, no method reaches nominal coverage under the two processes whose
  dependence sits in the variance or regime rather than lag-1 returns: `garch-t7` and `regime`.
  At SR = 0.3 and $T = 2{,}520$, coverage is 81.2–83.7% under `garch-t7` and 75.0–85.4% under
  `regime`. At SR = 0, `garch-t7` cells are near nominal for analytic and HAC methods
  (94.2–95.3% at $T \ge 120$) because the variance-of-variance term vanishes, whereas `regime`
  stays at 89.1–93.6%. The cause is measured directly: empirical $T\,\text{Var}(\widehat{\text{SR}})$
  is about twice what the iid and AR(1) formulas predict (`sr_variance.csv`), and the Andrews
  AR(1) plug-in bandwidth does not capture that persistence.
- Our Ledoit–Wolf (2008) Table 1 replication agrees in 34 of 36 entries at $\alpha = 5\%$ and
  **100 of 108 entries** across all three published nominal levels (33/36 at 1%, 34/36 at 5%,
  33/36 at 10%), including all 18/18 fixed-block $b = 4$ Boot-TS entries and all 54/54 HAC,
  HACPW, and Boot-IID entries.
- Sensitivity check (`results/sensitivity/garch_regime_sensitivity.csv`, $R = 1{,}000$,
  SR = 0.3, $T = 2{,}520$): under `regime`, replacing Andrews' AR(1) bandwidth with
  Newey–West (1994) lifts HAC coverage from 88.1% to 91.5% (Bartlett 92.4%), and a larger
  bandwidth ($S_T = T^{1/2} = 50$) or matched block-SE bootstrap ($b = 50$) restores nominal
  coverage (94.2% and 94.4%). Under `garch-t7`, larger bandwidths and matched block-SE
  bootstrap lift coverage from 84.6% to 89.4%–91.1%, but volatility persistence
  ($\alpha + \beta = 0.98$) still leaves a shortfall even at $S_T = b = 100$.
- On correlated trials ($R = 2{,}000$ per cell), DSR with the true $N$ is very conservative
  (0–3.2% FWER). Undeflated PSR is badly oversized, up to 100% FWER. Holm over per-trial PSR(0)
  p-values exceeds 5% in four cells (including three fat-tailed $t_5$ cells at $\rho = 0$, up
  to 9.9%), and `lzl_max` exceeds 5% in 15 of 36 cells (up to 8.3%).
- Portfolio study (vintage `202610`, 640 months): no rule's Sharpe ratio differs from 1/N at
  5% after the pre-registered Romano–Wolf adjustment. The closest is Ledoit–Wolf minimum
  variance on the 25 size/book-to-market portfolios: adjusted $p = 0.063$, raw $p = 0.012$.
  LW Algorithm 3.1 calibrates $b = 8$ for `ff25` GMV (next to the pre-registered $b = 9$),
  while the Hansen–Lunde–Nason MCS on squared excess returns selects `gmv_lw` alone on both
  datasets (lowest out-of-sample variance).

## 1. What was run

| Item | Value |
|---|---|
| Config | `configs/mc_quick.toml` (config hash `2e70e68bd0ef3751`), seed `20261024` |
| Coverage grid | 6 DGPs $\times$ SR $\{0, 0.1, 0.3\}$ $\times$ $T \in \{60, 120, 250, 1000, 2520\}$ = 90 cells, 7 methods |
| Coverage reps | 2,000 per cell for **all seven methods** (including `boot_ts`: $B = 499$, block $\text{round}(T^{1/3})$) |
| Difference tests | LW (2008) DGPs, $T = 120$, 5,000 replications, $M = 499$ |
| DSR experiment | $N \in \{10, 100, 1000\}$ $\times$ $\rho \in \{0, 0.3, 0.7\}$ $\times$ $T \in \{250, 1250\}$ $\times$ $\{\text{normal}, t_5\}$, 2,000 replications per cell |
| Run | 1,128 checkpointed units, 4 worker processes: `coverage` 28.6 min wall (1,714 s), `difference` + `dsr` 11.3 min wall (679 s); total 39.9 min wall, 158.1 CPU-minutes inside units, zero failures, zero retries (`results/mc-quick/retry.log`) |
| Versions | Python 3.13.13, numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, arch 8.0.0, sharpecheck 0.1.0 (`results/mc-quick/summary.json`) |

Every rate carries a 95% Wilson score interval in the CSV files. A coverage cell is flagged as
under-covering when a one-sided binomial test of $\text{coverage} < 0.95$ remains significant
($p_{\text{Holm}} < 0.05$) after Holm's correction across all 630 (cell, method) rows **and**
coverage is below 0.93. `nan` intervals count as misses; there were none (and zero `exact_nct`
normal fallbacks) in this run.

Monte Carlo error: with 2,000 replications per cell, the standard error of a coverage rate near
0.95 is 0.49 percentage points for every method; in the DSR experiment ($R = 2{,}000$), the
Wilson half-width near 5% is about 1.0 percentage point.

## 2. Coverage of single-SR intervals

![Two-sided 95% confidence interval coverage heatmap](results/mc-quick/coverage_heatmap.png)

Files: `results/mc-quick/coverage.csv`, `onesided.csv`, `sr_variance.csv`.

Because all seven methods now run on 2,000 replications per cell, every cell below 0.93 is
Holm-flagged across every method—flag counts and raw `< 0.93` counts are identical:

| Method | Reps / cell | Flagged (< 93%, Holm) | Mean $\|\text{coverage} - 0.95\|$ |
|---|---|---|---|
| `boot_ts` | 2,000 | 26 / 90 | 0.021 |
| `hac_pw` | 2,000 | 33 / 90 | 0.030 |
| `ar1` | 2,000 | 34 / 90 | 0.033 |
| `hac` | 2,000 | 35 / 90 | 0.030 |
| `mertens` | 2,000 | 46 / 90 | 0.041 |
| `exact_nct` | 2,000 | 46 / 90 | 0.044 |
| `iid_normal` | 2,000 | 46 / 90 | 0.045 |

Total: 266 of 630 cells flagged as under-covering, 0 flagged as over-covering. The largest
over-coverage is `boot_ts` under `normal` at $T = 60$, SR = 0: 0.968 (Wilson `[0.959, 0.975]`,
$p_{\text{over, Holm}} = 0.035$, below the 0.97 material over-coverage threshold).

By process:

- **`normal`, `t5`.** Zero cells are flagged under `normal`. Under `t5`, six small-$T$ cells of
  `ar1`, `hac`, `hac_pw`, and `mertens` are flagged, all between 0.9235 and 0.9280 and all at
  $T = 60$. `boot_ts` has zero flagged cells under `t5` (0.9455–0.9625), and is mildly wide at
  small $T$: under `normal`, SR = 0, coverage is 0.968 at $T = 60$ and 0.959 at $T = 120$, with
  mean widths 13% and 8% above `iid_normal`.
- **`ar1-0.2`.** `iid_normal`, `exact_nct`, and `mertens` cover 88.0–90.1% at every $T$,
  matching the ~89% predicted by the AR(1) variance factor 1.5. `ar1`, `hac_pw`, and `boot_ts`
  cover 92.6–96.4%; plain `hac` covers 92.2–93.7% at $T \le 250$.
- **`crash`.** At SR = 0.3, `iid_normal` and `exact_nct` cover 81.6–83.6% at every $T$. The
  skewness and kurtosis terms are missing, and empirical $T\,\text{Var}(\widehat{\text{SR}})$
  is 2.15 against 1.045. `mertens`, `ar1`, and HAC recover with $T$: 82.4–84.8% at $T \le 120$,
  89.4–89.5% at $T = 250$, and 94.4–95.4% at $T \ge 1{,}000$. `boot_ts` covers 88.0–88.2% at
  $T \le 120$, 91.0% at $T = 250$, and 95.6–95.8% at $T \ge 1{,}000$.
- **`garch-t7`.** At SR = 0.3, coverage falls with $T$ for every method, from 88.2–91.5% at
  $T = 60$ to 81.2–83.7% at $T = 2{,}520$ (`boot_ts` 83.7%, `hac` 83.2%, `hac_pw` 83.2%, `ar1`
  82.7%, `mertens` 82.6%, `iid_normal`/`exact_nct` 81.2%). Empirical
  $T\,\text{Var}(\widehat{\text{SR}})$ at $T = 2{,}520$ is 2.27, while the iid formula with the
  population kurtosis gives 1.13. Volatility clustering makes $r_t^2$ strongly persistent
  ($\alpha + \beta = 0.98$), inflating the variance of the sample variance well beyond its iid
  value. Neither the $(g_4 - 1)\text{SR}^2/4$ term nor a kernel bandwidth estimated from the
  lag-1 autocorrelation of $r_t^2$ captures this.
- **`regime`.** Even at SR = 0, coverage stays in 89.1–93.6% across all $T$ and methods. The
  lag-1 autocorrelation is small (0.025), but decays slowly as $0.88^k$; empirical
  $T\,\text{Var}(\widehat{\text{SR}})$ at $T = 2{,}520$ is 1.43 against 1.05 from the AR(1)
  formula. At SR = 0.3 and $T = 2{,}520$, coverage is 75.0–85.4% (`hac` 85.4%, `boot_ts` 83.4%,
  `hac_pw` 83.2%, `ar1` 81.1%, `mertens` 79.9%, `exact_nct` 75.1%, `iid_normal` 75.0%).

**One-sided size** (`onesided.csv`). One-sided size is the rejection rate of
$H_0: \text{SR} \le \text{SR}_{\text{true}}$ at nominal 5% (how often a one-sided 95% lower
bound exceeds the truth). Averaged over all cells of each process, `boot_ts` is closest to 5%:
0.047 under `normal`, 0.048 under `t5`, 0.046 under `ar1-0.2`, 0.072 under `crash`, 0.075 under
`garch-t7`, and 0.105 under `regime`. Both PSR conventions are oversized wherever the two-sided
intervals under-cover. At small $T$ the LZL 2025 `"null"` convention is more oversized than the
BLdP 2012 `"observed"` convention: for `crash` at SR = 0.3, the two give 0.220 vs 0.203 at
$T = 60$ and 0.128 vs 0.112 at $T = 250$. Under `normal`, both stay in 4.2–7.0%.

### Pre-registered expectations (DESIGN 6.6)

| # | Expectation | Verdict | Evidence |
|---|---|---|---|
| 1 | `iid_normal` under-covers for `crash` at SR > 0 and for `ar1-0.2` everywhere | confirmed | `crash` SR = 0.3: 81.6–82.7%; SR = 0.1: 90.5–91.4%; `ar1-0.2`: 88.2–89.6% in all 15 cells |
| 2 | `mertens` fixes `t5` and `crash` at large $T$, not `ar1-0.2`; erratic for `t5` at small $T$ | mostly confirmed | `crash` SR = 0.3: 94.4% ($T = 1000$), 95.4% ($2520$); `ar1-0.2` 88–90%; `t5` small $T$ is mildly low (92.6–94.2% at $T = 60$), not erratic |
| 3 | `ar1` fixes `ar1-0.2` but not `garch-t7` at SR > 0 | confirmed | `ar1-0.2`: 92.6–95.2%; `garch-t7` SR = 0.3: 82.7–88.5% |
| 4 | `hac`/`hac_pw` liberal at $T \le 120$, near nominal at $T \ge 1000$; prewhitening helps under `ar1-0.2` | mixed | under `normal` and `t5`, `hac` is near 95% already at $T = 60$; under `garch-t7` and `regime` it remains far below nominal even at $T = 2520$; prewhitening helps under `ar1-0.2` (`hac_pw` 93–95% vs `hac` 92–95%) |
| 5 | `boot_ts` closest to nominal overall, not exact at $T = 60$ | confirmed | lowest mean absolute deviation (0.021) and fewest flagged cells (26/90, against 33–46/90 at equal $R = 2000$); mildly conservative at $T = 60$ (96.8% under `normal`, SR = 0) |
| 6 | `exact_nct` exact for `normal`, inherits `iid_normal`'s failures elsewhere | confirmed | `normal`: 94.0–95.4% in all 15 cells; elsewhere within ~1 pp of `iid_normal`; zero fallback bounds (`fallback_bounds` in `coverage.csv`) |
| 7 | DSR rules 1–2 conservative under independent trials; rule 5 badly oversized; rule 3 below 5% for moderate undercounting; rule 6 controls FWER; rule 7 near 5% | mixed | see section 4 |
| 8 | Difference-test sizes agree with LW Table 1 for JKM, HAC, HACPW, and Boot-IID | confirmed | all 24 such entries agree (section 3) |

The main surprise relative to the pre-registered expectations is that HAC does not rescue the
GARCH and regime-switching cells at large $T$: the design anticipated small-sample issues for
HAC, not a shortfall that persists at $T = 2{,}520$.

### Sensitivity: HAC bandwidth and block-bootstrap block size

![HAC bandwidth and block-bootstrap sensitivity under GARCH and regime switching](results/sensitivity/garch_regime_sensitivity.png)

Files: `results/sensitivity/garch_regime_sensitivity.csv`, `results/sensitivity/summary.json`
(`scripts/garch_regime_sensitivity.py`, seed `20261216`, $R = 1{,}000$ replications per cell,
$B = 499$, SR = 0.3, $T \in \{250, 1000, 2520\}$ plus an `ar1-0.2` control at $T = 2{,}520$).

To separate bandwidth selection from block size and studentizing SE, we compare Andrews (1991),
Newey–West (1994) (QS and Bartlett, with and without VAR(1) prewhitening), fixed QS bandwidths
$S_T \in \{T^{1/3}, T^{1/2}, 2T^{1/2}\}$, and `boot_ts` across block sizes
$b \in \{T^{1/3}, 2T^{1/3}, T^{1/2}, 2T^{1/2}\}$ using both the default prewhitened Andrews
HAC SE (`boot_ts_hacse`) and a matched Götze–Künsch block-sum SE (`boot_ts_blockse`).

At $T = 2{,}520$, SR = 0.3 (95% Wilson half-width ~1.4–2.2 pp):

| Variant | `garch-t7` cov (mean SE / emp SD) | `regime` cov (mean SE / emp SD) | `ar1-0.2` control |
|---|---|---|---|
| `hac_andrews` (QS, Andrews) | 84.8% (0.722, $\bar{S}_T = 2.9$) | 88.1% (0.793, $\bar{S}_T = 4.2$) | 94.5% |
| `hac_pw_andrews` (QS, PW Andrews) | 84.6% (0.720, $\bar{S}_T = 0.9$) | 86.1% (0.755, $\bar{S}_T = 1.5$) | 95.2% |
| `hac_nw94` (QS, Newey–West 1994) | 85.8% (0.744, $\bar{S}_T = 9.4$) | 91.5% (0.894, $\bar{S}_T = 10.8$) | 94.5% |
| `hac_bartlett_nw94` (Bartlett, NW94) | 86.9% (0.762, $\bar{S}_T = 20.4$) | 92.4% (0.932, $\bar{S}_T = 23.2$) | 94.1% |
| `hac_bw_sqrt` (QS, $S_T = 50$) | 88.4% (0.818) | **94.2%** (0.998) | 94.1% |
| `hac_bw_2sqrt` (QS, $S_T = 100$) | 89.4% (0.856) | 93.2% (0.990) | 94.0% |
| `boot_ts_hacse` ($b = 14 \to 100$) | 84.6% $\to$ 89.3% (0.720) | 86.9% $\to$ 89.1% (0.755) | 94.9% $\to$ 97.1% |
| `boot_ts_blockse` ($b = 14 \to 50 \to 100$) | 85.8% $\to$ 89.6% $\to$ **91.1%** (0.835) | 91.2% $\to$ **94.4%** $\to$ 94.2% (0.971) | 94.7% $\to$ 95.3% $\to$ 96.2% |

Two findings stand out:

1. **Regime switching is a bandwidth problem, and matching the studentizing SE matters.**
   Andrews' AR(1) plug-in picks $\bar{S}_T = 4.2$, missing the slow $0.88^k$ decay of the regime
   process. Switching to Newey–West (1994) raises coverage to 91.5%–92.4%, and $S_T = 50$
   recovers 94.2% (SE ratio 0.998). For `boot_ts`, increasing the resampling block size alone
   (`boot_ts_hacse`, which still scales the original statistic by the Andrews `hac_pw` SE)
   caps out at 89.1%; matching the original-data SE to the Götze–Künsch block SE at the same
   $b$ reaches **94.4%** at $b = 50$ (and 93.9%–94.1% already at $T = 1{,}000$).
2. **Persistent GARCH-t7 improves substantially but does not reach 95% even at $S_T = b = 100$.**
   With $\alpha + \beta = 0.98$ (half-life ~34 lags) and heavy $t_7$ tails, moving from
   Andrews ($\bar{S}_T = 2.9$, 84.8%; prewhitened $\bar{S}_T = 0.9$, 84.6%) to $S_T = 100$ (89.4%) or matched block-SE bootstrap at
   $b = 100$ (91.1%) closes roughly half the gap, but the mean SE still reaches only 84–86% of
   the empirical SD of $\widehat{\text{SR}}$. On the `ar1-0.2` control, all variants stay in
   94.0%–96.2% (except `boot_ts_hacse` at $b = 100$: 97.1%).

## 3. Ledoit–Wolf (2008) Table 1 replication

![Ledoit-Wolf (2008) Table 1 size replication](results/mc-quick/lw_table1_comparison.png)

File: `results/mc-quick/difference.csv`. Nominal 1%, 5%, and 10%, $T = 120$, 5,000
replications, $M = 499$. The agreement criterion is
$|\text{ours} - \text{LW}| \le 3\sqrt{p(1 - p)(1/5000 + 1/5000)}$, with $p$ the pooled rate.
Boot-TS uses fixed blocks $b = 4$ and $b = 6$, whereas LW calibrate the block size.

**Nominal $\alpha = 5\%$** (34 of 36 agree):

| DGP | JKM ours / LW | HAC | HACPW | Boot-IID | Boot-TS $b=4$ | Boot-TS $b=6$ |
|---|---|---|---|---|---|---|
| Normal-IID | 5.0 / 5.0 | 5.4 / 5.3 | 5.7 / 5.4 | 4.9 / 4.9 | 4.1 / 4.8 | **3.5** / 4.8 |
| $t_6$-IID | 9.8 / 10.7 | 7.0 / 6.7 | 7.2 / 6.9 | 5.6 / 5.2 | 4.8 / 5.0 | 4.1 / 5.0 |
| Normal-GARCH | 6.6 / 7.2 | 6.7 / 7.1 | 6.9 / 7.2 | 6.0 / 6.0 | 5.1 / 5.5 | 4.5 / 5.5 |
| $t_6$-GARCH | 7.2 / 7.4 | 7.4 / 7.7 | 7.5 / 7.5 | 6.9 / 6.9 | 5.6 / 5.7 | 4.8 / 5.7 |
| Normal-VAR | 9.1 / 9.5 | 7.0 / 6.9 | 6.1 / 6.1 | 8.6 / 8.5 | 4.3 / 5.0 | 3.8 / 5.0 |
| $t_6$-VAR | 12.5 / 14.5 | 7.6 / 7.9 | 6.4 / 7.3 | 8.0 / 7.3 | 4.2 / 5.1 | **3.7** / 5.1 |

**Nominal $\alpha = 1\%$** (33 of 36 agree) and **$\alpha = 10\%$** (33 of 36 agree; **100 of 108** overall):

| Level / DGP | JKM ours / LW | HAC | HACPW | Boot-IID | Boot-TS $b=4$ | Boot-TS $b=6$ |
|---|---|---|---|---|---|---|
| 1% Normal-IID | 1.0 / 1.2 | 1.1 / 1.2 | 1.4 / 1.2 | 0.8 / 1.1 | 0.7 / 1.0 | **0.3** / 1.0 |
| 1% $t_6$-IID | 3.0 / 3.5 | 2.0 / 1.9 | 2.2 / 2.1 | 1.3 / 1.4 | 1.0 / 1.3 | 0.8 / 1.3 |
| 1% Normal-GARCH | 1.6 / 1.7 | 1.6 / 1.8 | 1.7 / 1.8 | 1.3 / 1.5 | 0.9 / 1.1 | 0.7 / 1.1 |
| 1% $t_6$-GARCH | 1.8 / 1.8 | 2.1 / 2.0 | 2.1 / 2.0 | 1.7 / 1.6 | 1.1 / 1.2 | 0.9 / 1.2 |
| 1% Normal-VAR | 2.8 / 2.5 | 1.8 / 2.2 | 1.7 / 1.8 | 2.5 / 2.7 | 0.8 / 1.2 | **0.6** / 1.2 |
| 1% $t_6$-VAR | **4.1** / 6.4 | 1.8 / 2.6 | 1.6 / 2.2 | 2.0 / 1.8 | 0.7 / 1.1 | 0.6 / 1.1 |
| 10% Normal-IID | 9.8 / 10.3 | 10.2 / 10.3 | 10.3 / 10.7 | 9.4 / 10.1 | 8.4 / 9.6 | **7.6** / 9.6 |
| 10% $t_6$-IID | 16.0 / 17.9 | 12.4 / 12.4 | 12.9 / 12.5 | 10.9 / 10.3 | 9.9 / 9.9 | 8.8 / 9.9 |
| 10% Normal-GARCH | 12.0 / 12.8 | 11.8 / 12.5 | 11.8 / 12.3 | 11.6 / 12.4 | 10.2 / 10.5 | 9.3 / 10.5 |
| 10% $t_6$-GARCH | 12.7 / 13.7 | 12.6 / 13.3 | 12.9 / 13.1 | 12.5 / 13.1 | 10.9 / 11.1 | 10.0 / 11.1 |
| 10% Normal-VAR | 15.8 / 15.6 | 12.0 / 12.4 | 11.0 / 10.8 | 15.1 / 15.6 | 8.9 / 9.7 | 8.2 / 9.7 |
| 10% $t_6$-VAR | **19.8** / 22.5 | 13.5 / 13.3 | 12.3 / 12.0 | 14.3 / 13.3 | 9.1 / 9.8 | **8.1** / 9.8 |

Bold entries fail the 3-SE agreement criterion (100 of 108 agree across 1%, 5%, and 10%:
all 18/18 HAC, 18/18 HACPW, 18/18 Boot-IID, and 18/18 Boot-TS $b = 4$ entries agree; six of
the eight misses are conservative fixed-block $b = 6$ Boot-TS, and two are $t_6$-VAR JKM at
1% and 10%, consistent with the documented stationary-vs-innovation law ambiguity in
`t6-var`). Every qualitative finding of LW (2008) reproduces:

- JKM is severely liberal under fat tails and serial correlation (12.5% for $t_6$-VAR).
- HAC and HACPW are mildly liberal at $T = 120$ (5.4–7.6%, or 6.1–7.6% outside Normal-IID).
- The studentized circular block bootstrap is the only test close to or below nominal in every
  DGP.

Notes on the comparison:

- **Boot-IID** follows LW section 3.2.1: the original statistic is studentized with the iid
  standard error (sample covariance of $(r_1, r_2, r_1^2, r_2^2)$). It reproduces LW's liberal
  size under the VAR DGPs (8.6% vs 8.5% and 8.0% vs 7.3%). `scripts/lw_bootiid_convention.py`
  (`results/mc-quick/bootiid_convention.json`) compares iid-SE vs HAC-SE studentization on
  identical draws (2,000 reps): iid SE gives 9.2% and 9.0% vs HAC SE 5.8% and 5.9% under
  Normal-VAR and $t_6$-VAR.
- **Boot-TS with $b = 6$** is conservative (3.5–4.8%). LW's calibrated block differs per data
  set; calibration is not run inside the Monte Carlo (DESIGN section 2, item 4). With $b = 4$,
  all six entries agree.
- **$t_6$-GARCH** uses bivariate $t_6$ innovations with one shared chi-square mixing variable,
  as LW specify.

## 4. Deflated Sharpe ratio under correlated and miscounted trials

![Selection-adjusted family-wise error rate under global null](results/mc-quick/dsr_fwer.png)

File: `results/mc-quick/dsr.csv`. All trials have $\text{SR} = 0$, so every rejection is a
family-wise error. 2,000 replications per cell (Wilson half-width about 1.0 pp at 5%).

- **`psr_best`** (best trial, no deflation): FWER 30.5–42.0% at $N = 10$ with $\rho \le 0.3$
  (17.0–20.3% at $\rho = 0.7$) and 96.4–100.0% at $N = 1{,}000$ with $\rho \le 0.3$. Badly
  oversized, as expected.
- **`dsr_trueN_estV` and `dsr_trueN_oracleV`** (DSR with the true $N$): FWER 0–1.1% for
  $\rho \le 0.3$, and 2.2–3.2% (`estV`) / 0–0.65% (`oracleV`) at $\rho = 0.7$. Very
  conservative: a DSR "rejection at 95%" is far stricter than 5% FWER.
- **`dsr_N/10`** (trials undercounted tenfold): at $N = 10$ this reduces to undeflated PSR
  (17.0–42.0%). At $N = 100$ it gives 5.4–10.1%, and at $N = 1{,}000$ it gives 1.3–9.1%.
  Moderate undercounting is not reliably absorbed by DSR's conservatism, contrary to
  expectation 7.
- **`dsr_impliedN`** (BLdP eq. 9 from average sample correlation): close to `dsr_trueN_estV`
  for $\rho \le 0.3$ (0–1.6%). At $\rho = 0.7$ it rises to 4.0–6.5% (Wilson lower bound above
  5% in 3 of 36 cells), because it shrinks $N$ while the cross-sectional variance input already
  reflects correlation.
- **`holm_psr`** (Holm over the $N$ per-trial PSR(0) p-values): mostly at or below 5%, but its
  95% Wilson lower bound exceeds 5% in 4 of 36 cells—three $t_5$ cells at $\rho = 0$
  ($N = 1{,}000, T = 250$: 9.9%, Wilson `[8.7, 11.3]`; $N = 100, T = 250$: 7.7%, `[6.6, 9.0]`;
  $N = 1{,}000, T = 1{,}250$: 7.2%, `[6.2, 8.5]`) and one borderline normal cell
  ($N = 100, T = 1{,}250, \rho = 0$: 6.2%, `[5.3, 7.4]`). The normal approximation behind PSR
  loses accuracy in the far tail ($\alpha / N = 5 \times 10^{-5}$) for fat-tailed returns.
- **`lzl_max`** (best SR against the exact mean and sd of the maximum, true $\rho$): 4.5–8.3%.
  Its 95% Wilson lower bound exceeds 5% in 15 of 36 cells (largest: 8.3% at $N = 1{,}000,
  T = 250, \rho = 0$, normal; 8.2% at $N = 100, T = 1{,}250, \rho = 0$, normal; 7.3% at
  $N = 1{,}000, T = 1{,}250, \rho = 0$, $t_5$). Because the maximum of normals is right-skewed
  (Gumbel-like), its right tail is heavier than a normal approximation assumes.

Expectation 7 is therefore mixed:

- confirmed for rules 1–2 and 5; rule 7 is near 5% only loosely (Wilson lower bound above 5%
  in 15 of 36 cells, up to 8.3%);
- refuted for rule 3 in most cells (26 of 36 cells have Wilson lower bound > 5%);
- only approximately confirmed for rule 6, which breaks down under fat tails and many trials.

## 5. 1/N versus optimised portfolios

Files: `results/portfolio/tests.csv`, `rules.csv`, `block_sensitivity.csv`,
`calibrated_blocks.csv`, `mcs.csv`, `summary.json`.

Data: Kenneth R. French Data Library, vintage `202610` (CRSP), value-weighted monthly returns
of 10 industry and 25 size/book-to-market portfolios minus the one-month T-bill. SHA-256
checksums are recorded in `results/portfolio/summary.json`. Rules are re-estimated monthly on
the previous 120 months. Out-of-sample period: 1973-07 to 2026-10 (640 months).

**Primary test** (fixed in DESIGN 5.4 before the run): LW studentized circular block bootstrap,
two-sided, $M = 4{,}999$, block 9, Romano–Wolf adjusted over the 8 comparisons against 1/N,
full period, $\alpha = 0.05$. **Result: no rule is significantly different from 1/N.**

| Dataset | Rule | SR (monthly) | 95% CI (`boot_ts`) | SR − SR(1/N) | raw $p$ | Romano–Wolf $p$ | JKM $p$ |
|---|---|---|---|---|---|---|---|
| ind10 | 1/N | 0.159 | [0.069, 0.249] | | | | |
| ind10 | `inverse_vol` | 0.163 | [0.072, 0.253] | 0.004 | 0.181 | 0.481 | 0.192 |
| ind10 | `gmv_sample` | 0.167 | [0.087, 0.246] | 0.008 | 0.804 | 0.804 | 0.794 |
| ind10 | `gmv_lw` | 0.172 | [0.091, 0.253] | 0.014 | 0.632 | 0.689 | 0.616 |
| ind10 | `hrp` | 0.165 | [0.076, 0.254] | 0.006 | 0.362 | 0.557 | 0.362 |
| ff25 | 1/N | 0.158 | [0.067, 0.249] | | | | |
| ff25 | `inverse_vol` | 0.162 | [0.071, 0.254] | 0.004 | 0.032 | 0.119 | 0.010 |
| ff25 | `gmv_sample` | 0.242 | [0.151, 0.333] | 0.084 | 0.023 | 0.102 | 0.016 |
| ff25 | `gmv_lw` | 0.234 | [0.139, 0.329] | 0.076 | 0.012 | 0.063 | 0.009 |
| ff25 | `hrp` | 0.162 | [0.071, 0.254] | 0.004 | 0.216 | 0.481 | 0.204 |

Annualized SR ($\times \sqrt{12}$, iid scaling) for the `ff25` minimum-variance rules: 0.84
(sample) and 0.81 (Ledoit–Wolf), against 0.55 for 1/N. Mean monthly turnover is 0.82 for `ff25`
sample GMV, 0.34 for `ff25` Ledoit–Wolf GMV, and 0.018 for 1/N. Transaction costs are not
modelled and would work against the GMV rules.

Secondary evidence:

- Unadjusted, three `ff25` comparisons have $p < 0.05$ by JKM (the test DeMiguel, Garlappi &
  Uppal used) and three by the bootstrap. This illustrates how a 1/N comparison can appear
  significant without multiplicity control.
- Holm-adjusted JKM and LW HAC p-values are all above 0.05.
- In both the DGU era (1973-07 to 2004-11) and post-publication (2004-12 to 2026-10), the
  smallest Romano–Wolf adjusted p-value is 0.139.
- Block-size sensitivity (`block_sensitivity.csv`): for every $b \in \{4, 6, 8, 10\}$, all
  adjusted p-values stay above 0.05 (`ff25` Ledoit–Wolf GMV: 0.051–0.064). At $b = 2$,
  `ff25:gmv_lw` dips to 0.046; with $b = 1$ (Boot-IID, treating months as independent with the
  iid SE), two `ff25` comparisons fall below 0.05 (`inverse_vol` 0.042, `gmv_lw` 0.042).
- **LW Algorithm 3.1 block calibration** (`calibrated_blocks.csv`, $K = 500$ pseudo series,
  $M_{\text{cal}} = 299$, candidates $\{1, 2, 4, 6, 8, 10\}$): for `ff25`, the three
  comparisons with small raw p-values calibrate to $b = 8$ (`gmv_lw`, raw $p = 0.014$;
  `gmv_sample`, raw $p = 0.022$) and $b = 6$ (`inverse_vol`, raw $p = 0.031$), right next to
  the pre-registered $b = 9$, and `hrp` calibrates to $b = 4$ ($p = 0.189$). For `ind10`,
  `inverse_vol` calibrates to $b = 10$ ($p = 0.187$) and the remaining three to $b = 1$
  ($p = 0.344$–$0.786$). The calibrated blocks corroborate the primary $b = 9$ conclusion.
- **Model Confidence Set on out-of-sample squared excess returns** (`mcs.csv`, Hansen–Lunde–Nason
  max statistic, stationary bootstrap, size 0.10, block 9, 1,000 replications): on both `ind10`
  and `ff25`, **`gmv_lw` is the sole model retained in the MCS** (`ind10` mean squared excess
  return $0.00130$ vs $0.00137$–$0.00194$, all other $p \le 0.003$; `ff25` $0.00143$ vs
  $0.00163$–$0.00280$, all other $p = 0.000$). Shrinkage minimum-variance clearly reduces
  out-of-sample variance, even though its Sharpe-ratio gain over 1/N does not survive
  Romano–Wolf multiplicity control.

## 6. Limitations

- **Quick profile grid.** `mc-quick` runs 2,000 replications per cell for all seven coverage
  methods (SE 0.49 pp) and DSR, and 5,000 for LW Table 1. Larger profiles (`configs/mc_mid.toml`
  and `configs/mc_full.toml`: 10,000 replications, $B = 999$, adding $T = 500$, SR = 0.5, and
  $N = 10{,}000$) have timing pilots in `results/mc-mid/` and `results/mc-full/` (about 69
  CPU-hours for `mc-full`) and can be run resumable in sessions:

  ```sh
  uv run python scripts/run_with_retry.py --log runs/mc-full/retry.log -- \
      uv run sharpecheck mc run --config configs/mc_full.toml --workers 3 --max-minutes 40
  uv run sharpecheck mc report --config configs/mc_full.toml
  ```

- **Fixed bootstrap block size and HAC bandwidth in the main grid.** The main `mc-quick` grid
  uses $\text{round}(T^{1/3})$ for `boot_ts` and Andrews (1991) for HAC. The sensitivity study
  in section 2 (`results/sensitivity/`) shows that larger bandwidths / matched block-SE
  bootstrap rescue `regime` at $T \ge 1{,}000$, while `garch-t7` still under-covers (91.1% at
  $b = 100, T = 2{,}520$). Fixed-$b$ asymptotics (Kiefer–Vogelsang) were not tested.
- **DGP choices drive the headline.** The GARCH ($\alpha + \beta = 0.98$) and regime
  ($p_{11} = 0.98, p_{22} = 0.90$) parameters are persistent but typical of daily equity
  returns; milder persistence would produce milder shortfalls.
- **Truth is the population SR.** The small-sample upward bias of $\widehat{\text{SR}}$ counts
  against coverage, as intended. For `crash` at SR = 0.3, it reaches 0.060 at $T = 60$ and
  0.014 at $T = 250$ (`sr_variance.csv`).
- **Portfolio study.** Results are tied to data vintage `202610`, which the Ken French library
  revises. The out-of-sample monthly return panel (10 series $\times$ 640 months) is not
  committed because the library's files carry a Fama and French copyright notice with no
  redistribution terms, so the portfolio p-values cannot be regenerated from this repository
  after a library revision (DESIGN section 13, item 16). There are no transaction costs,
  turnover drifts weights with excess rather than total returns, and there is no numerical
  comparison with DGU's tables (different sample).
- **CI.** GitHub Actions runs lint (`ruff`, `mypy --strict`) and `pytest` on Ubuntu (Python
  3.11, 3.13) and Windows (Python 3.13) on pushes to `main` and pull requests.
