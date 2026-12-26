# PBO / CSCV Verification & Convention-Divergence Audit (`sharpecheck.pbo`)

This audit verifies `sharpecheck.pbo` against the analytical derivations and published targets
of Bailey, Borwein, López de Prado and Zhu (*The Probability of Backtest Overfitting*, J.
Comput. Finance 20(4), 2017; SSRN 2326253; Nov 2014 working paper for Sec. 7 and Figure 6),
reproduces all 48 rows of Figure 6 at $K = 1{,}000$ matrices per cell, and quantifies the exact
divergences caused by undocumented convention choices and implementation bugs in published PBO
packages.

> **Verification boundary:** Third-party packages (`pypbo`, `fynance`, `sharpebench`, R `pbo`
> 1.3.5) were audited **from source text at pinned commit SHAs only** and were **not installed
> or executed live**. Every differential comparison below evaluates faithful specification
> profiles (`sharpecheck.pbo.PBO_PROFILES`, marked `execution_mode="spec_model"`) built from
> line-verified source logic using `sharpecheck`'s own vetted scientific stack (`numpy`/`scipy`).

![CSCV Figure 6 Verification and Convention Audit](figures/pbo_audit.png)

## 1. Executive Findings

1. **Canonical CSCV matches Eq. 7.2 `Prob_EVT` and single-split `Prob_MC` across all 48 Figure 6
   rows, but does not reproduce the paper's `Mean_CSCV` excess.** Across all 36 `SR > 0` rows
   ($S = 10$, $K = 1{,}000$ panels per cell, seed `12345`), our Eq. 7.2 oracle (`N - 1` noise
   trials) matches published `Prob_EVT` within **0.0035**, and our canonical CSCV mean tracks
   `Prob_EVT` with a mean absolute error of **0.0039** (compared to the paper's reported 2.1%
   MAE). By contrast, published `Mean_CSCV` exceeds our canonical CSCV by up to **+0.092**
   ($z = -50.5$ standard errors at `SR = 2, T = 1000, N = 500`).
2. **Raw iid noise ($\mathbb{E}[\text{PBO}] \approx 0.5$) and Bailey et al.'s full-sample
   constrained noise ($\mathbb{E}[\text{PBO}] \approx 1.0$) are distinct test targets.** Every
   `SR = 0` row of Figure 6 re-centres each column to full-sample Sharpe 0, forcing
   $\text{mean}_{\text{OOS}} = -\text{mean}_{\text{IS}}$ and giving `1.0000` across all 12 rows.
   Testing both generators is mandatory.
3. **Finite-$S$ block correlation makes single-panel PBO error bars ~36× wider than the paper's
   binomial bound.** At $N = 100, S = 16$ ($C = 12{,}870$), the binomial $\sigma \le 1/(2\sqrt{C})
   = 0.0044$ ignores block overlap; actual single-panel noise SD is **~0.16**.
4. **Silent convention differences shift real-data PBO by 6–11 percentage points and flip
   qualitative conclusions.** On 100 years of Ken French 25 Size/Book-to-Market portfolios
   ($T = 1{,}204$ monthly excess returns, $N = 25$, $S = 16$, CRSP vintage `202610`), the
   unaligned length ($1204 \bmod 16 = 4$) drives a **10.6 pp** spread across libraries (`0.5003`
   to `0.6067`). Even after explicit trimming to $T = 1{,}200$, odd-$N$ $\lambda \le 0$ inflates
   PBO by **+6.24 pp** (`0.6067` vs canonical `0.5443`), non-integrated "SD2" falsely rejects
   true second-order stochastic dominance (`False` vs canonical `True`), and R `pbo`'s reversed
   and swapped `lm(rn_pairs)` reports degradation slope **`+0.271`** instead of **`-0.777`**
   alongside $+\infty$ logits.

## 2. Exact Mathematical Reference Laws (D1–D4)

- **D1 (Pure noise exact expectation, `noise_pbo`):** With independent rows, exchangeable
  columns, and a tie-free metric, the OOS rank $\bar r_{n^*}$ is uniform on $\{1, \dots, N\}$
  for every combination, so $\mathbb{E}[\text{PBO}]$ equals the single-split probability exactly
  for every $S$ and $T$:

| Convention | Rule & logit denominator | $N$ even | $N$ odd |
|---|---|---:|---:|
| Canonical (`sharpecheck`) | $\lambda < 0$, $\bar\omega = \bar r / (N + 1)$ | $1/2$ | $1/2 - 1/(2N)$ |
| `pypbo`, `fynance`, `sharpebench` | $\lambda \le 0$, $\bar\omega = \bar r / (N + 1)$ | $1/2$ | $1/2 + 1/(2N)$ |
| R `pbo` 1.3.5 | $\lambda \le 0$, $\bar\omega = \bar r / N$ ($\lambda = +\infty$ at $r = N$) | $1/2$ | $1/2 - 1/(2N)$ |
| Bailey et al. Def. 2.2 (p. 10) | literal $\bar r < N / 2$ | $1/2 - 1/N$ | $1/2 - 1/(2N)$ |

- **D2 (Finite-$S$ variance):** Because $\binom{S}{S/2}$ combinations reuse the same $S$ blocks,
  indicators are strongly positively correlated. Simulated single-panel SD on iid noise is
  $\approx 0.28$ ($N = 10, S = 4$), $\approx 0.23$ ($N = 10, S = 16$), and $\approx 0.16$
  ($N = 100, S = 16$).
- **D3 (Full-sample constrained generator):** Under `paper_panel()` (Nov 2014 Sec. 6/7 & Snippet
  1, $\text{freq} = 365.25 \cdot 5/7$), $\text{SR}_{\text{OOS}} \approx 2\,\text{SR} -
  \text{SR}_{\text{IS}}$, $\text{Var}[\text{SR}_{\text{IS}}] = (\text{freq} + \text{SR}^2/2)/T$
  (halved by the constraint), median OOS SR $\approx 0$, and $\text{Prob\_Loss} \approx \text{PBO}$.
- **D4 (EVT oracle, `evt_pbo`):** Eq. 7.2 with $N - 1$ noise trials reproduces all 30 non-zero
  `SR > 0` `Prob_EVT` entries within **0.0035**. Snippet 2 (p. 31) prints `trials = N`, which
  misses published `Prob_EVT` by up to **0.019** at $N = 10$ — confirming the published table
  used $N - 1$.

## 3. Full 48-Row Figure 6 Reproduction ($S = 10$, $K = 1{,}000$, seed `12345`)

Derived CSV: [`results/pbo/figure6_reproduction.csv`](../results/pbo/figure6_reproduction.csv);
JSON summary: [`results/pbo/summary.json`](../results/pbo/summary.json).

- **All 12 `SR = 0` rows** ($T \in \{500, 1000, 2500\} \times N \in \{500, 100, 50, 10\}$):
  canonical `Mean_CSCV = 1.0000`, `Std_CSCV = 0.0000`, `Prob_MC = 1.0000`, `Prob_EVT >= 0.999999`,
  matching all 12 published rows.
- **Aggregate `SR > 0` accuracy (36 rows):**
  - `max |EVT(N-1) - paper Prob_EVT|` = **0.0035**
  - `MAE |our CSCV - EVT(N-1)|` = **0.0039** (`max` = 0.0220 at `(1, 500, 10)`)
  - `MAE |our Prob_MC - EVT(N-1)|` = **0.0062**
  - `max |Prob_Loss - PBO|` across all 48 rows = **0.0165**

| SR | T | N | Our CSCV ± SD | Paper CSCV ± SD | Our MC | Paper MC | EVT ($N{-}1$) | Paper EVT | Our − Paper CSCV ($z$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 500 | 0.993 ± 0.006 | 0.993 ± 0.007 | 0.991 | 0.991 | 0.994 | 0.994 | −0.000 (−0.5) |
| 1 | 1000 | 500 | 0.872 ± 0.037 | 0.893 ± 0.032 | 0.856 | 0.872 | 0.869 | 0.870 | −0.021 (−18.0) |
| 1 | 2500 | 500 | 0.480 ± 0.027 | **0.561** ± 0.022 | 0.498 | 0.487 | 0.476 | 0.476 | **−0.081 (−95.5)** |
| 1 | 500 | 100 | 0.927 ± 0.022 | 0.929 ± 0.023 | 0.924 | 0.924 | 0.924 | 0.926 | −0.002 (−2.3) |
| 1 | 1000 | 100 | 0.719 ± 0.038 | 0.755 ± 0.034 | 0.727 | 0.743 | 0.715 | 0.713 | −0.036 (−30.3) |
| 1 | 2500 | 100 | 0.297 ± 0.054 | **0.371** ± 0.034 | 0.284 | 0.296 | 0.291 | 0.288 | **−0.074 (−43.7)** |
| 1 | 500 | 50 | 0.867 ± 0.030 | 0.870 ± 0.031 | 0.860 | 0.878 | 0.860 | 0.859 | −0.003 (−3.4) |
| 1 | 1000 | 50 | 0.628 ± 0.039 | 0.666 ± 0.035 | 0.636 | 0.628 | 0.622 | 0.626 | −0.038 (−30.4) |
| 1 | 2500 | 50 | 0.216 ± 0.059 | **0.288** ± 0.047 | 0.213 | 0.199 | 0.218 | 0.220 | **−0.072 (−38.9)** |
| 1 | 500 | 10 | 0.630 ± 0.067 | 0.618 ± 0.054 | 0.643 | 0.650 | 0.608 | 0.608 | +0.012 (+5.6) |
| 1 | 1000 | 10 | 0.376 ± 0.078 | 0.399 ± 0.054 | 0.385 | 0.354 | 0.359 | 0.360 | −0.023 (−9.3) |
| 1 | 2500 | 10 | 0.087 ± 0.052 | 0.123 ± 0.048 | 0.087 | 0.093 | 0.086 | 0.086 | −0.036 (−21.8) |
| 2 | 500 | 500 | 0.613 ± 0.034 | **0.679** ± 0.037 | 0.587 | 0.614 | 0.599 | 0.601 | **−0.066 (−62.0)** |
| 2 | 1000 | 500 | 0.209 ± 0.058 | **0.301** ± 0.038 | 0.222 | 0.213 | 0.204 | 0.204 | **−0.092 (−50.5)** |
| 2 | 2500 | 500 | 0.002 ± 0.005 | 0.011 ± 0.011 | 0.002 | 0.000 | 0.002 | 0.002 | −0.009 (−55.5) |
| 2 | 500 | 100 | 0.416 ± 0.041 | **0.488** ± 0.035 | 0.414 | 0.413 | 0.403 | 0.405 | **−0.072 (−54.9)** |
| 2 | 1000 | 100 | 0.100 ± 0.049 | **0.163** ± 0.045 | 0.102 | 0.098 | 0.099 | 0.099 | **−0.063 (−40.5)** |
| 2 | 2500 | 100 | 0.000 ± 0.002 | 0.004 ± 0.006 | 0.001 | 0.002 | 0.001 | 0.001 | −0.004 (−50.1) |
| 2 | 500 | 50 | 0.325 ± 0.052 | **0.393** ± 0.040 | 0.322 | 0.300 | 0.315 | 0.312 | **−0.068 (−41.5)** |
| 2 | 1000 | 50 | 0.070 ± 0.042 | 0.113 ± 0.044 | 0.070 | 0.068 | 0.067 | 0.066 | −0.043 (−32.7) |
| 2 | 2500 | 50 | 0.000 ± 0.001 | 0.002 ± 0.004 | 0.001 | 0.000 | 0.000 | 0.000 | −0.002 (−41.3) |
| 2 | 500 | 10 | 0.139 ± 0.062 | 0.186 ± 0.054 | 0.135 | 0.146 | 0.137 | 0.137 | −0.047 (−23.7) |
| 2 | 1000 | 10 | 0.022 ± 0.024 | 0.041 ± 0.027 | 0.020 | 0.011 | 0.023 | 0.023 | −0.019 (−25.0) |
| 2 | 2500 | 10 | 0.000 ± 0.000 | 0.000 ± 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | +0.000 (+3.2) |
| 3 | 500 | 500 | 0.159 ± 0.055 | **0.247** ± 0.043 | 0.146 | 0.174 | 0.149 | 0.148 | **−0.088 (−50.5)** |
| 3 | 1000 | 500 | 0.005 ± 0.009 | 0.020 ± 0.017 | 0.001 | 0.005 | 0.005 | 0.005 | −0.015 (−53.7) |
| 3 | 2500 | 500 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (0.0) |
| 3 | 500 | 100 | 0.069 ± 0.041 | **0.124** ± 0.042 | 0.076 | 0.075 | 0.068 | 0.068 | **−0.055 (−42.8)** |
| 3 | 1000 | 100 | 0.001 ± 0.004 | 0.007 ± 0.008 | 0.000 | 0.001 | 0.002 | 0.002 | −0.006 (−50.4) |
| 3 | 2500 | 100 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (0.0) |
| 3 | 500 | 50 | 0.044 ± 0.032 | 0.088 ± 0.037 | 0.039 | 0.048 | 0.045 | 0.045 | −0.044 (−43.6) |
| 3 | 1000 | 50 | 0.001 ± 0.003 | 0.004 ± 0.006 | 0.002 | 0.002 | 0.001 | 0.001 | −0.003 (−39.4) |
| 3 | 2500 | 50 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (0.0) |
| 3 | 500 | 10 | 0.013 ± 0.017 | 0.028 ± 0.022 | 0.016 | 0.010 | 0.015 | 0.015 | −0.015 (−28.4) |
| 3 | 1000 | 10 | 0.000 ± 0.001 | 0.001 ± 0.002 | 0.000 | 0.000 | 0.000 | 0.001 | −0.001 (−31.0) |
| 3 | 2500 | 10 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (0.0) |

### Diagnostic on the Paper's `Mean_CSCV` Excess

At `(SR = 2, T = 1000, N = 100)` (paper `Mean_CSCV = 0.163`, `Prob_EVT = 0.099`, canonical CSCV
`0.100`), we ruled out the obvious estimator-convention explanations:
- varying $S \in \{2, 4, 8, 10\}$ ($K = 100$ panels) gives `0.140 / 0.115 / 0.100 / 0.106` (with `Std_CSCV` matching
  the paper best at $S = 10$);
- replacing median OOS with mean OOS (Conclusions p. 28) gives `0.106`;
- integrating a Gaussian KDE of the logits (Scott / Silverman bandwidth) gives `0.107`;
- averaging per-block Sharpe ratios instead of joining blocks gives `0.109`;
- using constant full-sample standard deviation gives `0.104`.

Solving $\text{evt\_pbo}(\text{SR}, c T, N) = \text{paper Mean\_CSCV}$ for the implied effective
sample-size ratio $c = T_{\text{eff}} / T$ reveals a striking **$N$-independent** pattern:
$c \approx 0.97$ at `(SR=1, T=500)`, `0.90` at `(1, 1000)`, `0.85` at `(1, 2500)`, `0.84` at
`(2, 500)`, `0.835` at `(2, 1000)`, and `0.825` at `(3, 500)` — constant to ~2–3 digits across
$N \in \{10, 50, 100, 500\}$. Because the authors' CSCV code and the 2017 SSRN 2568435 appendix
are unavailable, this remains an open question for the authors rather than a confirmed erratum,
and `sharpecheck` targets `Prob_EVT` rather than `Mean_CSCV` where the two diverge.

## 4. Pinned-SHA Differential Implementation Audit

Derived CSV: [`results/pbo/differential_audit.csv`](../results/pbo/differential_audit.csv). All
third-party columns are specification models (`execution_mode="spec_model"`) constructed from
text inspection at the pinned SHAs below; none was installed or run live.

### Synthetic Diagnostic Scenarios (7 targeted bug triggers)

| Scenario | Canonical | `pypbo` `@4d723f0` | `fynance` `@1ae9d03` | `sharpebench` `@7b199c5` | R `pbo` `@64b3545` | Def. 2.2 |
|---|---|---|---|---|---|---|
| `even_n_noise` ($T{=}1008, N{=}10, S{=}16$) | 0.6209 | 0.6209 | 0.6209 | 0.6209 | 0.6209 (`+inf` logit) | **0.5346** |
| `odd_n_median_rank` ($N{=}5, S{=}2, \bar r{=}3$) | 0.0000 | **1.0000** | **1.0000** | **1.0000** | 0.0000 | 0.0000 |
| `oos_all_tied` ($N{=}4, S{=}2$, all OOS=0.5) | 0.5000 | **1.0000** | **1.0000** | **1.0000** (min-rank) | 0.5000 | 0.5000 |
| `non_divisible_t_mod_s` ($T{=}1000, S{=}16$) | `ValueError` | 0.4347 (992 rows) | 0.4452 (uneven) | 0.4452 (uneven) | 0.4688 (992 skipped) | `ValueError` |
| `nan_column` (all-NaN col 2, $N{=}5$) | `ValueError` | **0.0000** | **0.0000** | `ValueError` | **0.6905** (silent skip) | `ValueError` |
| `constant_positive_col` (+0.01 col 1) | `ValueError` | `ValueError` | **0.0000** (`+1e6`) | **0.9286** (SR=0) | `ValueError` | `ValueError` |
| `paper_sr0_degradation` ($T{=}1000, N{=}50$) | slope **−0.944** | −0.944 | −0.944 | −0.944 | slope **−0.001**, int **−1.023** | −0.944 |

In addition, on the mean-preserving spread `{0, 0}` vs `{-1, 1}` (`test_second_order_dominance_is_an_integral`),
integrated `SD2` holds (`sd2 = [0.0, 0.5, 0.0]`, `second_order = True`) while non-integrated
`F_bench - F_sel` (`pypbo`, R `pbo`) falsely returns `second_order = False` (`min = -0.5`).

### Real-Data Empirical Audit: Ken French Portfolios (1926–2026, CRSP vintage `202610`)

Using cached local downloads (`data/raw/`, gitignored; zero network calls) of value-weighted
monthly excess returns over 1-month T-bills ($T = 1{,}204$ months, July 1926 – October 2026;
$1204 \bmod 16 = 4$; explicitly trimmed to $T = 1{,}200$ for aligned comparisons, $S = 16$,
$C = 12{,}870$):

| Dataset | Profile | Status | Rows used | PBO | Degrad. slope | SD2 holds | $+\infty$ logit |
|---|---|---|---:|---:|---:|---|---|
| `ff25` full ($T{=}1204, N{=}25$) | `canonical` | `ValueError` | 0 | — | — | — | No |
| `ff25` full ($T{=}1204, N{=}25$) | `pypbo` | ok | 1200 (drop 4) | **0.6067** | −0.777 | **False** | No |
| `ff25` full ($T{=}1204, N{=}25$) | `fynance` / `sharpebench` | ok | 1204 (uneven) | **0.5748** | −0.819 | True | No |
| `ff25` full ($T{=}1204, N{=}25$) | `r_pbo` | ok | 1200 (skip 4) | **0.5003** | **+0.260** | **False** | **Yes** |
| `ff25` trimmed ($T{=}1200, N{=}25$) | `canonical` | ok | 1200 | **0.5443** | −0.777 | **True** | No |
| `ff25` trimmed ($T{=}1200, N{=}25$) | `pypbo` | ok | 1200 | **0.6067** | −0.777 | **False** | No |
| `ff25` trimmed ($T{=}1200, N{=}25$) | `fynance` / `sharpebench` | ok | 1200 | **0.6067** | −0.777 | True | No |
| `ff25` trimmed ($T{=}1200, N{=}25$) | `r_pbo` | ok | 1200 | 0.5443 | **+0.271** | **False** | **Yes** |
| `ind10` full ($T{=}1204, N{=}10$) | `pypbo` / `fynance` / `r_pbo` | ok | 1200 / 1204 / 1200 | **0.3789 / 0.3495 / 0.4301** | −0.911 / −0.904 / **+0.226** | False | No / No / **Yes** |
| `ind10` trimmed ($T{=}1200, N{=}10$) | `canonical` vs `def22` | ok | 1200 | **0.3789** vs **0.3141** | −0.911 | False | No |

## 5. 13-Test Divergence-Catching Battery (`tests/test_pbo.py`)

All 13 checks from the specification plus direct-loop verification for all four `block_policy`
modes, `ddof` invariance, and differential profile assertions pass under `uv run pytest
tests/test_pbo.py --runslow`:

1. **Noise mean, even $N$** (`test_raw_noise_mean_even_n`): $K = 200$, $T = 1008, N = 10, S = 16$
   verifies canonical $\approx 0.500$ and Def. 2.2 $\approx 0.400$.
2. **Noise mean, odd $N$, exact & simulated** (`test_noise_law_exact_by_enumeration`,
   `test_noise_pbo_table`, `test_raw_noise_mean_odd_n_simulated`,
   `test_median_rank_gives_lambda_zero_and_rule_decides`,
   `test_logits_finite_at_extremes_vs_r_pbo_infinity`): distinguishes $\lambda < 0$, $\lambda \le 0$,
   $\omega = r/N$, and Def. 2.2.
3. **Paper generator `SR = 0`** (`test_paper_generator_sr0_is_one`): verifies PBO $> 0.99$ and
   single-split `prob_mc_single_split == True`.
4. **Figure 6 regression** (`test_figure6_prob_evt`): checks 9 rows against `Prob_EVT` and
   `Prob_MC` and asserts the recorded divergence from `Mean_CSCV` where paper `CSCV - EVT > 0.05`.
5. **EVT cross-check** (`test_evt_oracle_matches_all_48_figure6_rows_and_snippet2_quirk`,
   `test_cscv_mean_matches_evt_oracle`): checks all 48 `FIGURE6_TABLE` rows, verifies Snippet 2's
   `trials = N` error, and validates CSCV vs `evt_pbo` on an independent seed.
6. **Probability of loss $\approx$ PBO** (`test_figure6_prob_evt`,
   `test_ddof_invariance_on_ranks_and_threshold_effect`): checks $|\text{Prob\_Loss} - \text{PBO}|
   \le 0.02$ and `ddof` invariance of ranks.
7. **Split integrity & $T \bmod S \ne 0$** (`test_combination_count_and_split_integrity`,
   `test_matches_direct_loop_all_block_policies`, `test_non_divisible_t_mod_s_policies`): checks
   $C(16, 8) = 12{,}870$, direct-loop agreement to `1e-12` across all 4 policies and `ddof`, and
   loud `strict` refusal.
8. **Ties** (`test_ties_average_rank_vs_min_rank`): verifies average rank gives $\lambda = 0$
   whereas min-rank (`sharpebench`) inflates PBO to `1.0`.
9. **NaN / zero variance** (`test_refusals_are_loud`,
   `test_column_constant_in_one_half_is_refused`): refuses NaN, constant columns, and half-constant
   columns loudly.
10. **Degradation regression** (`test_degradation_recovers_planted_line_and_r_swapped_bug`,
    `test_degradation_nan_when_is_winner_sr_is_constant`): recovers exact planted `(a, b)`,
    reproduces R `pbo`'s swapped/reversed fit, and returns `NaN` when undefined.
11. **Second-order stochastic dominance** (`test_second_order_dominance_is_an_integral`,
    `test_dominance_on_cscv_output`): distinguishes true integral SD2 from non-integrated CDF
    difference.
12. **Permutation & block-reversal invariance** (`test_permutation_and_block_reversal_invariance`).
13. **Variance sanity (slow)** (`test_noise_sd_at_n100_s16`): verifies single-panel noise SD $\in
    (0.13, 0.19)$ at $N = 100, S = 16$.

## 6. CLI & Reproduction Commands

```sh
# Run CSCV PBO on any multi-column CSV return panel
uv run sharpecheck pbo run panel.csv --blocks 16 --rule lt --json

# Run the pinned-SHA differential convention audit (synthetic + cached Ken French)
uv run sharpecheck pbo audit --synthetic --ken-french --out results/pbo

# Reproduce the full 48-row Figure 6 study (K = 1000, S = 10, checkpointed) and 300 DPI figure
uv run sharpecheck pbo study --reps 1000 --blocks 10 --seed 12345 --workers 3 \
    --run-dir runs/pbo-fig6 --with-differential --ken-french \
    --out results/pbo --figure docs/figures/pbo_audit.png
```
