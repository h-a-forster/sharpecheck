# Exact Rational Ledger & Convention-Divergence Audit (`sharpecheck.ledger`)

`sharpecheck.ledger` provides an exact rational (`fractions.Fraction`) reference engine for
portfolio accounting and performance metrics, paired with mathematically certified closed
rational enclosures (`Enclosure`) for irrational quantities and an empirical audit of
common library convention divergences.

## 1. Exact Arithmetic & Certified Enclosures

Every rational quantity is computed exactly in `fractions.Fraction`:

- **Portfolio accounting (`PortfolioLedger`, `Trade`, `LedgerHistory`)**: cash, share
  positions, proportional basis-point fees (`notional * fee_bps / 10_000`), fixed
  commissions, mark-to-market equity curve, simple period returns, gross turnover
  (`traded_notional / reference_equity`), and one-way turnover (`gross_turnover / 2`).
- **Return-series exact rationals (`evaluate_returns`)**: terminal wealth
  $W_T = \prod_{t=0}^{T-1}(1 + r_t)$, cumulative return $W_T - 1$, arithmetic mean,
  excess mean, sample variance (`ddof=0` or `ddof=1`), maximum drawdown
  $\text{MDD} = 1 - W_{\text{trough}} / W_{\text{peak}}$ with exact peak/trough/recovery
  indices and underwater duration, and the Omega ratio
  $\Omega(\tau) = \sum \max(r_t - \tau, 0) / \sum \max(\tau - r_t, 0)$.

Irrational quantities (volatility, Sharpe, Sortino, geometric mean, CAGR, Calmar, and
log-return metrics) return an `Enclosure(lo, hi, exact, reason)` satisfying
$\text{lo} \le x_{\text{true}} \le \text{hi}$:

- **Square roots (`sqrt_enclosure`)** use exact integer square roots (`math.isqrt`),
  returning an exact `Fraction` whenever the radicand is a rational square and a bracket
  of width $\le 2^{-b}$ (default $b = 192$, $> 57$ decimal digits) otherwise.
- **Sharpe and Sortino ratios** fold the square root once via
  $\text{sign}(\bar{u}) \sqrt{P \cdot \bar{u}^2 / v}$, avoiding interval-division widening
  and preserving exactness whenever the ratio is rational.
- **Logarithms, exponentials, and rational powers (`ln_enclosure`, `exp_enclosure`,
  `pow_rational_enclosure`)** use range reduction with outward-rounded dyadic interval
  arithmetic and proven Taylor remainder bounds.
- **Certified downstream bounds**: `to_float_bounds()` uses `math.nextafter` so
  $\text{Fraction}(f_{\text{lo}}) \le \text{lo} \le \text{hi} \le \text{Fraction}(f_{\text{hi}})$;
  `to_decimal_bounds(digits)` uses `ROUND_FLOOR` and `ROUND_CEILING` for certified
  arbitrary-precision decimal enclosures.

Statistically undefined quantities (zero volatility, zero downside deviation, zero
drawdown, zero downside mass, insufficient observations for `ddof=1`) return an undefined
`Enclosure` (`is_defined=False`, `to_float() == nan`, explicit `reason`). Invalid inputs
(empty series, non-finite values, simple return $< -1$, non-positive `periods_per_year`,
disallowed short/margin violations) raise `ValueError`.

## 2. Portfolio Ledger Invariants

For every bar $t \ge 1$, the ledger preserves two exact rational identities verified in
`tests/test_ledger.py`:

1. **Mark-to-market P&L attribution**:
   $$E_t - E_{t-1} = \sum_a q_{t-1,a}(p_{t,a} - p_{t-1,a}) + \sum_{k \in \text{trades}_t} \Delta q_k (p_{t,a_k} - p_k^{\text{exec}}) - \text{fees}_t$$
2. **Compounding consistency**:
   $$\prod_{t=1}^{N-1} (1 + r_t) - 1 = \frac{E_{N-1} - E_0}{E_0}$$

## 3. Convention-Divergence Audit (Ken French Data, 1926–2026)

Performance libraries differ silently on denominators, risk-free subtraction, return
compounding, and annualization. Using raw decimal percent strings parsed directly into
exact `Fraction` values (zero intermediate `float64` rounding) across **36 value-weighted
equity portfolios** from the Kenneth R. French Data Library (**1,204 consecutive months**,
July 1926 to October 2026, 36,648 calendar days, CRSP vintage `202610`), we quantify exact
relative and absolute distortions relative to the canonical definitions:

- **Datasets**: `F-F_Research_Data_Factors_CSV.zip` (`Mkt = Mkt-RF + RF`, monthly `RF`,
  SHA-256 `f1a8f8fbe751f733...`), `10_Industry_Portfolios_CSV.zip` (10 portfolios,
  SHA-256 `33f09b685ca02435...`), `25_Portfolios_5x5_CSV.zip` (25 portfolios,
  SHA-256 `2620276e6c6bc05e...`). Raw downloads remain gitignored in `data/raw/`; derived
  summaries are saved in `results/ledger/`.

| Convention pair (alternative vs reference) | Metric | Median rel. diff | Min | Max |
|---|---|---:|---:|---:|
| Additive log drawdown $-\ln(1-\text{MDD})$ vs simple MDD | Max Drawdown | **+141.69%** | +64.95% | +333.19% |
| Negative-only denominator $N_-$ vs full-$N$ LPM2 | Annualized Sortino | **-35.75%** | -37.26% | -31.25% |
| Excess log returns $\ln((1+r)/(1+\text{rf}))$ vs simple excess | Annualized Sharpe | **-23.92%** | -110.21% | -15.90% |
| Geometric $(\text{CAGR}(r) - \text{CAGR}(\text{rf})) / \sigma$ vs excess | Annualized Sharpe | **-20.41%** | -109.78% | -10.12% |
| $\sqrt{365}$ calendar-day vs $\sqrt{252}$ trading-day scaling | Annualized Sharpe | **+20.35%** | +20.35% | +20.35% |
| Negative-only centered std (`ddof=1`) vs full-$N$ LPM2 | Annualized Sortino | **-10.39%** | -14.43% | -1.74% |
| Mean-RF shortcut with $\text{sd}(r)$ vs excess $\text{sd}(r - \text{rf})$ | Annualized Sharpe | **+0.15%** | -0.01% | +0.22% |
| Calendar-day CAGR (`36648/365`) vs equal periods (`1204/12`) | CAGR | **-0.08%** | -0.08% | -0.07% |
| Bessel `ddof=1` vs population `ddof=0` ($T = 1{,}204$) | Annualized Sharpe | **-0.04%** | -0.04% | -0.04% |
| Naive `float64` compounding vs exact `Fraction` wealth | Terminal Wealth | **~0.00%** | $-4.0\times 10^{-13}\%$ | $+6.1\times 10^{-13}\%$ |

![Exact convention distortions on 36 Ken French portfolios (1926-2026)](figures/ledger_convention_audit.png)

### Key Empirical Findings

1. **Conventions swamp floating-point drift by 14+ orders of magnitude.** Over a full
   century of monthly compounding ($T = 1{,}204$, terminal wealth multiples up to
   $3.02 \times 10^6$), naive `float64` multiplication drifts by at most **44 IEEE-754
   ULPs** (relative error $6.10 \times 10^{-15}$, \$0.0105 per \$1M invested). By contrast,
   unlabeled convention choices move reported Sharpe, Sortino, and drawdown figures by
   **20% to 333%**.
2. **Sortino denominator divergence is large and systematic.** Dividing downside squared
   deviations by $N_-$ instead of $T$ scales Sortino by exact factor $\sqrt{N_- / T}$,
   understating every Ken French portfolio by **31.3% to 37.3%**. Taking the centered
   sample standard deviation of negative returns still understates Sortino by **1.7% to
   14.4%** across these portfolios.
3. **Additive log drawdowns blow up on deep crashes.** Computing drawdown on cumulative
   log returns without exponentiating reports $-\ln(1 - \text{MDD})$, overstating
   1929–1932 equity drawdowns by **65% to 333%**.
4. **Log-return and CAGR-based Sharpe shortcuts suffer severe Jensen drag.** High-variance
   small-cap portfolios lose $-\frac{1}{2}\sigma^2$ in mean log return; the most volatile
   small-growth portfolio even flips sign (-110.2% relative shift).
5. **Sample-size sensitivity of `ddof=1` vs `ddof=0`.** At $T = 1{,}204$ months, the exact
   ratio $\sqrt{(T-1)/T} - 1$ is $-0.042\%$, negligible in century-long histories, but at
   $T = 12$ months (a one-year monthly track record) it reaches **$-4.26\%$**.

## 4. Usage & Reproduction

```sh
# Exact metrics on a CSV column (parses strings directly into Fraction)
uv run sharpecheck ledger metrics tests/fixtures/example_returns.csv --column fund --periods-per-year 12

# Convention-divergence audit on one CSV column (add --json for strict JSON)
uv run sharpecheck ledger audit tests/fixtures/example_returns.csv --column fund --periods-per-year 12

# Reproduce the 36-portfolio Ken French audit and 300 DPI figure
uv run sharpecheck data fetch --config configs/portfolio.toml
uv run sharpecheck ledger audit --ken-french --data-dir data \
    --out results/ledger --figure docs/figures/ledger_convention_audit.png
```
