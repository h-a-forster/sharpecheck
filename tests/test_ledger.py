"""Comprehensive tests for sharpecheck.ledger exact rational engine, ledger, audit, and CLI."""

from __future__ import annotations

import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from sharpecheck import (
    Enclosure,
    PortfolioLedger,
    Trade,
    audit_conventions,
    evaluate_returns,
)
from sharpecheck.cli import main as cli_main
from sharpecheck.ledger import (
    KenFrenchAuditSummary,
    compute_drawdown,
    exp_enclosure,
    ln_enclosure,
    parse_monthly_exact,
    plot_convention_audit,
    pow_rational_enclosure,
    sqrt_enclosure,
    to_fraction,
)
from sharpecheck.moments import sample_moments


def _reject_constant(name: str) -> None:
    raise AssertionError(f"{name} is not valid JSON")


# ---------------------------------------------------------------------------
# 1. Exact rational coercion & certified enclosures vs 60-digit Decimal
# ---------------------------------------------------------------------------


def test_to_fraction_types_and_errors() -> None:
    assert to_fraction(Fraction(3, 7)) == Fraction(3, 7)
    assert to_fraction(5) == Fraction(5)
    assert to_fraction(Decimal("0.0144")) == Fraction(144, 10_000)
    assert to_fraction(" -1.25 ") == Fraction(-5, 4)
    assert to_fraction("3/8") == Fraction(3, 8)
    assert to_fraction(0.1, from_decimal_str=True) == Fraction(1, 10)
    assert to_fraction(0.1, from_decimal_str=False) == Fraction(0.1)
    assert to_fraction(0.1, from_decimal_str=False) != Fraction(1, 10)

    with pytest.raises(TypeError):
        to_fraction(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        to_fraction(float("nan"))
    with pytest.raises(ValueError):
        to_fraction(float("inf"))
    with pytest.raises(ValueError):
        to_fraction(Decimal("NaN"))
    with pytest.raises(ValueError):
        to_fraction("   ")
    with pytest.raises(ValueError):
        to_fraction("not-a-number")


def test_sqrt_enclosure_exact_and_60_digit_decimal() -> None:
    # Exact squares
    for q, want in [
        (Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(1)),
        (Fraction(9, 16), Fraction(3, 4)),
        (Fraction(100, 49), Fraction(10, 7)),
    ]:
        enc = sqrt_enclosure(q)
        assert enc.is_exact
        assert enc.exact == want
        assert enc.width == 0
        assert enc.contains(want)

    # Irrational targets checked against 70-digit Decimal.sqrt()
    targets = [
        Fraction(2),
        Fraction(3),
        Fraction(7, 11),
        Fraction(1, 10**9),
        Fraction(10**9, 3),
        Fraction(365, 252),
    ]
    with localcontext() as ctx:
        ctx.prec = 75
        for q in targets:
            enc = sqrt_enclosure(q, bits=192)
            assert enc.is_defined and not enc.is_exact
            assert enc.lo is not None and enc.hi is not None
            assert enc.lo * enc.lo <= q <= enc.hi * enc.hi
            assert enc.width is not None and enc.width <= Fraction(1, 1 << 192)

            ref = (Decimal(q.numerator) / Decimal(q.denominator)).sqrt()
            assert enc.contains(ref)

            # Certified IEEE-754 float64 bounds
            f_lo, f_hi = enc.to_float_bounds()
            assert Fraction(f_lo) <= enc.lo <= enc.hi <= Fraction(f_hi)

            # Certified 50-digit Decimal bounds
            d_lo, d_hi = enc.to_decimal_bounds(50)
            assert Fraction(d_lo) <= enc.lo <= enc.hi <= Fraction(d_hi)
            assert d_lo <= ref <= d_hi

    with pytest.raises(ValueError):
        sqrt_enclosure(-1)


def test_ln_exp_pow_enclosures_contain_60_digit_decimal() -> None:
    assert ln_enclosure(1).exact == 0
    assert exp_enclosure(0).exact == 1
    assert pow_rational_enclosure(Fraction(9, 4), Fraction(1, 2)).exact == Fraction(3, 2)
    assert pow_rational_enclosure(Fraction(2, 3), 3).exact == Fraction(8, 27)
    assert pow_rational_enclosure(Fraction(0), Fraction(1, 3)).exact == Fraction(0)

    with localcontext() as ctx:
        ctx.prec = 80
        # ln
        for q in [
            Fraction(1, 1000),
            Fraction(1, 2),
            Fraction(99, 100),
            Fraction(101, 100),
            Fraction(2),
            Fraction(10),
            Fraction(10_000, 3),
        ]:
            enc = ln_enclosure(q, bits=192)
            ref = (Decimal(q.numerator) / Decimal(q.denominator)).ln()
            assert enc.contains(ref), f"ln({q}) failed to contain 80-digit ref"
            assert enc.width is not None and enc.width < Fraction(1, 1 << 180)

        # exp
        for x in [
            Fraction(-20),
            Fraction(-1),
            Fraction(-1, 1000),
            Fraction(1, 1000),
            Fraction(1),
            Fraction(5),
            Fraction(20),
        ]:
            enc = exp_enclosure(x, bits=192)
            ref = (Decimal(x.numerator) / Decimal(x.denominator)).exp()
            assert enc.contains(ref), f"exp({x}) failed to contain 80-digit ref"

        # pow_rational (CAGR-style exponents)
        cases = [
            (Fraction(3, 2), Fraction(1, 12)),
            (Fraction(3_000_000), Fraction(12, 1204)),
            (Fraction(4, 5), Fraction(365, 1000)),
            (Fraction(12345, 10000), Fraction(252, 700)),
        ]
        for base, exp in cases:
            enc = pow_rational_enclosure(base, exp, bits=192)
            d_base = Decimal(base.numerator) / Decimal(base.denominator)
            d_exp = Decimal(exp.numerator) / Decimal(exp.denominator)
            ref = (d_exp * d_base.ln()).exp()
            assert enc.contains(ref), f"pow({base}, {exp}) failed to contain 80-digit ref"
            d_lo, d_hi = enc.to_decimal_bounds(50)
            assert d_lo <= ref <= d_hi

    with pytest.raises(ValueError):
        ln_enclosure(0)
    with pytest.raises(ValueError):
        pow_rational_enclosure(-2, Fraction(1, 2))


# ---------------------------------------------------------------------------
# 2. Exact performance identities, convention ratios, and cross-checks
# ---------------------------------------------------------------------------


def test_exact_hand_worked_identities() -> None:
    # Returns [0.20, 0.00, 0.20, 0.00]:
    # mean = 0.10, ddof=0 var = 0.01, sd = 0.10 => per-period Sharpe = 1 EXACT!
    r = ["0.20", "0.00", "0.20", "0.00"]
    res = evaluate_returns(r, periods_per_year=4, ddof=0)
    assert res.terminal_wealth == Fraction(6, 5) * Fraction(6, 5)  # 36/25 = 1.44
    assert res.cumulative_return == Fraction(11, 25)  # 0.44
    assert res.arithmetic_mean == Fraction(1, 10)
    assert res.variance == Fraction(1, 100)
    assert res.volatility.exact == Fraction(1, 10)
    assert res.annualized_volatility.exact == Fraction(1, 5)
    assert res.sharpe.exact == Fraction(1)
    assert res.annualized_sharpe.exact == Fraction(2)
    assert res.cagr.exact == Fraction(11, 25)  # T=4, ppy=4 => years=1 => CAGR == cum_ret
    assert res.drawdown.max_drawdown == Fraction(0)
    assert not res.calmar.is_defined and res.calmar.reason == "zero_drawdown"
    assert not res.sortino.is_defined and res.sortino.reason == "no_downside_observations"
    assert not res.omega.is_defined and res.omega.reason == "no_downside_mass"


def test_exact_omega_drawdown_and_convention_ratios() -> None:
    # Mixed positive & negative returns with known peak/trough/recovery
    r = [
        Fraction(1, 10),  # W1 = 1.10 (peak=1)
        Fraction(-1, 5),  # W2 = 0.88 (dd = 0.20)
        Fraction(-1, 4),  # W3 = 0.66 (dd = 1 - 0.66/1.10 = 0.40, trough=3)
        Fraction(1, 2),  # W4 = 0.99 (still underwater)
        Fraction(1, 5),  # W5 = 1.188 >= 1.10 (recovered at index 5!)
        Fraction(-1, 10),  # W6 = 1.0692 (smaller dd = 0.10)
    ]
    dd = compute_drawdown(r)
    assert dd.max_drawdown == Fraction(2, 5)  # exact 40%
    assert dd.peak_index == 1
    assert dd.trough_index == 3
    assert dd.recovery_index == 5
    assert dd.peak_to_trough_duration == 2
    assert dd.recovery_duration == 4
    assert dd.max_underwater_duration == 4

    res0 = evaluate_returns(r, periods_per_year=12, ddof=0, sortino_mode="full")
    res1 = evaluate_returns(r, periods_per_year=12, ddof=1, sortino_mode="full")
    res_neg = evaluate_returns(r, periods_per_year=12, ddof=0, sortino_mode="negative_only")

    # Exact Omega: upside = 0.1 + 0.5 + 0.2 = 0.8, downside = 0.2 + 0.25 + 0.1 = 0.55 => 16/11
    assert res0.omega.exact == Fraction(16, 11)

    # Exact ddof=1 vs ddof=0 ratio: sqrt(T / (T - 1)) for vol, sqrt((T - 1) / T) for Sharpe
    vol_ratio = res1.volatility.div(res0.volatility)
    sr_ratio = res1.sharpe.div(res0.sharpe)
    expected_vol_ratio = sqrt_enclosure(Fraction(6, 5))
    expected_sr_ratio = sqrt_enclosure(Fraction(5, 6))
    assert vol_ratio.lo is not None and vol_ratio.hi is not None
    assert expected_vol_ratio.lo is not None and expected_vol_ratio.hi is not None
    assert vol_ratio.lo <= expected_vol_ratio.hi and expected_vol_ratio.lo <= vol_ratio.hi
    assert sr_ratio.lo is not None and sr_ratio.hi is not None
    assert expected_sr_ratio.lo is not None and expected_sr_ratio.hi is not None
    assert sr_ratio.lo <= expected_sr_ratio.hi and expected_sr_ratio.lo <= sr_ratio.hi

    # Exact Sortino negative-only vs full-N ratio: sqrt(N_- / T) = sqrt(3 / 6) = sqrt(1/2)
    sort_ratio = res_neg.sortino.div(res0.sortino)
    expected_sort_ratio = sqrt_enclosure(Fraction(3, 6))
    assert sort_ratio.lo is not None and sort_ratio.hi is not None
    assert expected_sort_ratio.lo is not None and expected_sort_ratio.hi is not None
    assert sort_ratio.lo <= expected_sort_ratio.hi and expected_sort_ratio.lo <= sort_ratio.hi

    # Cross-check per-period Sharpe against sharpecheck.moments.sample_moments
    m = sample_moments(np.array([float(x) for x in r], dtype=np.float64))
    assert res0.sharpe.to_float() == pytest.approx(m.sr, rel=1e-14, abs=1e-14)

    # Calmar = CAGR / max_drawdown checked against 60-digit Decimal
    with localcontext() as ctx:
        ctx.prec = 70
        w_dec = Decimal(res0.terminal_wealth.numerator) / Decimal(res0.terminal_wealth.denominator)
        cagr_dec = (Decimal(2) * w_dec.ln()).exp() - Decimal(1)  # 12/6 = 2
        calmar_dec = cagr_dec / Decimal("0.4")
        assert res0.calmar.contains(calmar_dec)


def test_cagr_basis_and_sharpe_rf_modes() -> None:
    r = [Fraction(2, 100), Fraction(-1, 100), Fraction(3, 100), Fraction(1, 100)]
    rf_const = Fraction(1, 1000)
    rf_var = [Fraction(1, 1000), Fraction(4, 1000), Fraction(2, 1000), Fraction(5, 1000)]

    # Constant rf: excess and annualized_rf modes match identically
    a = evaluate_returns(r, rf=rf_const, periods_per_year=12, sharpe_mode="excess")
    b = evaluate_returns(r, rf=rf_const, periods_per_year=12, sharpe_mode="annualized_rf")
    assert a.sharpe == b.sharpe
    assert a.annualized_sharpe == b.annualized_sharpe

    # Time-varying rf: excess and annualized_rf differ because Var(r - rf) != Var(r)
    c = evaluate_returns(r, rf=rf_var, periods_per_year=12, sharpe_mode="excess")
    d = evaluate_returns(r, rf=rf_var, periods_per_year=12, sharpe_mode="annualized_rf")
    e = evaluate_returns(r, rf=rf_var, periods_per_year=12, sharpe_mode="cagr_rf")
    assert c.excess_variance != c.variance
    assert c.annualized_sharpe != d.annualized_sharpe
    assert e.annualized_sharpe.is_defined

    # Calendar-day CAGR basis vs equal-period basis
    c_per = evaluate_returns(r, periods_per_year=12, cagr_basis="periods")
    c_cal = evaluate_returns(
        r, periods_per_year=12, cagr_basis="calendar_days", calendar_days=122, days_per_year=365
    )
    assert c_per.cagr != c_cal.cagr
    assert c_cal.calendar_days == 122


# ---------------------------------------------------------------------------
# 3. Edge cases: zero variance, all-positive, all-negative, wipeout, T=1
# ---------------------------------------------------------------------------


def test_edge_cases_zero_var_all_pos_all_neg_wipeout_single_obs() -> None:
    # Constant (zero variance)
    const = evaluate_returns(["0.01", "0.01", "0.01"], periods_per_year=12)
    assert const.volatility.exact == Fraction(0)
    assert not const.sharpe.is_defined and const.sharpe.reason == "zero_variance"
    assert math.isnan(const.sharpe.to_float())
    f_lo, f_hi = const.sharpe.to_float_bounds()
    assert math.isnan(f_lo) and math.isnan(f_hi)

    # All-negative: Sortino full == Sortino negative_only identically, Omega == 0 exact
    neg_full = evaluate_returns(
        ["-0.02", "-0.05", "-0.01"], periods_per_year=12, sortino_mode="full"
    )
    neg_only = evaluate_returns(
        ["-0.02", "-0.05", "-0.01"], periods_per_year=12, sortino_mode="negative_only"
    )
    assert neg_full.sortino == neg_only.sortino
    assert neg_full.omega.exact == Fraction(0)
    assert neg_full.drawdown.peak_index == 0
    assert neg_full.drawdown.trough_index == 3
    assert neg_full.drawdown.recovery_index is None

    # 100% wipeout (r = -1)
    wipe = evaluate_returns(["0.10", "-1.00", "0.50"], periods_per_year=12)
    assert wipe.terminal_wealth == Fraction(0)
    assert wipe.cumulative_return == Fraction(-1)
    assert wipe.cagr.exact == Fraction(-1)
    assert wipe.geometric_mean.exact == Fraction(-1)
    assert wipe.drawdown.max_drawdown == Fraction(1)
    assert wipe.drawdown.recovery_index is None

    # T = 1 with ddof = 1 vs ddof = 0
    t1_d0 = evaluate_returns(["0.05"], ddof=0)
    assert t1_d0.variance == Fraction(0)
    assert not t1_d0.sharpe.is_defined
    t1_d1 = evaluate_returns(["0.05"], ddof=1)
    assert t1_d1.variance is None
    assert not t1_d1.volatility.is_defined
    assert t1_d1.volatility.reason == "insufficient_observations"

    # Invalid inputs raise ValueError
    with pytest.raises(ValueError):
        evaluate_returns([])
    with pytest.raises(ValueError):
        evaluate_returns(["-1.01"])
    with pytest.raises(ValueError):
        evaluate_returns(["0.01", "0.02"], rf=["0.0"])
    with pytest.raises(ValueError):
        evaluate_returns(["0.01"], periods_per_year=0)
    with pytest.raises(ValueError):
        evaluate_returns(["0.01"], cagr_basis="calendar_days")


# ---------------------------------------------------------------------------
# 4. Transaction / position ledger accounting and invariants
# ---------------------------------------------------------------------------


def test_portfolio_ledger_exact_fees_turnover_and_pnl_identity() -> None:
    prices = [
        {"A": "100", "B": "50"},
        {"A": "110", "B": "48"},
        {"A": "105", "B": "52"},
        {"A": "120", "B": "55"},
    ]
    trades = [
        # Period 0: buy 5 A @ 100 and 10 B @ 50, 10 bps fee + $1 commission each
        Trade(0, "A", 5, "100", fee_bps="10", commission="1"),
        Trade(0, "B", 10, "50", fee_bps="10", commission="1"),
        # Period 1: rebalance — sell 2 A @ 109 (with $1 slippage vs close 110), buy 4 B @ 48
        Trade(1, "A", -2, "109", fee_bps="5", commission="0.50"),
        Trade(1, "B", 4, "48", fee_bps="5", commission="0.50"),
        # Period 2: sell all remaining B @ 52
        Trade(2, "B", -14, "52", fee_bps="10", commission="1"),
    ]
    ledger = PortfolioLedger(initial_cash="1500", allow_short=False, allow_margin=False)
    hist = ledger.run(prices, trades, labels=["d0", "d1", "d2", "d3"])

    # Exact total fees:
    # t=0: (500 * 10/10000 + 1) + (500 * 10/10000 + 1) = 1.50 + 1.50 = 3.00
    # t=1: (218 * 5/10000 + 0.50) + (192 * 5/10000 + 0.50) = 0.609 + 0.596 = 1.205
    # t=2: (728 * 10/10000 + 1) = 1.728
    expected_fees = Fraction("3") + Fraction("1.205") + Fraction("1.728")
    assert hist.total_fees == expected_fees

    # Exact compounding identity: prod(1 + r_t) - 1 == (E_last - E_0) / E_0
    prod_w = Fraction(1)
    for r in hist.returns:
        prod_w *= Fraction(1) + r
    assert prod_w - 1 == hist.cumulative_return_from_bars
    assert hist.equity_curve[0] == hist.initial_equity - Fraction(3)

    # Exact mark-to-market P&L attribution identity at every bar t >= 1
    trades_by_t: dict[int, list[Trade]] = {}
    for tr in trades:
        trades_by_t.setdefault(tr.period, []).append(tr)
    for t in range(1, len(prices)):
        prev_snap = hist.snapshots[t - 1]
        cur_snap = hist.snapshots[t]
        mtm_pnl = sum(
            (
                qty * (to_fraction(prices[t][a]) - to_fraction(prices[t - 1][a]))
                for a, qty in prev_snap.positions.items()
            ),
            Fraction(0),
        )
        exec_pnl = sum(
            (
                tr.quantity * (to_fraction(prices[t][tr.asset]) - tr.price)
                for tr in trades_by_t.get(t, ())
            ),
            Fraction(0),
        )
        assert cur_snap.equity - prev_snap.equity == mtm_pnl + exec_pnl - cur_snap.period_fees

    # Turnover sanity
    assert hist.snapshots[0].traded_notional == Fraction(1000)
    assert hist.snapshots[0].gross_turnover == Fraction(1000, 1500)
    assert hist.snapshots[0].one_way_turnover == Fraction(1000, 3000)
    assert hist.snapshots[3].traded_notional == Fraction(0)

    # Seamless performance integration
    perf = hist.performance(periods_per_year=252)
    assert perf.cumulative_return == hist.cumulative_return_from_bars


def test_portfolio_ledger_guards() -> None:
    prices = [{"A": "100"}, {"A": "110"}]
    # Short disallowed
    with pytest.raises(ValueError, match="short"):
        PortfolioLedger(1000, allow_short=False).run(prices, [Trade(0, "A", -1, "100")])
    # Margin disallowed
    with pytest.raises(ValueError, match="negative cash"):
        PortfolioLedger(50, allow_margin=False).run(prices, [Trade(0, "A", 1, "100")])
    # Zero fees buy-and-hold reproduces exact price return
    hist = PortfolioLedger(1000).run(
        [{"A": "100"}, {"A": "125"}, {"A": "100"}],
        [Trade(0, "A", 10, "100")],
    )
    assert hist.returns == (Fraction(1, 4), Fraction(-1, 5))
    assert hist.net_return_from_initial == Fraction(0)


# ---------------------------------------------------------------------------
# 5. Convention-divergence audit, exact Ken French parser, and plot smoke
# ---------------------------------------------------------------------------


def test_audit_conventions_exact_identities() -> None:
    r = [
        Fraction("0.04"),
        Fraction("-0.08"),
        Fraction("0.05"),
        Fraction("-0.03"),
        Fraction("0.06"),
        Fraction("0.02"),
        Fraction("-0.12"),
        Fraction("0.09"),
        Fraction("0.03"),
        Fraction("-0.01"),
        Fraction("0.05"),
        Fraction("0.04"),
    ]
    rf = [Fraction("0.002") + Fraction(i, 10_000) for i in range(len(r))]
    audit = audit_conventions(
        r, rf=rf, periods_per_year=12, calendar_days=366, name="toy", bits=128
    )
    by_c = audit.by_convention()

    # Exact 365 vs 252 scaling: sqrt(365/252) - 1
    expected_365 = sqrt_enclosure(Fraction(365, 252)).sub(1)
    d365 = by_c["annualize_365_vs_252"].rel_diff
    assert d365.lo is not None and d365.hi is not None
    assert expected_365.lo is not None and expected_365.hi is not None
    assert abs(d365.to_float() - expected_365.to_float()) < 1e-12

    # Exact log drawdown overstatement: -ln(1 - MDD) / MDD - 1
    mdd = audit.baseline.drawdown.max_drawdown
    assert mdd > 0
    expected_log_dd = ln_enclosure(1 - mdd).neg().div(mdd).sub(1)
    log_dd_got = by_c["drawdown_log_additive"].rel_diff.to_float()
    assert abs(log_dd_got - expected_log_dd.to_float()) < 1e-12

    # Exact Sortino negative-only bias: sqrt(N_- / T) - 1 = sqrt(4/12) - 1
    expected_sort = sqrt_enclosure(Fraction(4, 12)).sub(1)
    assert abs(by_c["sortino_neg_only"].rel_diff.to_float() - expected_sort.to_float()) < 1e-12

    # All 11 conventions present
    assert len(audit.deltas) == 11
    assert "cagr_calendar_vs_periods" in by_c
    assert "float64_wealth_drift" in by_c


def test_parse_monthly_exact_and_plot_smoke(tmp_path: Path) -> None:
    ff_text = (
        "This file was created using the 202610 CRSP database.\n"
        "\n"
        ",Mkt-RF,SMB,HML,RF\n"
        "202501,  1.44, -0.50,  0.25,  0.30\n"
        "202502, -2.10,  0.10, -0.15,  0.31\n"
        "\n"
        "Annual Factors\n"
    )
    dates, cols = parse_monthly_exact(ff_text, factors=True)
    assert dates == ("202501", "202502")
    assert cols["Mkt-RF"] == (Fraction(144, 10_000), Fraction(-210, 10_000))
    assert cols["RF"] == (Fraction(30, 10_000), Fraction(31, 10_000))

    ind_text = (
        "Header\n"
        "  Average Value Weighted Returns -- Monthly\n"
        ",NoDur,HiTec\n"
        "202501,  1.25, -99.99\n"
        "202502, -0.75,   2.50\n"
        "\n"
    )
    d2, c2 = parse_monthly_exact(ind_text, section="value-weighted", factors=False)
    assert d2 == ("202501", "202502")
    assert c2["NoDur"] == (Fraction(125, 10_000), Fraction(-75, 10_000))
    assert c2["HiTec"] == (None, Fraction(250, 10_000))

    # Plot smoke test on a tiny synthetic summary
    r = [Fraction("0.03"), Fraction("-0.06"), Fraction("0.04"), Fraction("-0.02"), Fraction("0.05")]
    rf = [Fraction("0.002")] * len(r)
    a1 = audit_conventions(r, rf=rf, periods_per_year=12, calendar_days=151, name="Mkt", bits=96)
    a2 = audit_conventions(r, rf=rf, periods_per_year=12, calendar_days=151, name="NoDur", bits=96)
    summary = KenFrenchAuditSummary(
        start_month="2025-01",
        end_month="2025-05",
        nobs=5,
        calendar_days=151,
        section="value-weighted",
        datasets=("ff3", "ind10"),
        manifest={"ff3": {"vintage": "202610"}},
        results=(("ff3", a1), ("ind10", a2)),
    )
    fig_path = tmp_path / "audit.png"
    assert plot_convention_audit(summary, fig_path, dpi=100) is True
    assert fig_path.exists() and fig_path.stat().st_size > 1000


# ---------------------------------------------------------------------------
# 6. CLI round-trips: sharpecheck ledger metrics & audit
# ---------------------------------------------------------------------------


def test_cli_ledger_metrics_and_audit_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "exact_returns.csv"
    p.write_text(
        "date,fund,rf\n"
        "2025-01,2.00,0.20\n"
        "2025-02,-4.00,0.21\n"
        "2025-03,3.50,0.22\n"
        "2025-04,-1.50,0.20\n"
        "2025-05,5.00,0.19\n"
        "2025-06,1.00,0.20\n",
        encoding="utf-8",
    )

    # Human table output
    rc = cli_main(
        [
            "ledger",
            "metrics",
            str(p),
            "--column",
            "fund",
            "--rf-column",
            "rf",
            "--periods-per-year",
            "12",
            "--percent",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "fund: T = 6" in out
    assert "Sharpe" in out and "Sortino" in out and "Omega" in out

    # Strict JSON output (rejects bare NaN/Inf)
    rc = cli_main(
        [
            "ledger",
            "metrics",
            str(p),
            "--column",
            "fund",
            "--rf-column",
            "rf",
            "--periods-per-year",
            "12",
            "--percent",
            "--json",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out, parse_constant=_reject_constant)
    assert data["column"] == "fund"
    assert data["nobs"] == 6
    assert data["cumulative_return"]["exact"] is not None
    assert data["omega"]["exact"] is not None
    assert data["sharpe"]["float_lo"] <= data["sharpe"]["value"] <= data["sharpe"]["float_hi"]

    # Audit subcommand (table and strict JSON)
    rc = cli_main(
        [
            "ledger",
            "audit",
            str(p),
            "--column",
            "fund",
            "--rf-column",
            "rf",
            "--periods-per-year",
            "12",
            "--percent",
        ]
    )
    assert rc == 0
    out_a = capsys.readouterr().out
    assert "sortino_neg_only" in out_a and "drawdown_log_additive" in out_a

    rc = cli_main(
        [
            "ledger",
            "audit",
            str(p),
            "--column",
            "fund",
            "--rf-column",
            "rf",
            "--periods-per-year",
            "12",
            "--percent",
            "--json",
        ]
    )
    assert rc == 0
    audit_json = json.loads(capsys.readouterr().out, parse_constant=_reject_constant)
    assert audit_json["name"] == "fund"
    assert len(audit_json["deltas"]) == 10  # no calendar_days in single CSV mode
    assert "ulp_distance" in audit_json["float_drift"]

    # Error cases
    with pytest.raises(SystemExit):
        cli_main(["ledger", "audit"])
    with pytest.raises(SystemExit):
        cli_main(["ledger", "metrics", str(p), "--column", "missing"])


def test_enclosure_undefined_serialization_strict_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "const.csv"
    p.write_text("fund\n0.01\n0.01\n0.01\n", encoding="utf-8")
    rc = cli_main(["ledger", "metrics", str(p), "--column", "fund", "--json"])
    assert rc == 0
    d = json.loads(capsys.readouterr().out, parse_constant=_reject_constant)
    assert d["sharpe"]["defined"] is False
    assert d["sharpe"]["value"] is None
    assert d["sharpe"]["reason"] == "zero_variance"
    assert d["calmar"]["reason"] == "zero_drawdown"
    assert d["omega"]["reason"] == "no_downside_mass"
    assert Enclosure.undefined("zero_variance").to_dict()["defined"] is False


def test_ledger_hardening_overflow_bankruptcy_and_edge_cases() -> None:
    import sys

    from sharpecheck.ledger import KenFrenchAuditSummary, parse_monthly_exact

    # 1. Large rationals (> float_info.max) keep certified float bounds without OverflowError
    huge = Fraction(10**400)
    e_pos = Enclosure.from_exact(huge)
    assert e_pos.to_float() == math.inf
    assert e_pos.to_float_bounds() == (sys.float_info.max, math.inf)
    e_neg = Enclosure.from_exact(-huge)
    assert e_neg.to_float() == -math.inf
    assert e_neg.to_float_bounds() == (-math.inf, -sys.float_info.max)
    perf_huge = evaluate_returns([Fraction(20)], periods_per_year=252)
    assert perf_huge.cagr.to_float_bounds() == (sys.float_info.max, math.inf)

    # audit_conventions handles float64 wealth overflow cleanly (both cumulative and single-period)
    aud_ov = audit_conventions([Fraction(1)] * 1100, name="overflow")
    assert aud_ov.float_drift.float64_wealth == math.inf
    assert aud_ov.float_drift.ulp_distance is None
    assert aud_ov.by_convention()["float64_wealth_drift"].alternative.reason == "float64_overflow"
    aud_big_r = audit_conventions([Fraction(10**400), Fraction(10**400 + 1)], name="huge_r")
    assert aud_big_r.float_drift.float64_wealth == math.inf
    assert aud_big_r.float_drift.ulp_distance is None
    assert aud_big_r.to_dict()["name"] == "huge_r"

    # 2. PortfolioLedger rejects negative equity on the final bar (would give return < -1)
    pl = PortfolioLedger(initial_cash=100, allow_short=True, allow_margin=True)
    with pytest.raises(ValueError, match="negative equity"):
        pl.run([{"A": 100}, {"A": 250}], [Trade(period=0, asset="A", quantity=-1, price=100)])
    # Exact 0 equity on final bar (return == -1) remains valid
    hist_zero = pl.run(
        [{"A": 100}, {"A": 200}], [Trade(period=0, asset="A", quantity=-1, price=100)]
    )
    assert hist_zero.returns == (Fraction(-1),)
    assert hist_zero.performance().terminal_wealth == Fraction(0)

    # 3. Constant non-zero returns report zero_variance (not indeterminate_zero_variance) for log SR
    aud_const = audit_conventions([Fraction(1, 100)] * 5, name="const")
    assert aud_const.by_convention()["sharpe_log_returns"].alternative.reason == "zero_variance"

    # 4. KenFrenchAuditSummary.summary_dict handles all-undefined conventions cleanly
    kfs = KenFrenchAuditSummary(
        "2020-01", "2020-05", 5, 151, "value-weighted", ("ff3",), {}, (("ff3", aud_const),)
    )
    sdict = kfs.summary_dict()
    assert sdict["conventions"]["sharpe_log_returns"]["rel_diff_pct_median"] is None

    # 5. Bool/float validation on evaluate_returns and month validation in parse_monthly_exact
    with pytest.raises(ValueError, match="ddof"):
        evaluate_returns([Fraction(1, 100), Fraction(2, 100)], ddof=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="calendar_days"):
        evaluate_returns([Fraction(1, 100)], cagr_basis="calendar_days", calendar_days=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="YYYYMM"):
        parse_monthly_exact(",Mkt-RF,SMB,HML,RF\n202013,1.0,0.0,0.0,0.1\n", factors=True)
