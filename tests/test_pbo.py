"""CSCV / PBO reference tests, convention flags, EVT oracle, and differential bug reproductions.

Implements the full 13-test divergence-catching battery documented in ``docs/pbo.md`` and
``docs/pbo-audit.md`` plus pinned-SHA specification reproductions of ``pypbo``, ``fynance``,
``sharpebench``, R ``pbo`` 1.3.5, and Bailey et al. Def. 2.2.
"""

from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from sharpecheck.pbo import (
    FIGURE6_TABLE,
    PBO_PROFILES,
    BlockPolicy,
    Ddof,
    OmegaDenom,
    PboRule,
    audit_pbo_panel,
    cscv,
    cscv_combinations,
    evt_pbo,
    logit_rank,
    noise_pbo,
    paper_panel,
    plot_pbo_audit,
    prob_mc_single_split,
    raw_noise_panel,
    run_differential_audit,
    run_figure6_study,
    run_profile,
    stochastic_dominance,
    write_pbo_audit,
)


def _block(values: np.ndarray) -> np.ndarray:
    """Two rows per column, a + 1 and a - 1: mean a, ddof-0 std 1, so the SR is exactly a."""
    return np.vstack([values + 1.0, values - 1.0])


# ---------------------------------------------------------------------------
# Tests 1 & 2: Exact pure-noise law across conventions (even N & odd N)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
@pytest.mark.parametrize(
    ("rule", "omega_denom"),
    [
        ("lt", "n_plus_1"),
        ("le", "n_plus_1"),
        ("le", "n"),
        ("def22", "n_plus_1"),
    ],
)
def test_noise_law_exact_by_enumeration(n: int, rule: PboRule, omega_denom: OmegaDenom) -> None:
    # S = 2, exchangeable OOS: averaging over every column permutation of block 2 makes the
    # OOS rank of n* exactly uniform in both combinations, so mean PBO equals noise_pbo().
    a = np.arange(n, dtype=np.float64) * 0.37 + 0.1
    b = np.arange(n, dtype=np.float64)[::-1] * 0.23 - 0.4
    overfit = 0
    total = 0
    for perm in itertools.permutations(range(n)):
        res = cscv(
            np.vstack([_block(a), _block(b[list(perm)])]),
            n_blocks=2,
            rule=rule,
            omega_denom=omega_denom,
        )
        overfit += res.n_overfit
        total += res.n_combinations
    assert Fraction(overfit, total) == noise_pbo(n, rule, omega_denom=omega_denom)


def test_noise_pbo_table() -> None:
    for n in range(2, 40):
        if n % 2 == 0:
            assert noise_pbo(n, "lt", omega_denom="n_plus_1") == Fraction(1, 2)
            assert noise_pbo(n, "le", omega_denom="n_plus_1") == Fraction(1, 2)
            assert noise_pbo(n, "le", omega_denom="n") == Fraction(1, 2)
            assert noise_pbo(n, "def22") == Fraction(1, 2) - Fraction(1, n)
        else:
            assert noise_pbo(n, "lt", omega_denom="n_plus_1") == Fraction(1, 2) - Fraction(1, 2 * n)
            assert noise_pbo(n, "le", omega_denom="n_plus_1") == Fraction(1, 2) + Fraction(1, 2 * n)
            assert noise_pbo(n, "le", omega_denom="n") == Fraction(1, 2) - Fraction(1, 2 * n)
            assert noise_pbo(n, "def22") == Fraction(1, 2) - Fraction(1, 2 * n)
    assert noise_pbo(5, "lt") == Fraction(2, 5)
    assert noise_pbo(5, "le") == Fraction(3, 5)
    assert noise_pbo(5, "le", omega_denom="n") == Fraction(2, 5)
    assert noise_pbo(10, "def22") == Fraction(2, 5)


def test_raw_noise_mean_even_n() -> None:
    # Test 1: iid noise, N even: E[PBO] = 1/2 under canonical lt/le, but 1/2 - 1/N = 0.40 under
    # Def 2.2's strict r < N/2. One panel's sd is ~0.23 at N=10, S=16 (D2).
    rng = np.random.default_rng(12345)
    panels = [raw_noise_panel(rng, 1008, 10) for _ in range(200)]
    vals_lt = np.array([cscv(p, n_blocks=16, rule="lt").pbo for p in panels])
    vals_def22 = np.array([cscv(p, n_blocks=16, rule="def22").pbo for p in panels])
    tol = 3 * 0.23 / math.sqrt(200)
    assert abs(vals_lt.mean() - 0.5) < tol
    assert 0.18 < vals_lt.std() < 0.30  # far above binomial 1/(2 sqrt(12870)) = 0.0044
    assert abs(vals_def22.mean() - 0.4) < tol
    assert np.all(vals_def22 <= vals_lt)


def test_raw_noise_mean_odd_n_simulated() -> None:
    # Test 2 (simulated): N = 5 and N = 11 over K = 400 panels distinguish lt vs le vs R's r/N.
    rng = np.random.default_rng(77)
    for n, expected_lt, expected_le in [(5, 0.4, 0.6), (11, 5 / 11, 6 / 11)]:
        k = 400
        panels = [raw_noise_panel(rng, 200, n) for _ in range(k)]
        lt = np.array([cscv(p, n_blocks=4, rule="lt").pbo for p in panels])
        le = np.array([cscv(p, n_blocks=4, rule="le").pbo for p in panels])
        r_conv = np.array([cscv(p, n_blocks=4, rule="le", omega_denom="n").pbo for p in panels])
        assert abs(lt.mean() - expected_lt) < 3 * lt.std() / math.sqrt(k) + 0.01
        assert abs(le.mean() - expected_le) < 3 * le.std() / math.sqrt(k) + 0.01
        assert np.allclose(r_conv, lt)
        assert le.mean() - lt.mean() == pytest.approx(1.0 / n, abs=0.03)


def test_median_rank_gives_lambda_zero_and_rule_decides() -> None:
    # Test 2 (deterministic): N = 5, IS winner lands at OOS rank 3 -> omega = 0.5, lambda = 0.
    is_sr = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
    oos_sr = np.array([0.5, 0.1, 0.9, 0.7, 0.6])
    x = np.vstack([_block(is_sr), _block(oos_sr)])
    lt = cscv(x, n_blocks=2, rule="lt")
    le = cscv(x, n_blocks=2, rule="le")
    r_conv = cscv(x, n_blocks=2, rule="le", omega_denom="n")
    assert lt.best_is[0] == 4 and lt.rank_oos[0] == 3.0 and lt.logits[0] == 0.0
    assert not (lt.logits[0] < 0) and le.logits[0] <= 0
    assert lt.rank_oos[1] == 3.0
    assert lt.pbo == 0.0 and le.pbo == 1.0 and r_conv.pbo == 0.0


def test_logits_finite_at_extremes_vs_r_pbo_infinity() -> None:
    # omega = r / (N + 1) is always finite; R pbo's omega = r / N yields +inf at rank N.
    assert logit_rank([1, 10], 10).tolist() == pytest.approx([-math.log(10), math.log(10)])
    r_logits = logit_rank([1, 5, 10], 10, omega_denom="n")
    assert r_logits[0] == pytest.approx(math.log(1 / 9))
    assert r_logits[1] == pytest.approx(0.0)
    assert math.isinf(r_logits[2]) and r_logits[2] > 0
    with pytest.raises(ValueError):
        logit_rank([0], 10)
    with pytest.raises(ValueError):
        logit_rank([11], 10)


# ---------------------------------------------------------------------------
# Test 3: Paper SR = 0 full-sample constrained noise gives PBO ~ 1.0 (not 0.5)
# ---------------------------------------------------------------------------


def test_paper_generator_sr0_is_one() -> None:
    # Nov 2014 Fig. 6, SR = 0 block: re-centred noise gives PBO ~ 1 (D3), whereas raw iid noise
    # gives ~0.5. Tests both generators explicitly.
    rng = np.random.default_rng(5)
    res_centered = cscv(paper_panel(rng, 1000, 100, 0.0), n_blocks=10)
    assert res_centered.pbo > 0.99
    assert prob_mc_single_split(paper_panel(rng, 1000, 100, 0.0)) is True


# ---------------------------------------------------------------------------
# Tests 4, 5 & 6: Figure 6 regression, EVT oracle (N-1 vs N), Prob_Loss ~ PBO
# ---------------------------------------------------------------------------

FIG6_REGRESSION_ROWS = [
    (1, 500, 100, 0.926, 0.929),
    (1, 1000, 100, 0.713, 0.755),
    (2, 1000, 100, 0.099, 0.163),
    (3, 500, 10, 0.015, 0.028),
    (1, 2500, 10, 0.086, 0.123),
    (1, 1000, 10, 0.360, 0.399),
    (2, 500, 100, 0.405, 0.488),
    pytest.param(1, 500, 500, 0.994, 0.993, marks=pytest.mark.slow),
    (2, 2500, 50, 0.000, 0.002),
]


@pytest.mark.parametrize(("sr", "t", "n", "evt", "paper_cscv"), FIG6_REGRESSION_ROWS)
def test_figure6_prob_evt(sr: float, t: int, n: int, evt: float, paper_cscv: float) -> None:
    # Tests 4 & 6: target Prob_EVT (not Mean_CSCV where paper CSCV - EVT > 0.05) and verify
    # Prob_Loss ~ PBO within 0.02 under the full-sample constrained generator.
    rng = np.random.default_rng(12345)
    k = 100
    panels = [paper_panel(rng, t, n, sr) for _ in range(k)]
    res = [cscv(p, n_blocks=10) for p in panels]
    vals = np.array([r.pbo for r in res])
    loss = np.array([r.prob_loss for r in res])
    mc_prob = float(np.mean([prob_mc_single_split(p) for p in panels]))
    assert abs(vals.mean() - evt) < max(0.02, 3 * vals.std() / math.sqrt(k))
    assert abs(mc_prob - evt) < max(0.03, 3 * math.sqrt(max(evt * (1 - evt), 0.01) / k))
    assert abs(loss.mean() - vals.mean()) <= 0.02
    if paper_cscv - evt > 0.05:  # recorded divergence from the paper's CSCV column
        assert vals.mean() < paper_cscv - 3 * vals.std() / math.sqrt(k)


def test_evt_oracle_matches_all_48_figure6_rows_and_snippet2_quirk() -> None:
    # Test 5: Eq. 7.2 with N - 1 reproduces all 48 Figure 6 Prob_EVT entries (all 30 non-zero
    # SR > 0 entries within 0.0036; all SR = 0 rows > 0.999). Snippet 2's printed trials = N
    # misses by ~0.019 at N = 10.
    assert len(FIGURE6_TABLE) == 48
    sr_pos_nonzero = [r for r in FIGURE6_TABLE if r.sr > 0 and r.paper_prob_evt > 0]
    assert len(sr_pos_nonzero) == 30
    errs_nm1 = [
        abs(evt_pbo(r.sr, r.t, r.n, n_trials_mode="n_minus_1") - r.paper_prob_evt)
        for r in sr_pos_nonzero
    ]
    errs_n = [
        abs(evt_pbo(r.sr, r.t, r.n, n_trials_mode="n") - r.paper_prob_evt) for r in sr_pos_nonzero
    ]
    assert max(errs_nm1) < 0.004
    assert max(errs_n) > 0.015  # confirms published Prob_EVT used N - 1, not Snippet 2's N
    for row in FIGURE6_TABLE:
        val = evt_pbo(row.sr, row.t, row.n)
        if row.sr == 0:
            assert val > 0.999
        elif row.paper_prob_evt == 0.0:
            assert val < 0.002


@pytest.mark.parametrize("sr", [1, 2])
@pytest.mark.parametrize("n", [10, 100])
@pytest.mark.parametrize("t", [500, 1000])
def test_cscv_mean_matches_evt_oracle(sr: float, n: int, t: int) -> None:
    # Test 5 (independent seed): CSCV mean agrees with evt_pbo() on SR x N x T grid.
    rng = np.random.default_rng(2024)
    k = 100
    vals = np.array([cscv(paper_panel(rng, t, n, sr), n_blocks=10).pbo for _ in range(k)])
    assert abs(vals.mean() - evt_pbo(sr, t, n)) < 0.025 + 3 * vals.std() / math.sqrt(k)


def test_ddof_invariance_on_ranks_and_threshold_effect() -> None:
    # ddof = 1 vs 0 rescales all columns in a half identically (no rank change), but shifts
    # reported SRs, degradation intercept, and prob_loss at a non-zero threshold.
    rng = np.random.default_rng(42)
    x = rng.standard_normal((60, 6)) + 0.05
    r0 = cscv(x, n_blocks=6, ddof=0, loss_threshold=0.05)
    r1 = cscv(x, n_blocks=6, ddof=1, loss_threshold=0.05)
    assert r0.pbo == r1.pbo
    assert np.array_equal(r0.best_is, r1.best_is)
    assert np.array_equal(r0.rank_oos, r1.rank_oos)
    scale = math.sqrt((30 - 1) / 30)
    assert r1.sr_is == pytest.approx(r0.sr_is * scale, rel=1e-12)
    assert r1.sr_oos == pytest.approx(r0.sr_oos * scale, rel=1e-12)
    assert r1.degradation_slope == pytest.approx(r0.degradation_slope, rel=1e-12)
    assert r1.degradation_intercept == pytest.approx(r0.degradation_intercept * scale, rel=1e-12)


# ---------------------------------------------------------------------------
# Test 7: Split integrity and all 4 block policies (strict, drop_leading, uneven, r_overlap)
# ---------------------------------------------------------------------------


def test_combination_count_and_split_integrity() -> None:
    mask = cscv_combinations(16)
    assert mask.shape == (12870, 16)  # C(16, 8); the paper's "12,780" is a typo
    assert np.all(mask.sum(axis=1) == 8)
    assert len({tuple(r) for r in mask}) == 12870
    assert np.all(mask.sum(axis=0) == 12870 // 2)
    rows = {tuple(r) for r in mask}
    assert all(tuple(~np.array(r)) in rows for r in list(rows)[:200])


@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize("block_policy", ["strict", "drop_leading", "uneven", "r_overlap"])
def test_matches_direct_loop_all_block_policies(ddof: Ddof, block_policy: BlockPolicy) -> None:
    # Verify weighted non-negative sufficient statistics match an explicit np.vstack loop to 1e-12
    # for both divisible and non-divisible T and for ddof in {0, 1}.
    rng = np.random.default_rng(7)
    t = 60 if block_policy == "strict" else 62  # 62 % 6 = 2
    x = rng.standard_normal((t, 7)) + 0.05 * rng.standard_normal(7)
    res = cscv(x, n_blocks=6, ddof=ddof, block_policy=block_policy)

    if block_policy == "strict":
        blocks = np.split(x, 6)
    elif block_policy == "drop_leading":
        blocks = np.split(x[t % 6 :], 6)
    elif block_policy == "uneven":
        blocks = list(np.array_split(x, 6, axis=0))
    else:
        sn = t / 6
        blocks = []
        for i in range(1, 7):
            v = (i - 1) * sn + 1.0
            idx = []
            while v <= i * sn + 1e-12:
                idx.append(int(math.floor(v)) - 1)
                v += 1.0
            blocks.append(x[idx])

    for c, is_blocks in enumerate(itertools.combinations(range(6), 3)):
        xin = np.vstack([blocks[i] for i in is_blocks])
        xout = np.vstack([blocks[i] for i in range(6) if i not in is_blocks])
        sin = xin.mean(0) / xin.std(0, ddof=ddof)
        sout = xout.mean(0) / xout.std(0, ddof=ddof)
        k = int(np.argmax(sin))
        assert res.best_is[c] == k
        assert res.sr_is[c] == pytest.approx(sin[k], rel=1e-12)
        assert res.sr_oos[c] == pytest.approx(sout[k], rel=1e-12)
        assert res.sr_oos_all[c] == pytest.approx(sout, rel=1e-12)
        assert res.rank_oos[c] == 1 + np.sum(sout < sout[k])


def test_non_divisible_t_mod_s_policies() -> None:
    # T = 1000, S = 16 (remainder 8): strict refuses; drop_leading drops 8 oldest rows (pypbo);
    # uneven splits into 8x63 + 8x62 (fynance/sharpebench); r_overlap skips 8 rows (R pbo).
    rng = np.random.default_rng(19)
    x = rng.standard_normal((1000, 6))
    with pytest.raises(ValueError, match="divisible"):
        cscv(x, n_blocks=16, block_policy="strict")
    drop = cscv(x, n_blocks=16, block_policy="drop_leading")
    assert drop.n_rows_input == 1000 and drop.n_rows_used == 992
    assert drop.pbo == cscv(x[8:], n_blocks=16, block_policy="strict").pbo
    uneven = cscv(x, n_blocks=16, block_policy="uneven")
    assert uneven.n_rows_used == 1000
    assert uneven.block_lengths == (63,) * 8 + (62,) * 8
    r_ov = cscv(x, n_blocks=16, block_policy="r_overlap")
    assert r_ov.n_rows_used == 992  # 62.5 per block skips 1 row in every odd/even pair
    assert r_ov.n_combinations == 12870


# ---------------------------------------------------------------------------
# Tests 8 & 9: Ties (average vs min-rank) and NaN / zero-variance refusals
# ---------------------------------------------------------------------------


def test_ties_average_rank_vs_min_rank() -> None:
    # Test 8: n* tied with whole OOS field -> average rank gives (N+1)/2 (lambda = 0, not overfit
    # under "lt"), whereas min-rank (sharpebench) gives rank 1 and inflates PBO to 1.0.
    is_sr = np.array([0.25, 0.5, 0.75, 1.0])  # dyadic, so tied SRs are exact
    x = np.vstack([_block(is_sr), _block(np.full(4, 0.5))])
    avg = cscv(x, n_blocks=2, rule="lt", rank_method="average")
    mn = cscv(x, n_blocks=2, rule="le", rank_method="min")
    assert avg.rank_oos[0] == 2.5 and avg.logits[0] == 0.0 and avg.pbo == 0.5
    assert mn.rank_oos[0] == 1.0 and mn.pbo == 1.0


def test_refusals_are_loud() -> None:
    # Test 9: invalid S, single column, NaN, constant column, all-constant panel, invalid flags.
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="divisible"):
        cscv(rng.standard_normal((1000, 5)), n_blocks=16)
    with pytest.raises(ValueError, match="even"):
        cscv(rng.standard_normal((90, 5)), n_blocks=9)
    with pytest.raises(ValueError, match="2 columns"):
        cscv(rng.standard_normal((100, 1)), n_blocks=10)
    x = rng.standard_normal((100, 5))
    x[3, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cscv(x, n_blocks=10)
    x_col = rng.standard_normal((100, 5))
    x_col[:, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cscv(x_col, n_blocks=10)
    x = rng.standard_normal((100, 5))
    x[:, 1] = 0.01  # constant positive column: SR undefined, never ranked best
    with pytest.raises(ValueError, match="zero variance"):
        cscv(x, n_blocks=10)
    with pytest.raises(ValueError, match="zero variance"):
        cscv(np.tile([0.01, 0.02, -0.01], (100, 1)), n_blocks=10)
    with pytest.raises(ValueError, match="rule"):
        cscv(rng.standard_normal((100, 5)), n_blocks=10, rule="lte")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rank_method"):
        cscv(rng.standard_normal((100, 5)), n_blocks=10, rank_method="max")  # type: ignore[arg-type]


def test_column_constant_in_one_half_is_refused() -> None:
    rng = np.random.default_rng(0)
    for t, s in [(1000, 2), (20000, 4), (1600, 16)]:
        for _ in range(15):
            x = rng.standard_normal((t, 4)) * 0.01
            nb = t // s
            c = rng.choice([-1, 1]) * 10 ** rng.uniform(-6, 3)
            for b in rng.choice(s, s // 2, replace=False):
                x[b * nb : (b + 1) * nb, 1] = c
            with pytest.raises(ValueError, match="zero variance"):
                cscv(x, n_blocks=s)
    x = rng.standard_normal((1600, 4)) * 0.01
    x[:, 1] = 0.01 + 1e-10 * rng.standard_normal(1600)
    assert cscv(x, n_blocks=16).n_combinations == 12870


# ---------------------------------------------------------------------------
# Test 10: Degradation regression (canonical OOS~IS vs R pbo reversed & swapped)
# ---------------------------------------------------------------------------


def test_degradation_recovers_planted_line_and_r_swapped_bug() -> None:
    # Canonical OLS fits OOS (response) on IS; R pbo fits IS on OOS and swaps intercept/slope.
    rng = np.random.default_rng(3)
    x = paper_panel(rng, 1000, 50, 0.0)
    res = cscv(x, n_blocks=10, degradation_mode="oos_on_is")
    r_bug = cscv(x, n_blocks=10, degradation_mode="is_on_oos_swapped")
    a, b = np.polyfit(res.sr_is, res.sr_oos, 1)
    assert (res.degradation_slope, res.degradation_intercept) == pytest.approx((a, b))
    assert -1.3 < res.degradation_slope < -0.7
    # Reversed regression: IS = rev_intercept + rev_slope * OOS, then stored swapped!
    rev_slope, rev_intercept = np.polyfit(res.sr_oos, res.sr_is, 1)
    assert r_bug.degradation_slope == pytest.approx(rev_intercept)
    assert r_bug.degradation_intercept == pytest.approx(rev_slope)
    assert abs(r_bug.degradation_slope - res.degradation_slope) > 0.5

    # Exact planted line with non-unit slope (b = -0.5, a = 0.2):
    # S = 2, two combinations with distinct (IS, OOS) pairs: (0.4, 0.0) and (0.8, -0.2).
    # Col 0 has SR (0.4, 0.0) across the two blocks; col 1 has SR (-0.2, 0.8).
    planted = np.vstack(
        [
            _block(np.array([0.4, -0.2, -0.5])),
            _block(np.array([0.0, 0.8, -0.5])),
        ]
    )
    p_res = cscv(planted, n_blocks=2)
    assert p_res.degradation_slope == pytest.approx(-0.5, abs=1e-12)
    assert p_res.degradation_intercept == pytest.approx(0.2, abs=1e-12)
    p_r = cscv(planted, n_blocks=2, degradation_mode="is_on_oos_swapped")
    # Reversed IS = 0.4 - 2.0 * OOS -> R stores slope = 0.4, intercept = -2.0!
    assert p_r.degradation_slope == pytest.approx(0.4, abs=1e-12)
    assert p_r.degradation_intercept == pytest.approx(-2.0, abs=1e-12)


def test_degradation_nan_when_is_winner_sr_is_constant() -> None:
    rng = np.random.default_rng(11)
    half = rng.standard_normal((50, 4))
    half[:, 0] += 1.0
    x = np.vstack([half, half])
    x[50:, 1:] = rng.standard_normal((50, 3))
    res = cscv(x, n_blocks=2)
    assert np.all(res.best_is == 0)
    assert res.sr_is[0] == pytest.approx(res.sr_is[1])
    assert math.isnan(res.degradation_slope)
    assert math.isnan(res.degradation_intercept)


# ---------------------------------------------------------------------------
# Test 11: Second-order stochastic dominance (exact integral vs non-integrated bug)
# ---------------------------------------------------------------------------


def test_second_order_dominance_is_an_integral() -> None:
    # Selected {0, 0} vs benchmark {-1, 1}: mean-preserving spread. F_selected > F_benchmark on
    # [0, 1) so first-order fails, but the integral SD2 = [0, 0.5, 0] >= 0 so second-order holds.
    # Non-integrated "SD2" (pypbo, R pbo) falsely returns second_order = False.
    sd = stochastic_dominance([0.0, 0.0], [-1.0, 1.0], integrate_sd2=True)
    assert sd.grid.tolist() == [-1.0, 0.0, 1.0]
    assert sd.sd2.tolist() == [0.0, 0.5, 0.0]
    assert not sd.first_order and sd.second_order and sd.integrated_sd2
    assert np.any(sd.cdf_benchmark - sd.cdf_selected < 0)

    sd_bug = stochastic_dominance([0.0, 0.0], [-1.0, 1.0], integrate_sd2=False)
    assert not sd_bug.integrated_sd2
    assert not sd_bug.second_order
    assert sd_bug.sd2.tolist() == [0.5, -0.5, 0.0]

    rev = stochastic_dominance([-1.0, 1.0], [0.0, 0.0])
    assert rev.sd2.tolist() == [0.0, -0.5, 0.0]
    assert not rev.first_order and not rev.second_order
    up = stochastic_dominance([0.5, 1.5, 2.5], [0.0, 1.0, 2.0])
    assert up.first_order and up.second_order
    assert stochastic_dominance([1.0, 2.0], [1.0, 2.0]).first_order


def test_dominance_on_cscv_output() -> None:
    res = cscv(paper_panel(np.random.default_rng(5), 1000, 50, 0.0), n_blocks=10)
    sd = stochastic_dominance(res.sr_oos, res.sr_oos_all.ravel())
    assert not sd.first_order and not sd.second_order
    res = cscv(paper_panel(np.random.default_rng(5), 1000, 50, 3.0), n_blocks=10)
    sd = stochastic_dominance(res.sr_oos, res.sr_oos_all.ravel())
    assert sd.first_order and sd.second_order


# ---------------------------------------------------------------------------
# Test 12 & 13: Permutation/block-reversal invariance & noise SD sanity
# ---------------------------------------------------------------------------


def test_permutation_and_block_reversal_invariance() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((80, 9))
    base = cscv(x, n_blocks=8).pbo
    assert cscv(x[:, rng.permutation(9)], n_blocks=8).pbo == base
    rev = np.vstack(np.split(x, 8)[::-1])
    assert cscv(rev, n_blocks=8).pbo == base


@pytest.mark.slow
def test_noise_sd_at_n100_s16() -> None:
    # Test 13 (D2): one panel's PBO on iid noise has sd ~0.16 at N = 100, S = 16, not 0.0044.
    rng = np.random.default_rng(2026)
    vals = np.array([cscv(raw_noise_panel(rng, 1008, 100), n_blocks=16).pbo for _ in range(200)])
    assert abs(vals.mean() - 0.5) < 3 * 0.16 / math.sqrt(200)
    assert 0.13 < vals.std() < 0.19


# ---------------------------------------------------------------------------
# Pinned-SHA differential implementation reproductions & study infrastructure
# ---------------------------------------------------------------------------


def test_pinned_sha_differential_audit_catches_every_documented_bug() -> None:
    scenarios = {sc.scenario: sc for sc in run_differential_audit(seed=12345)}
    assert set(PBO_PROFILES) == {"canonical", "pypbo", "fynance", "sharpebench", "r_pbo", "def22"}

    # 1. Odd-N median rank: lt (0.0) vs le (1.0) vs r_pbo (0.0)
    odd = scenarios["odd_n_median_rank"].profiles
    assert odd["canonical"].pbo == 0.0
    assert odd["pypbo"].pbo == 1.0
    assert odd["fynance"].pbo == 1.0
    assert odd["sharpebench"].pbo == 1.0
    assert odd["r_pbo"].pbo == 0.0

    # 2. OOS ties: sharpebench min-rank inflates PBO to 1.0 (canonical = 0.5)
    ties = scenarios["oos_all_tied"].profiles
    assert ties["canonical"].pbo == 0.5
    assert ties["sharpebench"].pbo == 1.0

    # 3. Non-divisible T=1000, S=16: strict refuses; pypbo drops 8; uneven=1000; r_pbo skips 8
    nd = scenarios["non_divisible_t_mod_s"].profiles
    assert nd["canonical"].status == "error"
    assert nd["def22"].status == "error"
    assert nd["pypbo"].status == "ok" and nd["pypbo"].n_rows_used == 992
    assert nd["fynance"].status == "ok" and nd["fynance"].n_rows_used == 1000
    assert nd["sharpebench"].status == "ok" and nd["sharpebench"].n_rows_used == 1000
    assert nd["r_pbo"].status == "ok" and nd["r_pbo"].n_rows_used == 992

    # 4. All-NaN col: canonical/sharpebench refuse; fynance/pypbo -> PBO 0; r_pbo skips silently
    nan_s = scenarios["nan_column"].profiles
    assert nan_s["canonical"].status == "error"
    assert nan_s["sharpebench"].status == "error"
    assert nan_s["fynance"].status == "ok" and nan_s["fynance"].pbo == 0.0
    assert nan_s["pypbo"].status == "ok" and nan_s["pypbo"].pbo == 0.0
    assert nan_s["r_pbo"].status == "ok"

    # 5. Constant +0.01 col: canonical/pypbo/r_pbo refuse; fynance -> PBO 0; sharpebench SR=0
    const_s = scenarios["constant_positive_col"].profiles
    assert const_s["canonical"].status == "error"
    assert const_s["pypbo"].status == "error"
    assert const_s["r_pbo"].status == "error"
    assert const_s["fynance"].status == "ok" and const_s["fynance"].pbo == 0.0
    assert const_s["sharpebench"].status == "ok"

    # 6. Paper SR=0 degradation: canonical slope ~ -1, r_pbo swapped slope ~ 0
    deg_s = scenarios["paper_sr0_degradation"].profiles
    assert -1.3 < deg_s["canonical"].degradation_slope < -0.7
    assert abs(deg_s["r_pbo"].degradation_slope) < 0.2
    assert -1.3 < deg_s["r_pbo"].degradation_intercept < -0.7

    # Also verify r_pbo produces +inf logit whenever rank N is achieved
    rng = np.random.default_rng(9)
    skilled = paper_panel(rng, 200, 10, 3.0)
    prof_r = run_profile(skilled, "r_pbo", n_blocks=4)
    prof_c = run_profile(skilled, "canonical", n_blocks=4)
    assert prof_r.has_infinite_logit is True
    assert prof_c.has_infinite_logit is False


def test_figure6_study_checkpoint_resume_and_outputs(tmp_path: Path) -> None:
    subset = (
        FIGURE6_TABLE[0],
        FIGURE6_TABLE[15],
        FIGURE6_TABLE[28],
    )  # SR=0, (1,500,100), (2,1000,100)
    run_dir = tmp_path / "run"
    study1 = run_figure6_study(reps=5, n_blocks=10, seed=123, rows=subset, run_dir=run_dir)
    study2 = run_figure6_study(reps=5, n_blocks=10, seed=123, rows=subset, run_dir=run_dir)
    assert len(study1.rows) == 3
    assert [r.our_mean_cscv for r in study1.rows] == [r.our_mean_cscv for r in study2.rows]
    assert study1.rows[0].our_mean_cscv > 0.99

    out_dir = tmp_path / "out"
    diff = run_differential_audit(seed=42)
    write_pbo_audit(out_dir, figure6=study1, differential=diff)
    assert (out_dir / "figure6_reproduction.csv").exists()
    assert (out_dir / "differential_audit.csv").exists()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["external_packages_executed_live"] is False
    assert summary["figure6"]["n_rows"] == 3

    fig_path = tmp_path / "pbo_audit.png"
    assert plot_pbo_audit(study1, fig_path, noise_seed=42, dpi=100) is True
    assert fig_path.exists() and fig_path.stat().st_size > 1000

    # audit_pbo_panel sanity check
    panel = raw_noise_panel(np.random.default_rng(1), 40, 4)
    aud = audit_pbo_panel(panel, n_blocks=4, profiles=("canonical", "def22"))
    assert aud["canonical"].status == "ok" and aud["def22"].status == "ok"


def test_pbo_audit_edge_cases_regression(tmp_path: Path) -> None:
    # 1. prob_mc_single_split refuses 1-column and constant-column panels loudly
    with pytest.raises(ValueError, match="2 columns"):
        prob_mc_single_split(np.arange(10.0).reshape(10, 1))
    with pytest.raises(ValueError, match="zero variance"):
        prob_mc_single_split(np.ones((10, 2)))

    # 2. Figure6StudyResult.summary_dict() and write_pbo_audit() handle SR=0-only subsets
    sr0_study = run_figure6_study(reps=2, n_blocks=10, seed=1, rows=(FIGURE6_TABLE[0],))
    summ = sr0_study.summary_dict()
    assert summ["largest_paper_cscv_excess"] is None
    assert summ["sr0_min_mean_cscv"] > 0.99
    write_pbo_audit(tmp_path / "sr0_only", figure6=sr0_study)
    assert (tmp_path / "sr0_only" / "summary.json").exists()

    # 3. run_profile returns clean status='error' on 1-col or inf inputs even with NaNs present
    one_col_nan = np.array([[1.0], [np.nan], [2.0], [3.0]])
    assert run_profile(one_col_nan, "fynance", n_blocks=2).status == "error"
    inf_and_nan = np.array([[1.0, np.inf], [2.0, np.nan], [3.0, 4.0], [5.0, 6.0]])
    assert run_profile(inf_and_nan, "fynance", n_blocks=2).status == "error"

    # 4. logit_rank, paper_panel, and cscv reject NaN/Inf/float-blocks
    with pytest.raises(ValueError, match="finite"):
        logit_rank([math.nan, 2.0], 5)
    with pytest.raises(ValueError, match="finite"):
        paper_panel(np.random.default_rng(0), 10, 3, math.nan)
    with pytest.raises(ValueError, match="even integer"):
        cscv(np.random.default_rng(0).standard_normal((16, 3)), n_blocks=4.0)  # type: ignore[arg-type]
