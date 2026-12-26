"""Kernel long-run covariance: weights, arch oracle, Andrews bandwidth, prewhitening."""

from __future__ import annotations

import math

import numpy as np
import pytest
from arch.covariance.kernel import Bartlett, Parzen, QuadraticSpectral

from sharpecheck.hac import (
    andrews_bandwidth,
    autocovariances,
    kernel_weights,
    long_run_cov,
    newey_west_bandwidth,
)


def test_kernel_weights_values() -> None:
    lags = np.array([0, 1, 2, 3, 4])
    assert np.allclose(kernel_weights(lags, 2.0, "bartlett"), [1, 0.5, 0, 0, 0])
    # Parzen at x = 0.25, 0.5, 0.75, 1: 1 - 6/16 + 6/64; 0.25; 2 * 0.25^3; 0.
    pz = kernel_weights(lags, 4.0, "parzen")
    assert np.allclose(pz, [1, 1 - 6 / 16 + 6 / 64, 0.25, 2 * 0.25**3, 0.0])
    qs = kernel_weights(np.array([0.0, 1e-9, 1.0]), 1.0, "qs")
    assert qs[0] == 1.0 and qs[1] == pytest.approx(1.0)
    x = 1.0
    hand = (
        25
        / (12 * math.pi**2 * x**2)
        * (math.sin(6 * math.pi * x / 5) / (6 * math.pi * x / 5) - math.cos(6 * math.pi * x / 5))
    )
    assert qs[2] == pytest.approx(hand, rel=1e-12)


def test_kernel_validation() -> None:
    with pytest.raises(ValueError):
        kernel_weights([0, 1], 0.0)
    with pytest.raises(ValueError):
        kernel_weights([0, 1], 1.0, "gauss")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        long_run_cov(np.ones((10, 2)), dof_adjust=10)


@pytest.fixture
def series() -> np.ndarray:
    rng = np.random.default_rng(0)
    e = rng.standard_normal((400, 3))
    y = np.empty_like(e)
    y[0] = e[0]
    for t in range(1, 400):
        y[t] = 0.4 * y[t - 1] + e[t]
    y[:, 1] += 0.5 * y[:, 0]
    return y


@pytest.mark.parametrize("bw", [2.5, 6.0, 13.7])
def test_qs_equals_arch_fixed_bandwidth(series: np.ndarray, bw: float) -> None:
    ref = QuadraticSpectral(series, bandwidth=bw, df_adjust=0, center=True).cov.long_run
    assert np.max(np.abs(long_run_cov(series, "qs", bw) - ref)) < 1e-10


@pytest.mark.parametrize("bw", [2, 5, 9])
def test_bartlett_parzen_equal_arch(series: np.ndarray, bw: int) -> None:
    # arch truncates at lag `bandwidth` with weights k(j / (bandwidth + 1)).
    for cls, name in [(Bartlett, "bartlett"), (Parzen, "parzen")]:
        ref = cls(series, bandwidth=bw, df_adjust=0, center=True).cov.long_run
        assert np.max(np.abs(long_run_cov(series, name, bw + 1) - ref)) < 1e-10


def test_autocovariances_direct(series: np.ndarray) -> None:
    y = series - series.mean(axis=0)
    g = autocovariances(y)
    t = len(y)
    for j in (0, 1, 7, t - 1):
        assert np.allclose(g[j], y[j:].T @ y[: t - j] / t, atol=1e-12)


def test_andrews_bandwidth_hand_formula() -> None:
    rng = np.random.default_rng(3)
    t = 500
    y = np.empty(t)
    y[0] = 0
    e = rng.standard_normal(t)
    for i in range(1, t):
        y[i] = 0.5 * y[i - 1] + e[i]
    d = y - y.mean()
    rho = (d[:-1] @ d[1:]) / (d[:-1] @ d[:-1])
    s2 = np.mean((d[1:] - rho * d[:-1]) ** 2)
    a1 = 4 * rho**2 * s2**2 / ((1 - rho) ** 6 * (1 + rho) ** 2) / (s2**2 / (1 - rho) ** 4)
    a2 = 4 * rho**2 * s2**2 / (1 - rho) ** 8 / (s2**2 / (1 - rho) ** 4)
    assert andrews_bandwidth(y[:, None], "bartlett") == pytest.approx(1.1447 * (a1 * t) ** (1 / 3))
    assert andrews_bandwidth(y[:, None], "parzen") == pytest.approx(2.6614 * (a2 * t) ** 0.2)
    assert andrews_bandwidth(y[:, None], "qs") == pytest.approx(1.3221 * (a2 * t) ** 0.2)


def test_andrews_bandwidth_without_autocorrelation() -> None:
    y = np.tile([1.0, 0.0, -1.0, 0.0], 10)  # lag-1 autocovariance exactly 0
    assert andrews_bandwidth(y) == 1.0
    assert long_run_cov(y)[0, 0] > 0


def test_andrews_bandwidth_caps_rho() -> None:
    y = np.cumsum(np.ones(100)) ** 2  # deterministic trend: rho near 1
    bw = andrews_bandwidth(y[:, None])
    assert math.isfinite(bw) and bw > 0
    assert andrews_bandwidth(np.ones((20, 1))) == 1.0


def test_dof_adjust_scales() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((50, 2))
    a = long_run_cov(x, bandwidth=3.0)
    b = long_run_cov(x, bandwidth=3.0, dof_adjust=4)
    assert np.allclose(b, a * 50 / 46)


def test_one_dimensional_input() -> None:
    rng = np.random.default_rng(6)
    x = rng.standard_normal(100)
    assert long_run_cov(x).shape == (1, 1)


def _var1(t: int, amat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = amat.shape[0]
    e = rng.standard_normal((t + 500, k))
    y = np.zeros_like(e)
    for i in range(1, t + 500):
        y[i] = amat @ y[i - 1] + e[i]
    return y[500:]


def test_prewhitened_matches_true_lrv_var1() -> None:
    amat = np.array([[0.5, 0.1], [0.0, 0.3]])
    rng = np.random.default_rng(7)
    y = _var1(200_000, amat, rng)
    binv = np.linalg.inv(np.eye(2) - amat)
    truth = binv @ binv.T
    for pw in (True, False):
        est = long_run_cov(y, "qs", prewhiten=pw)
        assert np.all(np.abs(est - truth) / np.abs(truth).max() < 0.03), (pw, est, truth)


def test_prewhitening_near_unit_root_is_finite() -> None:
    rng = np.random.default_rng(8)
    y = np.cumsum(rng.standard_normal((300, 2)), axis=0)  # random walk: |A| ~ 1, capped
    est = long_run_cov(y, prewhiten=True)
    assert np.all(np.isfinite(est))
    assert np.all(np.linalg.eigvalsh(est) > 0)


@pytest.mark.parametrize("const", [0.1, 1 / 3, -0.07, 1e-3])
def test_constant_column_ignored_in_bandwidth_and_lrc(const: float) -> None:
    # A non-dyadic constant column leaves ~1e-17 rounding residuals after demeaning; it
    # must neither inflate the Andrews bandwidth nor corrupt VAR(1) prewhitening.
    rng = np.random.default_rng(42)
    t = 500
    e = rng.standard_normal(t)
    r = np.empty(t)
    r[0] = e[0]
    for i in range(1, t):
        r[i] = 0.5 * r[i - 1] + e[i]
    y = np.column_stack([r, np.full(t, const)])
    assert andrews_bandwidth(y) == pytest.approx(andrews_bandwidth(r), rel=1e-12)
    assert andrews_bandwidth(np.full(t, const)) == 1.0
    for pw in (False, True):
        lrc_y = long_run_cov(y, prewhiten=pw)
        lrc_r = long_run_cov(r, prewhiten=pw)
        assert lrc_y[0, 0] == pytest.approx(lrc_r[0, 0], rel=1e-12)
        assert lrc_y[0, 1] == 0.0 and lrc_y[1, 0] == 0.0 and lrc_y[1, 1] == 0.0


def test_newey_west_bandwidth_hand_formula_and_invariance() -> None:
    rng = np.random.default_rng(11)
    t = 500
    y = np.empty(t)
    y[0] = 0.0
    e = rng.standard_normal(t)
    for i in range(1, t):
        y[i] = 0.5 * y[i - 1] + e[i]
    d = y - y.mean()
    d = d / np.sqrt(np.mean(d * d))
    for kernel, exp, q, mult in (
        ("bartlett", 2 / 9, 1, 1.1447),
        ("parzen", 4 / 25, 2, 2.6614),
        ("qs", 2 / 25, 2, 1.3221),
    ):
        n = int(4.0 * (t / 100.0) ** exp)
        g = [float(d[j:] @ d[: t - j]) / t for j in range(n + 1)]
        s0 = g[0] + 2.0 * sum(g[1:])
        sq = 2.0 * sum((j**q) * g[j] for j in range(1, n + 1))
        hand = mult * ((sq / s0) ** 2 * t) ** (1.0 / (2 * q + 1))
        assert newey_west_bandwidth(y, kernel) == pytest.approx(hand, rel=1e-12)
    # Scale invariance, sign invariance, constant-column ignoring, and validation.
    y2 = np.column_stack([y, -3.5 * y + 7.0, np.full(t, 0.1)])
    assert newey_west_bandwidth(y2, "qs") == pytest.approx(newey_west_bandwidth(y, "qs"), rel=1e-12)
    assert newey_west_bandwidth(np.full(t, 0.1), "qs") == 1.0
    lrc_nw = long_run_cov(y, "qs", bandwidth="newey_west")
    lrc_exp = long_run_cov(y, "qs", bandwidth=newey_west_bandwidth(y, "qs"))
    assert np.allclose(lrc_nw, lrc_exp, rtol=1e-12)
    with pytest.raises(ValueError, match="bandwidth"):
        long_run_cov(y, "qs", bandwidth="bogus")  # type: ignore[arg-type]


def test_sharpe_ci_hac_bandwidth_and_kernel_passthrough() -> None:
    from sharpecheck.single import hac_se, sharpe_ci

    rng = np.random.default_rng(12)
    x = rng.standard_normal(300) * 0.02 + 0.004
    ci_nw = sharpe_ci(x, "hac", bandwidth="newey_west", kernel="bartlett")
    _, se_nw, _ = hac_se(x, prewhiten=False, bandwidth="newey_west", kernel="bartlett")
    assert ci_nw.se == pytest.approx(se_nw, rel=1e-12)
    ci_fix = sharpe_ci(x, "hac", bandwidth=15.0)
    _, se_fix, _ = hac_se(x, prewhiten=False, bandwidth=15.0)
    assert ci_fix.se == pytest.approx(se_fix, rel=1e-12)


def test_long_run_cov_prewhitened_effective_bandwidth_uses_residuals() -> None:
    from sharpecheck.hac import _long_run_cov_with_bw

    rng = np.random.default_rng(21)
    t = 1000
    y = np.empty(t)
    y[0] = 0.0
    e = rng.standard_normal(t)
    for i in range(1, t):
        y[i] = 0.7 * y[i - 1] + e[i]
    psi_raw, bw_raw = _long_run_cov_with_bw(y, "qs", "andrews", prewhiten=False)
    psi_pw, bw_pw = _long_run_cov_with_bw(y, "qs", "andrews", prewhiten=True)
    assert np.allclose(psi_raw, long_run_cov(y, "qs", "andrews", prewhiten=False), rtol=1e-12)
    assert np.allclose(psi_pw, long_run_cov(y, "qs", "andrews", prewhiten=True), rtol=1e-12)
    # VAR(1) prewhitening removes AR(1) persistence, so the residual bandwidth is far smaller.
    assert bw_raw > 5.0
    assert bw_pw < bw_raw / 2.0
    _, bw_nw_raw = _long_run_cov_with_bw(y, "qs", "newey_west", prewhiten=False)
    _, bw_nw_pw = _long_run_cov_with_bw(y, "qs", "newey_west", prewhiten=True)
    assert bw_nw_pw < bw_nw_raw / 2.0


def test_hac_bandwidth_and_shape_validation() -> None:
    import warnings

    rng = np.random.default_rng(31)
    y = rng.standard_normal((50, 2))
    for kernel in ("bartlett", "parzen", "qs"):
        with pytest.raises(ValueError, match="bandwidth"):
            long_run_cov(y, kernel, bandwidth=math.inf)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="bandwidth"):
            kernel_weights([0, 1], math.inf, kernel)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bandwidth"):
        long_run_cov(y, "qs", bandwidth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dof_adjust"):
        long_run_cov(y, "qs", dof_adjust=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="columns"):
        long_run_cov(np.empty((10, 0)), "qs")
    y3 = rng.standard_normal((10, 2, 2))
    with pytest.raises(ValueError, match="2-D"):
        andrews_bandwidth(y3)
    with pytest.raises(ValueError, match="2-D"):
        newey_west_bandwidth(y3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for kernel in ("bartlett", "parzen", "qs"):
            kernel_weights([math.inf], 2.0, kernel)  # type: ignore[arg-type]
    assert not caught
