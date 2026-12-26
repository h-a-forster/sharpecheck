"""Tests for the difference of two Sharpe ratios (milestone M3).

- ``jkm_test``      Jobson and Korkie (1981) with the Memmel (2003) correction (iid normal)
- ``lw_hac_test``   Ledoit and Wolf (2008) section 3.1: delta method, QS kernel, optional
                    prewhitening, T/(T-4) adjustment
- ``lw_boot_test``  Ledoit and Wolf (2008) section 3.2: studentized circular block bootstrap,
                    p-value by eq. (9); ``block=1`` is their Boot-IID variant
                    (original-data SE from the sample covariance, LW section 3.2.1)

Formulas: DESIGN 4.5. All tests are two-sided tests of H0: SR_1 = SR_2 on paired series.
SRs use the ddof-0 moment estimators throughout.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from sharpecheck._validation import FloatArray, as_float_1d, check_level, zero_variance
from sharpecheck.results import TestResult


def _pair(x1: ArrayLike, x2: ArrayLike, min_len: int = 5) -> tuple[FloatArray, FloatArray]:
    a = as_float_1d(x1, "x1", min_len=min_len)
    b = as_float_1d(x2, "x2", min_len=min_len)
    if a.size != b.size:
        raise ValueError(f"x1 and x2 must have equal length, got {a.size} and {b.size}")
    return a, b


def _is_positive_rescaling(z1: FloatArray, z2: FloatArray, sr1: float, sr2: float) -> bool:
    """True when x2 == c * x1 (c > 0) up to floating-point rounding."""
    one_minus_rho = 0.5 * float(np.mean((z1 - z2) ** 2))
    return one_minus_rho <= 1e-24 and abs(sr1 - sr2) <= 1e-12 * (1.0 + abs(sr1) + abs(sr2))


def jkm_variance(sr1: float, sr2: float, rho: float, nobs: float) -> float:
    """Jobson-Korkie variance of ``SR_1 - SR_2`` with the Memmel (2003) correction."""
    return (2 - 2 * rho + 0.5 * (sr1**2 + sr2**2 - 2 * sr1 * sr2 * rho**2)) / nobs


def jkm_test(x1: ArrayLike, x2: ArrayLike) -> TestResult:
    """Jobson-Korkie-Memmel test of equal Sharpe ratios.

    ``Var = (2 - 2 rho + (SR1^2 + SR2^2 - 2 SR1 SR2 rho^2) / 2) / T`` with ``rho`` the
    sample correlation (Memmel 2003); two-sided normal p-value.
    """
    a, b = _pair(x1, x2, 2)
    t = a.size
    ma, mb = float(a.mean()), float(b.mean())
    da, db = a - ma, b - mb
    va, vb = float(np.mean(da * da)), float(np.mean(db * db))
    if zero_variance(va, ma) or zero_variance(vb, mb):
        return TestResult("jkm", math.nan, math.nan, t, details={"reason": "zero variance"})
    sa, sb = math.sqrt(va), math.sqrt(vb)
    sr1, sr2 = ma / sa, mb / sb
    z1, z2 = da / sa, db / sb
    one_minus_rho = 0.5 * float(np.mean((z1 - z2) ** 2))
    rho = max(-1.0, min(1.0, 1.0 - one_minus_rho))
    var = (
        2.0 * one_minus_rho
        + 0.5 * ((sr1 - sr2) ** 2 + 2.0 * sr1 * sr2 * one_minus_rho * (2.0 - one_minus_rho))
    ) / t
    delta = float(sr1 - sr2)
    det: dict[str, Any] = {"delta": delta, "sr1": float(sr1), "sr2": float(sr2), "rho": rho}
    scale = (2.0 + 0.5 * (sr1**2 + sr2**2)) / t
    if not (var > 1e-24 * scale) or _is_positive_rescaling(z1, z2, sr1, sr2):
        det["reason"] = "non-positive variance (perfectly correlated series)"
        return TestResult("jkm", math.nan, math.nan, t, details=det)
    se = math.sqrt(var)
    z = delta / se
    det["se"] = se
    return TestResult("jkm", z, float(2 * stats.norm.sf(abs(z))), t, details=det)


def lw_hac_se(x1: ArrayLike, x2: ArrayLike, *, prewhiten: bool = True) -> tuple[float, float]:
    """``(Delta_hat, se)`` of ``SR_1 - SR_2`` by the Ledoit-Wolf (2008) HAC delta method.

    ``se`` is ``nan`` when a variance is zero or the quadratic form is not positive.
    """
    from sharpecheck.hac import long_run_cov

    a, b = _pair(x1, x2, min_len=5)
    t = a.size
    m1, m2 = float(a.mean()), float(b.mean())
    g1, g2 = float(np.mean(a * a)), float(np.mean(b * b))
    d1, d2 = a - m1, b - m2
    v1, v2 = float(np.mean(d1 * d1)), float(np.mean(d2 * d2))
    if zero_variance(v1, m1) or zero_variance(v2, m2):
        return math.nan, math.nan
    s1, s2 = math.sqrt(v1), math.sqrt(v2)
    sr1, sr2 = m1 / s1, m2 / s2
    delta = float(sr1 - sr2)
    if _is_positive_rescaling(d1 / s1, d2 / s2, sr1, sr2):
        return delta, math.nan
    grad = np.array([g1 / v1**1.5, -g2 / v2**1.5, -m1 / (2 * v1**1.5), m2 / (2 * v2**1.5)])
    y = np.column_stack([d1, d2, a * a - g1, b * b - g2])
    try:
        psi = long_run_cov(y, "qs", prewhiten=prewhiten, dof_adjust=4)
    except np.linalg.LinAlgError:
        return delta, math.nan
    q = float(grad @ psi @ grad)
    g_1 = np.array([grad[0], grad[2]])
    g_2 = np.array([grad[1], grad[3]])
    q_scale = float(
        g_1 @ psi[np.ix_([0, 2], [0, 2])] @ g_1 + g_2 @ psi[np.ix_([1, 3], [1, 3])] @ g_2
    )
    if not (math.isfinite(q) and q > 0 and q > 1e-24 * max(q_scale, 0.0)):
        return delta, math.nan
    return delta, math.sqrt(q / t)


def lw_hac_test(x1: ArrayLike, x2: ArrayLike, *, prewhiten: bool = True) -> TestResult:
    """Ledoit-Wolf HAC test of equal Sharpe ratios (QS kernel, Andrews bandwidth)."""
    a, b = _pair(x1, x2)
    name = "lw_hac_pw" if prewhiten else "lw_hac"
    delta, se = lw_hac_se(a, b, prewhiten=prewhiten)
    det: dict[str, object] = {"delta": delta, "se": se, "prewhiten": prewhiten}
    if not (math.isfinite(se) and se > 0):
        det["reason"] = "standard error undefined"
        return TestResult(name, math.nan, math.nan, a.size, details=det)
    z = delta / se
    return TestResult(name, z, float(2 * stats.norm.sf(abs(z))), a.size, details=det)


def lw_boot_test(
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    block: int | None = None,
    n_boot: int = 4999,
    seed: int | np.random.Generator | None = None,
    level: float = 0.95,
) -> TestResult:
    """Ledoit-Wolf studentized bootstrap test of equal Sharpe ratios.

    ``block=None`` uses :func:`sharpecheck.bootstrap.default_block`. ``d = |Delta|/se``,
    ``d*_m = |Delta*_m - Delta| / se*_m``, ``p = (1 + #{d* >= d}) / (M + 1)`` (LW eq. 9).
    ``details`` carries the symmetric bootstrap interval ``Delta -/+ q_level(d*) se``.
    ``se`` is the prewhitened LW HAC SE, or the iid sample-covariance SE when ``block=1``
    (Boot-IID, LW 2008 section 3.2.1).
    """
    from sharpecheck.bootstrap import default_block, studentized_diff_boot

    check_level(level)
    if block is not None and (isinstance(block, bool) or not isinstance(block, (int, np.integer))):
        raise ValueError(f"block must be an integer, got {block!r}")
    min_len = 4 if block is not None and int(block) == 1 else 5
    a, b = _pair(x1, x2, min_len=min_len)
    t = a.size
    blk = default_block(t) if block is None else int(block)
    # studentized_diff_boot computes SR_j - SR_0; put x2 in column 0.
    delta, se, tstar = studentized_diff_boot(np.column_stack([b, a]), blk, n_boot, seed)
    d0, s0 = float(delta[0]), float(se[0])
    ts = np.abs(tstar[:, 0])
    ts = ts[np.isfinite(ts)]
    det: dict[str, object] = {"delta": d0, "se": s0, "block": blk, "n_boot": n_boot}
    if not (math.isfinite(s0) and s0 > 0) or ts.size == 0:
        det["reason"] = "standard error undefined"
        return TestResult("lw_boot", math.nan, math.nan, t, details=det)
    d = abs(d0) / s0
    p = (1 + int(np.sum(ts >= d))) / (ts.size + 1)
    q = float(np.quantile(ts, level))
    det.update({"ci_lower": d0 - q * s0, "ci_upper": d0 + q * s0, "level": level})
    det["n_valid"] = int(ts.size)
    return TestResult("lw_boot", d0 / s0, p, t, details=det)
