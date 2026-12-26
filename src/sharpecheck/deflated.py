"""Selection-adjusted Sharpe-ratio inference (milestone M4).

- expected maximum of N trial SRs: the Bailey-Lopez de Prado (2014) Gumbel approximation
  and the exact expectation of the maximum of N iid normals (quadrature), with the
  equicorrelated extension E = sqrt(1 - rho) E[max_N], Var = rho + (1 - rho) Var[max_N]
- deflated Sharpe ratio (BLdP 2014, eq. 2)
- implied number of independent trials N_hat = rho_bar + (1 - rho_bar) M (BLdP 2014, eq. 9)
- pFDR and oFDR (Lopez de Prado, Lipton and Zoonekynd 2025)

Formulas: DESIGN 4.6.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import integrate, special, stats

from sharpecheck._validation import as_float_2d, check_level, corrected_mean
from sharpecheck.results import TestResult
from sharpecheck.single import psr, sr_variance

EmaxMethod = Literal["gumbel", "exact"]

EULER_GAMMA = 0.5772156649015329


def _check_rho(rho: float) -> None:
    if not 0.0 <= rho < 1.0:
        raise ValueError(f"rho must be in [0, 1), got {rho}")


@lru_cache(maxsize=4096)
def max_normal_moments(n: float) -> tuple[float, float]:
    """``(E[M_n], Var[M_n])`` of the maximum of ``n`` iid N(0, 1) by adaptive quadrature.

    ``n`` may be non-integer (``n phi(z) Phi(z)^(n-1)`` is still a density).
    """
    if not (math.isfinite(n) and n >= 1):
        raise ValueError(f"n must be finite and >= 1, got {n}")
    if n == 1:
        return 0.0, 1.0

    log_n = math.log(n)
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)

    def dens(z: float) -> float:
        log_f = log_n - 0.5 * z * z - half_log_2pi + (n - 1.0) * float(special.log_ndtr(z))
        return math.exp(log_f) if log_f > -745.0 else 0.0

    # Centre the quadrature window around the mode z_n ~ Phi^{-1}(1 - 1/(n+1)) so the
    # narrow peak of the maximum's density is resolved cleanly even for huge n (e.g. 1e16).
    mode = float(stats.norm.isf(1.0 / (n + 1.0)))
    lo = min(-9.0, mode - 10.0) if n < 1e4 else mode - 10.0
    hi = mode + 10.0
    kw: dict[str, Any] = {"points": [mode], "limit": 200, "epsabs": 1e-12}
    m1 = integrate.quad(lambda z: z * dens(z), lo, hi, **kw)[0]
    m2 = integrate.quad(lambda z: (z - m1) ** 2 * dens(z), lo, hi, **kw)[0]
    return m1, m2


def expected_max_sr(
    n_trials: float, var_sr: float, *, rho: float = 0.0, method: EmaxMethod = "gumbel"
) -> float:
    """Expected maximum of ``n_trials`` zero-mean trial SRs with variance ``var_sr``.

    ``method="gumbel"``: BLdP (2014) eq. 1,
    ``sqrt(V) ((1 - g) z(1 - 1/N) + g z(1 - 1/(N e)))``; ``"exact"``: ``sqrt(V) E[M_N]``.
    With equicorrelation ``rho`` both are multiplied by ``sqrt(1 - rho)`` (one-factor
    construction). ``n_trials = 1`` gives 0.
    """
    _check_rho(rho)
    if not (math.isfinite(n_trials) and n_trials >= 1):
        raise ValueError(f"n_trials must be finite and >= 1, got {n_trials}")
    if not (math.isfinite(var_sr) and var_sr >= 0):
        raise ValueError(f"var_sr must be finite and non-negative, got {var_sr}")
    if method not in ("gumbel", "exact"):
        raise ValueError(f"method must be 'gumbel' or 'exact', got {method!r}")
    if n_trials == 1:
        return 0.0
    if method == "gumbel":
        z1 = stats.norm.isf(1.0 / n_trials)
        z2 = stats.norm.isf(1.0 / (n_trials * math.e))
        # Clamp at 0 for non-integer n_trials in (1, ~1.335) where the asymptotic Gumbel
        # formula dips negative (e.g. implied_trials under high correlation).
        e = max(0.0, float((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))
    else:
        e = max_normal_moments(float(n_trials))[0]
    return math.sqrt(var_sr) * math.sqrt(1 - rho) * e


def var_max_sr(n_trials: float, var_sr: float, *, rho: float = 0.0) -> float:
    """Variance of the maximum of ``n_trials`` trial SRs (exact, equicorrelated normal)."""
    _check_rho(rho)
    if not (math.isfinite(var_sr) and var_sr >= 0):
        raise ValueError(f"var_sr must be finite and non-negative, got {var_sr}")
    return float(var_sr * (rho + (1 - rho) * max_normal_moments(float(n_trials))[1]))


def implied_trials(n_trials: int, avg_corr: float) -> float:
    """Implied number of independent trials, BLdP (2014) eq. 9.

    ``avg_corr`` is clipped to [0, 1]; the result is at least 1.
    """
    if isinstance(n_trials, bool) or n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    ac = float(avg_corr)
    if not math.isfinite(ac):
        raise ValueError(f"avg_corr must be finite, got {avg_corr}")
    r = min(max(ac, 0.0), 1.0)
    return max(1.0, r + (1 - r) * n_trials)


def deflated_sharpe_ratio(
    sr: float,
    nobs: int,
    n_trials: float,
    var_sr: float,
    g3: float = 0.0,
    g4: float = 3.0,
    *,
    emax_method: EmaxMethod = "gumbel",
) -> float:
    """DSR = PSR(sr0 = expected_max_sr(n_trials, var_sr)) with the observed-variance PSR."""
    sr0 = expected_max_sr(n_trials, var_sr, method=emax_method)
    return psr(sr, sr0, nobs, g3, g4, variance_at="observed")


def dsr_test(
    trial_returns: ArrayLike,
    *,
    n_trials: float | None = None,
    var_sr: float | None = None,
    emax_method: EmaxMethod = "gumbel",
) -> TestResult:
    """DSR test on the best column of a (T x N) matrix of trial returns.

    ``n_trials`` defaults to the number of columns and ``var_sr`` to the ddof-1
    cross-sectional variance of the column SRs, as practitioners compute it.
    ``pvalue = 1 - DSR``; the statistic is the DSR.
    """
    x = as_float_2d(trial_returns, "trial_returns", min_rows=3)
    t, n = x.shape
    mu = corrected_mean(x, axis=0)
    d = x - mu
    scale = np.max(np.abs(d), axis=0)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    ds = d / safe_scale
    sd = scale * np.sqrt(np.mean(ds * ds, axis=0))
    if np.any(~(sd > 1e-14 * np.abs(mu))):
        return TestResult("dsr", math.nan, math.nan, t, "greater", {"reason": "zero variance"})
    srs = mu / sd
    k = int(np.argmax(srs))
    nt = float(n if n_trials is None else n_trials)
    if var_sr is None:
        if n < 2:
            raise ValueError("var_sr is required with a single trial")
        vs = float(np.var(srs, ddof=1))
    else:
        vs = float(var_sr)
    zk = d[:, k] / sd[k]
    zk2 = zk * zk
    g3 = float(np.mean(zk2 * zk))
    g4 = float(np.mean(zk2 * zk2))
    sr0 = expected_max_sr(nt, vs, method=emax_method)
    v = sr_variance(float(srs[k]), t - 1, g3, g4)
    det: dict[str, Any] = {
        "best": k,
        "sr_best": float(srs[k]),
        "sr0": sr0,
        "n_trials": nt,
        "var_sr": vs,
    }
    if not v > 0:
        det["reason"] = "non-positive variance term"
        return TestResult("dsr", math.nan, math.nan, t, "greater", det)
    z = (float(srs[k]) - sr0) / math.sqrt(v)
    return TestResult("dsr", float(stats.norm.cdf(z)), float(stats.norm.sf(z)), t, "greater", det)


def pfdr(p_h1: float, alpha: float, beta: float) -> float:
    """Posterior probability of H0 given a rejection at level ``alpha`` (LZL 2025)."""
    check_level(p_h1, "p_h1")
    check_level(alpha, "alpha")
    if not 0.0 <= beta < 1.0:
        raise ValueError(f"beta must be in [0, 1), got {beta}")
    return 1.0 / (1.0 + (1.0 - beta) * p_h1 / (alpha * (1.0 - p_h1)))


def ofdr(
    sr: float,
    sr0: float,
    sr1: float,
    nobs: float,
    p_h1: float,
    g3: float = 0.0,
    g4: float = 3.0,
    *,
    rho: float = 0.0,
) -> float:
    """Posterior probability of H0 given the observed ``sr`` (LZL 2025).

    ``p_k = 1 - PSR(sr; sr_k)`` with the null-variance convention;
    ``oFDR = p0 (1 - p_H1) / (p0 (1 - p_H1) + p1 p_H1)``. Computed from log tail
    probabilities, because both ``p_k`` underflow for a strong track record. Returns
    ``nan`` when a variance term is not positive.
    """
    check_level(p_h1, "p_h1")

    def log_p(sr_k: float) -> float:
        v = sr_variance(sr_k, nobs, g3, g4, rho)
        return float(stats.norm.logsf((sr - sr_k) / math.sqrt(v))) if v > 0 else math.nan

    with np.errstate(over="ignore"):
        odds = np.exp(log_p(sr1) - log_p(sr0)) * p_h1 / (1 - p_h1)  # p1 p_H1 / (p0 (1 - p_H1))
    return float(1.0 / (1.0 + odds))
