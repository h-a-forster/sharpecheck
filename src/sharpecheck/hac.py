"""Kernel long-run covariance estimation (milestone M2).

Bartlett, Parzen and Quadratic-Spectral kernels, the Andrews (1991) AR(1)-plug-in automatic
bandwidth, and Andrews-Monahan (1992) VAR(1) prewhitening with recolouring. Used by the HAC
Sharpe-ratio methods (Lo 2002; Ledoit and Wolf 2008). Formulas: DESIGN 4.3.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from sharpecheck._validation import FloatArray, as_float_2d, corrected_mean, zero_variance

Kernel = Literal["bartlett", "parzen", "qs"]
BandwidthRule = Literal["andrews", "newey_west"]

KERNELS: tuple[Kernel, ...] = ("bartlett", "parzen", "qs")
BANDWIDTH_RULES: tuple[BandwidthRule, ...] = ("andrews", "newey_west")

#: Andrews (1991) and Andrews-Monahan (1992) cap on AR coefficients / singular values.
AR_CAP = 0.97


def _check_kernel(kernel: str) -> None:
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}, got {kernel!r}")


def kernel_weights(lags: ArrayLike, bandwidth: float, kernel: Kernel = "qs") -> FloatArray:
    """Kernel weights k(j / S_T) for integer lags ``j``."""
    _check_kernel(kernel)
    if isinstance(bandwidth, bool) or not (math.isfinite(bandwidth) and bandwidth > 0):
        raise ValueError(f"bandwidth must be finite and positive, got {bandwidth}")
    x = np.abs(np.asarray(lags, dtype=np.float64)) / float(bandwidth)
    if kernel == "bartlett":
        return np.where(x <= 1.0, 1.0 - x, 0.0)
    if kernel == "parzen":
        xm = np.where(x <= 1.0, x, 0.0)
        return np.where(
            x <= 0.5,
            1.0 - 6.0 * xm**2 + 6.0 * xm**3,
            np.where(x <= 1.0, 2.0 * (1.0 - xm) ** 3, 0.0),
        )
    z = 6.0 * np.pi * x / 5.0
    small = z < 1e-2  # series 1 - z^2/10 + z^4/280 avoids cancellation near 0
    zs = np.where(small, z, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        w = 3.0 / z**2 * (np.sin(z) / z - np.cos(z))
        poly = 1.0 - zs**2 / 10.0 + zs**4 / 280.0
    return np.where(small, poly, w)


def andrews_bandwidth(y: ArrayLike, kernel: Kernel = "qs") -> float:
    """Andrews (1991) automatic bandwidth from univariate AR(1) fits to each column of y.

    Each column is demeaned, divided by its sample standard deviation and fitted by OLS
    without intercept; ``|rho|`` is capped at 0.97. Equal weights across the standardised
    columns, i.e. Andrews' weights ``w_a = 1 / var_a^2`` on the raw columns, so the
    bandwidth does not change when a column is rescaled (DESIGN 4.3). Columns with zero
    variance are ignored; if all are degenerate, or no column has any lag-1 autocorrelation,
    the bandwidth is 1 (small, harmless because the covariance beyond lag 0 is then ~0).
    """
    _check_kernel(kernel)
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    a = as_float_2d(arr, "y", min_rows=3)
    t = a.shape[0]
    mu = corrected_mean(a, axis=0)
    a = a - mu
    var = np.mean(a * a, axis=0)
    const = zero_variance(var, mu)
    num1 = num2 = den = 0.0
    for idx, col in enumerate(a.T):
        if const[idx]:
            continue
        x0, x1 = col[:-1], col[1:]
        ss = float(x0 @ x0)
        if not ss > 0:
            continue
        rho = float(np.clip((x0 @ x1) / ss, -AR_CAP, AR_CAP))
        e = x1 - rho * x0
        s2 = float(np.mean(e * e)) / float(var[idx])
        s4 = s2 * s2
        num1 += 4 * rho**2 * s4 / ((1 - rho) ** 6 * (1 + rho) ** 2)
        num2 += 4 * rho**2 * s4 / (1 - rho) ** 8
        den += s4 / (1 - rho) ** 4
    if not (den > 0 and num2 > 0):
        return 1.0
    if kernel == "bartlett":
        return float(1.1447 * (num1 / den * t) ** (1 / 3))
    if kernel == "parzen":
        return float(2.6614 * (num2 / den * t) ** (1 / 5))
    return float(1.3221 * (num2 / den * t) ** (1 / 5))


def newey_west_bandwidth(y: ArrayLike, kernel: Kernel = "qs") -> float:
    """Newey and West (1994) nonparametric automatic bandwidth (Table II).

    Each column is demeaned and divided by its sample standard deviation (ignoring
    near-constant columns), so the bandwidth is invariant to column rescaling and sign
    flips. Sums diagonal sample autocovariances up to the kernel-specific truncation lag
    ``n = floor(4 * (T / 100) ** r)`` with ``r = 2/9`` (Bartlett, ``q = 1``), ``4/25``
    (Parzen, ``q = 2``), and ``2/25`` (QS, ``q = 2``). Returns ``1.0`` when all columns
    are constant or the nonparametric spectral estimate is non-positive or zero.
    """
    _check_kernel(kernel)
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    a = as_float_2d(arr, "y", min_rows=3)
    t = a.shape[0]
    mu = corrected_mean(a, axis=0)
    a = a - mu
    var = np.mean(a * a, axis=0)
    const = zero_variance(var, mu)
    if np.all(const):
        return 1.0
    active = a[:, ~const] / np.sqrt(var[~const])
    if kernel == "bartlett":
        exp, q, mult = 2.0 / 9.0, 1, 1.1447
    elif kernel == "parzen":
        exp, q, mult = 4.0 / 25.0, 2, 2.6614
    else:
        exp, q, mult = 2.0 / 25.0, 2, 1.3221
    n = min(t - 1, max(1, int(4.0 * (t / 100.0) ** exp)))
    s0 = float(np.sum(active * active) / t)
    sq = 0.0
    for j in range(1, n + 1):
        gj = float(np.sum(active[j:] * active[: t - j]) / t)
        s0 += 2.0 * gj
        sq += 2.0 * (j**q) * gj
    if not (s0 > 0.0 and sq != 0.0):
        return 1.0
    gamma_hat = (sq / s0) ** 2
    return float(mult * (gamma_hat * t) ** (1.0 / (2 * q + 1)))


def _resolve_bandwidth(
    a: FloatArray, kernel: Kernel, bandwidth: float | BandwidthRule | None
) -> float:
    if bandwidth is None or bandwidth == "andrews":
        return andrews_bandwidth(a, kernel)
    if bandwidth == "newey_west":
        return newey_west_bandwidth(a, kernel)
    if isinstance(bandwidth, str):
        raise ValueError(
            f"bandwidth must be a positive float or one of {BANDWIDTH_RULES}, got {bandwidth!r}"
        )
    if isinstance(bandwidth, bool):
        raise ValueError(f"bandwidth must be finite and positive, got {bandwidth!r}")
    bw = float(bandwidth)
    if not (math.isfinite(bw) and bw > 0):
        raise ValueError(f"bandwidth must be finite and positive, got {bandwidth}")
    return bw


def autocovariances(y: FloatArray) -> FloatArray:
    """All sample autocovariance matrices ``Gamma(j) = (1/T) sum_t y_t y_{t-j}'``, j=0..T-1.

    ``y`` (T x k) is used as given (no demeaning). Computed by FFT; returns (T, k, k).
    """
    t = y.shape[0]
    nfft = 1 << int(np.ceil(np.log2(2 * t)))
    f = np.fft.rfft(y, n=nfft, axis=0)
    # c[j, a, b] = sum_t y_{t+j, a} y_{t, b}
    c = np.fft.irfft(f[:, :, None] * np.conj(f[:, None, :]), n=nfft, axis=0)[:t]
    out: FloatArray = c / t
    return out


def kernel_sum(y: FloatArray, kernel: Kernel, bandwidth: float) -> FloatArray:
    """``sum_{|j| < T} k(j / S_T) Gamma(j)`` with ``Gamma(-j) = Gamma(j)'`` (no demeaning)."""
    t, k = y.shape
    if kernel == "qs":
        g = autocovariances(y)
        w = kernel_weights(np.arange(t), bandwidth, kernel)
    else:
        lmax = min(t - 1, int(np.floor(bandwidth)))
        g = np.empty((lmax + 1, k, k))
        for j in range(lmax + 1):
            g[j] = y[j:].T @ y[: t - j] / t
        w = kernel_weights(np.arange(lmax + 1), bandwidth, kernel)
    s = np.tensordot(w[1:], g[1:], axes=1) if len(w) > 1 else np.zeros((k, k))
    out: FloatArray = g[0] + s + s.T
    return out


def _long_run_cov_with_bw(
    y: ArrayLike,
    kernel: Kernel = "qs",
    bandwidth: float | BandwidthRule | None = None,
    *,
    prewhiten: bool = False,
    dof_adjust: int = 0,
) -> tuple[FloatArray, float]:
    """Internal implementation of :func:`long_run_cov` returning ``(psi, effective_bandwidth)``."""
    _check_kernel(kernel)
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    a = as_float_2d(arr, "y", min_rows=4)
    t, k = a.shape
    if (
        isinstance(dof_adjust, bool)
        or not isinstance(dof_adjust, (int, np.integer))
        or not 0 <= dof_adjust < t
    ):
        raise ValueError(f"dof_adjust must be an integer in [0, T), got {dof_adjust}")
    if isinstance(bandwidth, str):
        if bandwidth not in BANDWIDTH_RULES:
            raise ValueError(
                f"bandwidth must be a positive float or one of {BANDWIDTH_RULES}, got {bandwidth!r}"
            )
    elif bandwidth is not None and (
        isinstance(bandwidth, bool) or not (math.isfinite(bandwidth) and bandwidth > 0)
    ):
        raise ValueError(f"bandwidth must be finite and positive, got {bandwidth}")
    mu = corrected_mean(a, axis=0)
    a = a - mu
    # Work on standardised columns and scale back at the end, so the estimate is
    # equivariant under rescaling a column (the singular-value cap is not otherwise).
    # Near-constant columns (variance zero up to rounding of the mean) are zeroed out so
    # rounding noise is never amplified to unit variance or fed into VAR(1) prewhitening.
    var = np.mean(a * a, axis=0)
    const = zero_variance(var, mu)
    sd = np.where(const, 0.0, np.sqrt(var))
    a = np.where(const, 0.0, a / np.where(const, 1.0, sd))
    scale: FloatArray = t / (t - dof_adjust) * np.outer(sd, sd)
    if not prewhiten:
        bw = _resolve_bandwidth(a, kernel, bandwidth)
        return scale * kernel_sum(a, kernel, bw), bw
    y0, y1 = a[:-1], a[1:]
    coef, *_ = np.linalg.lstsq(y0, y1, rcond=None)  # y1 ~ y0 @ coef, so A = coef.T
    amat = coef.T
    u, sv, vt = np.linalg.svd(amat)
    if np.any(sv > AR_CAP):
        amat = u @ np.diag(np.minimum(sv, AR_CAP)) @ vt
    e = y1 - y0 @ amat.T
    bw = _resolve_bandwidth(e, kernel, bandwidth)
    psi_e = kernel_sum(e, kernel, bw)
    binv = np.linalg.inv(np.eye(k) - amat)
    return scale * (binv @ psi_e @ binv.T), bw


def long_run_cov(
    y: ArrayLike,
    kernel: Kernel = "qs",
    bandwidth: float | BandwidthRule | None = None,
    *,
    prewhiten: bool = False,
    dof_adjust: int = 0,
) -> FloatArray:
    """Kernel estimate of the long-run covariance of the (T x k) series ``y``.

    ``y`` is demeaned internally. ``dof_adjust = d`` multiplies by T / (T - d) (Ledoit and
    Wolf 2008 use d = 4 for the difference test). ``bandwidth=None`` or ``"andrews"`` uses
    :func:`andrews_bandwidth`, ``"newey_west"`` uses :func:`newey_west_bandwidth` (on the
    prewhitened residuals when ``prewhiten``), and a positive float fixes ``S_T``.

    Prewhitening (Andrews and Monahan 1992): OLS VAR(1) ``y_t = A y_{t-1} + e_t``; singular
    values of ``A`` above 0.97 are set to 0.97 and the residuals recomputed; the estimate
    on ``e`` is recoloured by ``(I - A)^{-1} Psi_e (I - A)^{-T}``.

    All steps run on columns divided by their sample standard deviations and the result is
    scaled back, so rescaling a column of ``y`` rescales the estimate exactly (DESIGN 4.3).
    """
    return _long_run_cov_with_bw(y, kernel, bandwidth, prewhiten=prewhiten, dof_adjust=dof_adjust)[
        0
    ]
