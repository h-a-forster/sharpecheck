"""Sample moments used by every Sharpe-ratio method (milestone M1).

Conventions (DESIGN 3): ``sr = mean / sd`` with ``sd`` the ddof=0 standard deviation
(the delta-method and PSR literature use moment estimators); ``g3``/``g4`` are the
population-moment skewness and non-excess kurtosis; ``rho1`` is the lag-1 sample
autocorrelation of the returns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from sharpecheck._validation import FloatArray, as_float_1d, corrected_mean


@dataclass(frozen=True)
class Moments:
    """Per-period summary statistics of one return series."""

    nobs: int
    mean: float
    sd: float
    sr: float
    g3: float
    g4: float
    rho1: float


def sample_moments(x: ArrayLike) -> Moments:
    """Return the sample moments of a 1-D excess-return series.

    Raises ``ValueError`` on fewer than 2 observations or non-finite values. With zero
    variance, ``sr``, ``g3``, ``g4`` and ``rho1`` are ``nan``.
    """
    a = as_float_1d(x, "x")
    n = a.size
    mu = float(corrected_mean(a, axis=0))
    d = a - mu
    scale = float(np.max(np.abs(d)))
    if scale == 0.0:
        return Moments(n, mu, 0.0, math.nan, math.nan, math.nan, math.nan)
    if 1e-100 < scale < 1e100:
        sd = math.sqrt(float(np.mean(d * d)))
    else:
        ds = d / scale
        sd = scale * math.sqrt(float(np.mean(ds * ds)))
    if not (sd > 1e-14 * abs(mu)):
        return Moments(n, mu, 0.0, math.nan, math.nan, math.nan, math.nan)
    z = d / sd
    z2 = z * z
    g3 = float(np.mean(z2 * z))
    g4 = float(np.mean(z2 * z2))
    rho1 = float(np.dot(z[1:], z[:-1]) / n)
    return Moments(n, mu, sd, mu / sd, g3, g4, rho1)


def batch_moments(x: FloatArray) -> dict[str, FloatArray]:
    """Vectorised moments for a (reps x T) batch (rows are series); same conventions.

    Returns arrays ``mean, sd, sr, g3, g4, rho1``; rows with zero variance give ``nan``.
    Raises ``ValueError`` on non-2D input, ``T < 2``, or non-finite values.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError(f"x must be (reps x T) with T >= 2, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("x contains NaN or infinite values")
    n = a.shape[1]
    if a.shape[0] == 0:
        empty = np.empty(0, dtype=np.float64)
        return {k: empty.copy() for k in ("mean", "sd", "sr", "g3", "g4", "rho1")}
    mu = corrected_mean(a, axis=1)
    d = a - mu[:, None]
    scale = np.max(np.abs(d), axis=1)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    ds = d / safe_scale[:, None]
    sd_raw = scale * np.sqrt(np.mean(ds * ds, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        bad = ~(sd_raw > 1e-14 * np.abs(mu))
        sd = np.where(bad, np.nan, sd_raw)
        z = d / sd[:, None]
        z2 = z * z
        g3 = np.mean(z2 * z, axis=1)
        g4 = np.mean(z2 * z2, axis=1)
        rho1 = np.einsum("ij,ij->i", z[:, 1:], z[:, :-1]) / n
        return {
            "mean": mu,
            "sd": np.where(bad, 0.0, sd),
            "sr": mu / sd,
            "g3": g3,
            "g4": g4,
            "rho1": rho1,
        }
