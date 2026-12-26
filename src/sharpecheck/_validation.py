"""Input validation shared by the public functions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def zero_variance(var: ArrayLike, mean: ArrayLike) -> NDArray[np.bool_]:
    """True where a variance is zero up to the rounding of the mean.

    A constant series has a variance of order ``(eps * mean)^2``, not exactly 0. Its Sharpe
    ratio is undefined, not huge. ``var`` must be computed from demeaned values.
    """
    v = np.asarray(var, dtype=np.float64)
    m = np.asarray(mean, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        sd = np.sqrt(np.where(v > 0.0, v, 0.0))
        return np.asarray(~((v > 0.0) & (sd > 1e-14 * np.abs(m))), dtype=np.bool_)


def corrected_mean(a: FloatArray, axis: int) -> FloatArray:
    """Mean along ``axis`` with one correction pass (the corrected two-pass algorithm).

    NumPy reduces a strided axis with a running sum whose rounding error grows with its
    length, so a constant column's plain mean can be off by far more than ``eps * mean``;
    deviations from it then give a variance that ``zero_variance`` does not recognise.
    """
    m = a.mean(axis=axis, keepdims=True)
    m = m + (a - m).mean(axis=axis, keepdims=True)
    return np.asarray(np.squeeze(m, axis=axis), dtype=np.float64)


def as_float_1d(x: ArrayLike, name: str, min_len: int = 2) -> FloatArray:
    """Return ``x`` as a finite 1-D float64 array of length >= ``min_len`` or raise."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if a.size < min_len:
        raise ValueError(f"{name} needs at least {min_len} observations, got {a.size}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def as_float_2d(x: ArrayLike, name: str, min_rows: int = 2, min_cols: int = 1) -> FloatArray:
    """Return ``x`` as a finite 2-D float64 array (T x k) with >= ``min_rows`` rows or raise."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-D (T x k), got shape {a.shape}")
    if a.shape[0] < min_rows:
        raise ValueError(f"{name} needs at least {min_rows} rows, got {a.shape[0]}")
    if a.shape[1] < min_cols:
        raise ValueError(f"{name} needs at least {min_cols} columns, got {a.shape[1]}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def check_level(level: float, name: str = "level") -> float:
    """Validate a confidence or significance level in (0, 1)."""
    v = float(level)
    if not 0.0 < v < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {level}")
    return v
