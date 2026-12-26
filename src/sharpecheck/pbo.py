"""Probability of backtest overfitting by combinatorially symmetric cross-validation (CSCV).

Implements Algorithm 2.3 of Bailey, Borwein, Lopez de Prado and Zhu (2017), *The Probability of
Backtest Overfitting*, J. Comput. Finance 20(4) (SSRN 2326253; Nov 2014 working paper for the
Monte Carlo / EVT study in Sec. 7 and Figure 6), plus:

- configurable convention flags on :func:`cscv` and :func:`stochastic_dominance` (canonical
  defaults match the paper strictly; opt-in flags reproduce documented divergences in other
  implementations);
- the Eq. 7.2 Extreme Value Theory oracle (:func:`evt_pbo`), the full 48-row Figure 6 reference
  table (:data:`FIGURE6_TABLE`), and a reproducible Figure 6 Monte Carlo study
  (:func:`run_figure6_study`);
- pinned-SHA specification profiles (:data:`PBO_PROFILES`) and a differential convention audit
  (:func:`audit_pbo_panel`, :func:`run_differential_audit`, :func:`audit_ken_french_pbo`)
  modeled from source text of ``pypbo``, ``fynance``, ``sharpebench``, and R ``pbo`` 1.3.5
  without installing or executing unvetted third-party packages.

Canonical defaults (see ``docs/pbo.md`` and ``docs/pbo-audit.md``):

- ``block_policy="strict"``: ``T`` must be divisible by even ``S``; contiguous blocks of ``T / S``
  rows, all ``C(S, S / 2)`` combinations in lexicographic order of IS blocks.
- ``ddof=0``: per-period Sharpe ratio ``mean / std`` with population variance (DESIGN 3).
- IS winner ``n*``: first index of the maximum IS metric.
- ``rank_method="average"``: average OOS rank, ``1 = worst``, ``N = best``.
- ``omega_denom="n_plus_1"``: ``omega = r / (N + 1)``, ``lambda = ln(omega / (1 - omega))`` is
  always finite.
- ``rule="lt"``: PBO = share of combinations with ``lambda < 0`` (Sec. 3.1 integral up to 0);
  ``rule="le"`` counts ``lambda <= 0``; ``rule="def22"`` applies Def. 2.2 literally
  (``r < N / 2``).
- ``degradation_mode="oos_on_is"``: OLS of OOS SR (response) on IS SR over the selected pairs.
- ``integrate_sd2=True``: exact integral second-order stochastic dominance.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, stats

from sharpecheck._validation import (
    FloatArray,
    as_float_1d,
    as_float_2d,
    corrected_mean,
    zero_variance,
)
from sharpecheck.checkpoint import UnitStore, _jsonable, config_hash, run_units
from sharpecheck.deflated import EULER_GAMMA, max_normal_moments

PboRule = Literal["lt", "le", "def22"]
RankMethod = Literal["average", "min"]
OmegaDenom = Literal["n_plus_1", "n"]
BlockPolicy = Literal["strict", "drop_leading", "uneven", "r_overlap"]
DegradationMode = Literal["oos_on_is", "is_on_oos_swapped"]
Ddof = Literal[0, 1]
EvtTrialsMode = Literal["n_minus_1", "n"]
NanPolicy = Literal["raise", "rank_best_oos", "nan_wins_is_best_oos", "skip_is_best_oos"]
ZeroVarPolicy = Literal["raise", "clamp_1e6", "zero_sr"]

#: Daily trading-year frequency from Bailey et al. (Nov 2014, Snippet 1): ``365.25 * 5 / 7``.
TRADING_DAYS_PER_YEAR: float = 365.25 * 5.0 / 7.0

_VALID_RULES = ("lt", "le", "def22")
_VALID_RANKS = ("average", "min")
_VALID_OMEGAS = ("n_plus_1", "n")
_VALID_BLOCK_POLICIES = ("strict", "drop_leading", "uneven", "r_overlap")
_VALID_DEGRADATION = ("oos_on_is", "is_on_oos_swapped")


@dataclass(frozen=True)
class CscvResult:
    """CSCV output. Arrays are indexed by combination (lexicographic order of IS blocks).

    ``sr_is`` and ``sr_oos`` are the IS winner's SRs, ``sr_oos_all`` (C x N) the OOS SRs of
    every column. ``degradation_slope`` and ``degradation_intercept`` are NaN when the
    regression predictor is constant across all combinations.
    """

    pbo: float
    n_overfit: int
    n_combinations: int
    rule: PboRule
    best_is: NDArray[np.int64]
    rank_oos: FloatArray
    logits: FloatArray
    sr_is: FloatArray
    sr_oos: FloatArray
    sr_oos_all: FloatArray
    prob_loss: float
    degradation_slope: float
    degradation_intercept: float
    rank_method: RankMethod = "average"
    omega_denom: OmegaDenom = "n_plus_1"
    block_policy: BlockPolicy = "strict"
    degradation_mode: DegradationMode = "oos_on_is"
    ddof: Ddof = 0
    loss_threshold: float = 0.0
    n_rows_input: int = 0
    n_rows_used: int = 0
    block_lengths: tuple[int, ...] = ()

    def summary_dict(self) -> dict[str, Any]:
        """Compact JSON-safe summary (without full per-combination arrays)."""
        sd = stochastic_dominance(self.sr_oos, self.sr_oos_all.ravel())
        return {
            "pbo": self.pbo,
            "n_overfit": self.n_overfit,
            "n_combinations": self.n_combinations,
            "prob_loss": self.prob_loss,
            "loss_threshold": self.loss_threshold,
            "degradation_slope": self.degradation_slope,
            "degradation_intercept": self.degradation_intercept,
            "first_order_dominance": sd.first_order,
            "second_order_dominance": sd.second_order,
            "sd2_min": float(sd.sd2.min()),
            "has_infinite_logit": bool(np.any(~np.isfinite(self.logits))),
            "rule": self.rule,
            "rank_method": self.rank_method,
            "omega_denom": self.omega_denom,
            "block_policy": self.block_policy,
            "degradation_mode": self.degradation_mode,
            "ddof": self.ddof,
            "n_rows_input": self.n_rows_input,
            "n_rows_used": self.n_rows_used,
            "block_lengths": list(self.block_lengths),
        }


def cscv_combinations(n_blocks: int) -> NDArray[np.bool_]:
    """Boolean (C, S) matrix: row c marks the IS blocks of combination c, lexicographic."""
    return _design(n_blocks)[0].copy()


_Halves = tuple[tuple[FloatArray, FloatArray], tuple[FloatArray, FloatArray]]


@lru_cache(maxsize=8)
def _design(
    n_blocks: int,
) -> tuple[NDArray[np.bool_], NDArray[np.intp], NDArray[np.intp], _Halves]:
    """Combination mask, block pairs (b < b') and, for the IS and the OOS half, the (C, S)
    block indicators and (C, S(S-1)/2) indicators of pairs inside the half. Read-only, cached:
    they depend on S only (C(16, 8) = 12,870 rows)."""
    if (
        isinstance(n_blocks, bool)
        or not isinstance(n_blocks, (int, np.integer))
        or n_blocks < 2
        or n_blocks % 2
    ):
        raise ValueError(f"n_blocks must be an even integer >= 2, got {n_blocks!r}")
    n_blocks = int(n_blocks)
    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    mask = np.zeros((len(combos), n_blocks), dtype=bool)
    for c, blocks in enumerate(combos):
        mask[c, list(blocks)] = True
    pairs = list(itertools.combinations(range(n_blocks), 2))
    first, second = (np.array(p, dtype=np.intp) for p in zip(*pairs, strict=True))
    halves = tuple(
        (sel.astype(np.float64), (sel[:, first] & sel[:, second]).astype(np.float64))
        for sel in (mask, ~mask)
    )
    for a in (mask, first, second, *halves[0], *halves[1]):
        a.flags.writeable = False
    return mask, first, second, (halves[0], halves[1])


def _check_rule(rule: str) -> None:
    if rule not in _VALID_RULES:
        raise ValueError(f"rule must be one of {_VALID_RULES}, got {rule!r}")


def _check_rank_method(rank_method: str) -> None:
    if rank_method not in _VALID_RANKS:
        raise ValueError(f"rank_method must be one of {_VALID_RANKS}, got {rank_method!r}")


def _check_omega_denom(omega_denom: str) -> None:
    if omega_denom not in _VALID_OMEGAS:
        raise ValueError(f"omega_denom must be one of {_VALID_OMEGAS}, got {omega_denom!r}")


def _check_block_policy(block_policy: str) -> None:
    if block_policy not in _VALID_BLOCK_POLICIES:
        raise ValueError(
            f"block_policy must be one of {_VALID_BLOCK_POLICIES}, got {block_policy!r}"
        )


def _check_degradation_mode(degradation_mode: str) -> None:
    if degradation_mode not in _VALID_DEGRADATION:
        raise ValueError(
            f"degradation_mode must be one of {_VALID_DEGRADATION}, got {degradation_mode!r}"
        )


def _check_ddof(ddof: int) -> None:
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof}")


def logit_rank(rank: ArrayLike, n: int, *, omega_denom: OmegaDenom = "n_plus_1") -> FloatArray:
    """``lambda = ln(omega / (1 - omega))`` for ranks in ``[1, n]``.

    With ``omega_denom="n_plus_1"`` (Alg. 2.3 steps f-g), ``omega = rank / (n + 1)`` so
    ``lambda`` is always finite. With ``omega_denom="n"`` (R ``pbo`` 1.3.5, ``R/pbo.R`` L84),
    ``omega = rank / n``, which produces ``+inf`` at ``rank == n``.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    _check_omega_denom(omega_denom)
    r = np.asarray(rank, dtype=np.float64)
    if not np.all(np.isfinite(r)) or np.any(r < 1) or np.any(r > n):
        raise ValueError(f"ranks must be finite and lie in [1, {n}]")
    if omega_denom == "n_plus_1":
        return np.asarray(np.log(r / (n + 1 - r)), dtype=np.float64)
    with np.errstate(divide="ignore"):
        ratio = r / (n - r)
        out = np.log(ratio)
    return np.asarray(out, dtype=np.float64)


def noise_pbo(
    n: int,
    rule: PboRule = "lt",
    *,
    omega_denom: OmegaDenom = "n_plus_1",
) -> Fraction:
    """Exact expected PBO on pure noise (independent rows, exchangeable columns, tie-free metric).

    Equals the single-split probability for every ``S`` and ``T``:

    - ``rule="lt", omega_denom="n_plus_1"`` (canonical): ``1/2`` (even), ``1/2 - 1/(2N)`` (odd).
    - ``rule="le", omega_denom="n_plus_1"`` (pypbo, fynance, sharpebench): ``1/2`` (even),
      ``1/2 + 1/(2N)`` (odd).
    - ``rule="le", omega_denom="n"`` (R ``pbo``): ``1/2`` (even), ``1/2 - 1/(2N)`` (odd).
    - ``rule="def22"`` (Bailey et al. Def. 2.2 literal, ``r < N / 2``): ``1/2 - 1/N`` (even),
      ``1/2 - 1/(2N)`` (odd).
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    _check_rule(rule)
    _check_omega_denom(omega_denom)
    if rule == "def22":
        count = sum(1 for r in range(1, n + 1) if 2 * r < n)
    elif omega_denom == "n_plus_1":
        if rule == "lt":
            count = sum(1 for r in range(1, n + 1) if 2 * r < n + 1)
        else:
            count = sum(1 for r in range(1, n + 1) if 2 * r <= n + 1)
    else:
        if rule == "lt":
            count = sum(1 for r in range(1, n + 1) if 2 * r < n)
        else:
            count = sum(1 for r in range(1, n + 1) if 2 * r <= n)
    return Fraction(count, n)


def _split_blocks(
    x: FloatArray,
    n_blocks: int,
    block_policy: BlockPolicy,
) -> tuple[list[FloatArray], int]:
    """Partition ``x`` into ``n_blocks`` blocks under ``block_policy``.

    Returns ``(blocks, n_rows_used)``. ``n_rows_used`` counts distinct input rows included in
    at least one block (strictly ``< T`` when ``drop_leading`` trims or ``r_overlap`` skips rows).
    """
    t = x.shape[0]
    if t < n_blocks:
        raise ValueError(f"T = {t} must be at least n_blocks = {n_blocks}")
    if block_policy == "strict":
        if t % n_blocks:
            raise ValueError(
                f"T = {t} is not divisible by n_blocks = {n_blocks}; trim or pad the sample "
                "explicitly (uneven blocks make IS and OOS halves unequal)"
            )
        nb = t // n_blocks
        return [x[i * nb : (i + 1) * nb] for i in range(n_blocks)], t
    if block_policy == "drop_leading":
        rem = t % n_blocks
        trimmed = x[rem:]
        nb = trimmed.shape[0] // n_blocks
        return [trimmed[i * nb : (i + 1) * nb] for i in range(n_blocks)], trimmed.shape[0]
    if block_policy == "uneven":
        parts = [np.asarray(b, dtype=np.float64) for b in np.array_split(x, n_blocks, axis=0)]
        return parts, t
    # r_overlap: R pbo 1.3.5 (cran/pbo @ 64b3545, R/pbo.R L43-44, L56-63):
    # sn <- t / s; block i in 1..s selects ((i - 1) * sn + 1):(i * sn) with R's floating-point
    # colon sequence truncated toward zero on matrix subsetting.
    sn = t / n_blocks
    blocks_r: list[FloatArray] = []
    seen: set[int] = set()
    for i in range(1, n_blocks + 1):
        start = (i - 1) * sn + 1.0
        end = i * sn
        idx: list[int] = []
        v = start
        while v <= end + 1e-12:
            row0 = int(math.floor(v)) - 1
            if 0 <= row0 < t:
                idx.append(row0)
                seen.add(row0)
            v += 1.0
        if not idx:
            raise ValueError(f"r_overlap produced an empty block for T = {t}, S = {n_blocks}")
        blocks_r.append(x[idx])
    return blocks_r, len(seen)


def _degradation_fit(
    sr_is: FloatArray,
    sr_oos: FloatArray,
    mode: DegradationMode,
) -> tuple[float, float]:
    """Compute ``(slope, intercept)`` under ``mode``.

    ``"oos_on_is"`` is canonical OLS of OOS SR (response) on IS SR (p. 14).
    ``"is_on_oos_swapped"`` reproduces R ``pbo`` 1.3.5 (``R/pbo.R`` L131-133), which runs
    ``lm(rn_pairs)`` (regressing IS on OOS) and stores the intercept in ``slope`` and the slope
    in ``intercept``.
    """
    if mode == "oos_on_is":
        if np.ptp(sr_is) > 0:
            dx = sr_is - sr_is.mean()
            slope = float(dx @ (sr_oos - sr_oos.mean()) / (dx @ dx))
            intercept = float(sr_oos.mean() - slope * sr_is.mean())
            return slope, intercept
        return math.nan, math.nan
    # R pbo: lm(IS ~ OOS), then slope = coef[0] (intercept), intercept = coef[1] (slope)
    if np.ptp(sr_oos) > 0:
        dy = sr_oos - sr_oos.mean()
        rev_slope = float(dy @ (sr_is - sr_is.mean()) / (dy @ dy))
        rev_intercept = float(sr_is.mean() - rev_slope * sr_oos.mean())
        return rev_intercept, rev_slope
    return math.nan, math.nan


def _classify_overfit(
    rank: FloatArray,
    logits: FloatArray,
    n: int,
    rule: PboRule,
) -> NDArray[np.bool_]:
    if rule == "lt":
        return np.asarray(logits < 0.0, dtype=bool)
    if rule == "le":
        return np.asarray(logits <= 0.0, dtype=bool)
    return np.asarray(rank < n / 2.0, dtype=bool)


def cscv(
    returns: ArrayLike,
    n_blocks: int = 16,
    rule: PboRule = "lt",
    *,
    ddof: Ddof = 0,
    loss_threshold: float = 0.0,
    rank_method: RankMethod = "average",
    omega_denom: OmegaDenom = "n_plus_1",
    block_policy: BlockPolicy = "strict",
    degradation_mode: DegradationMode = "oos_on_is",
) -> CscvResult:
    """PBO of selecting the best in-sample Sharpe ratio among the ``N`` columns of ``returns``.

    ``returns`` is ``T x N``. With canonical defaults (``rule="lt"``, ``ddof=0``,
    ``rank_method="average"``, ``omega_denom="n_plus_1"``, ``block_policy="strict"``,
    ``degradation_mode="oos_on_is"``), raises ``ValueError`` for NaN/inf, fewer than two columns,
    ``T % n_blocks != 0``, or any column with zero variance in any IS or OOS half.

    Non-default flags exist for convention comparisons and differential testing against published
    definitions and third-party PBO implementations (see ``docs/pbo-audit.md``).
    """
    _check_rule(rule)
    _check_ddof(ddof)
    _check_rank_method(rank_method)
    _check_omega_denom(omega_denom)
    _check_block_policy(block_policy)
    _check_degradation_mode(degradation_mode)
    if not math.isfinite(loss_threshold):
        raise ValueError(f"loss_threshold must be finite, got {loss_threshold}")

    x = as_float_2d(returns, "returns", min_rows=2)
    t, n = x.shape
    if n < 2:
        raise ValueError(f"returns needs at least 2 columns (strategies), got {n}")
    mask, first, second, (is_half, oos_half) = _design(n_blocks)
    blocks_list, n_rows_used = _split_blocks(x, n_blocks, block_policy)
    lengths = np.array([b.shape[0] for b in blocks_list], dtype=np.float64)
    block_lengths = tuple(int(v) for v in lengths)
    if np.min(is_half[0] @ lengths) <= ddof or np.min(oos_half[0] @ lengths) <= ddof:
        raise ValueError(
            f"CSCV half length must exceed ddof = {ddof}; got block lengths {block_lengths}"
        )

    # Exact non-negative block sufficient statistics for arbitrary block lengths L_b:
    # For half B with total length M = sum_{b in B} L_b:
    #   mean_B = (1/M) sum_b L_b m_b
    #   SS_B   = sum_b W_b + (1/M) sum_{b < b' in B} L_b L_{b'} (m_b - m_{b'})^2
    # Every term is non-negative, so a constant half gets variance O((eps * mean)^2) and is
    # caught cleanly by zero_variance().
    if len(set(block_lengths)) == 1:
        blk_arr = np.stack(blocks_list, axis=0)  # (S, L, N)
        means = corrected_mean(blk_arr, axis=1)  # (S, N)
        within = ((blk_arr - means[:, None, :]) ** 2).sum(axis=1)  # (S, N)
    else:
        means = np.vstack([corrected_mean(b, axis=0) for b in blocks_list])
        within = np.vstack(
            [((b - m) ** 2).sum(axis=0) for b, m in zip(blocks_list, means, strict=True)]
        )

    weighted_means = lengths[:, None] * means  # (S, N)
    pair_weights = (lengths[first] * lengths[second])[:, None]  # (S(S-1)/2, 1)
    pair_weighted_sq = pair_weights * (means[first] - means[second]) ** 2

    def sharpe(w: FloatArray, both: FloatArray) -> FloatArray:
        half_len = (w @ lengths)[:, None]  # (C, 1)
        mean = (w @ weighted_means) / half_len
        ss_total = w @ within + (both @ pair_weighted_sq) / half_len
        var = ss_total / (half_len - ddof)
        if np.any(zero_variance(var, mean)):
            raise ValueError("a column has zero variance in a CSCV half; its Sharpe is undefined")
        return np.asarray(mean / np.sqrt(var), dtype=np.float64)

    sr_is_all = sharpe(*is_half)
    sr_oos_all = sharpe(*oos_half)
    c = mask.shape[0]
    rows = np.arange(c)
    best = np.argmax(sr_is_all, axis=1).astype(np.int64)
    oos_best = sr_oos_all[rows, best]
    below = (sr_oos_all < oos_best[:, None]).sum(axis=1)
    if rank_method == "average":
        ties = (sr_oos_all == oos_best[:, None]).sum(axis=1) - 1
        rank = 1.0 + below + 0.5 * ties
    else:
        rank = 1.0 + below.astype(np.float64)
    logits = logit_rank(rank, n, omega_denom=omega_denom)
    overfit = _classify_overfit(rank, logits, n, rule)
    n_overfit = int(overfit.sum())
    sr_is = sr_is_all[rows, best]
    slope, intercept = _degradation_fit(sr_is, oos_best, degradation_mode)
    return CscvResult(
        pbo=n_overfit / c,
        n_overfit=n_overfit,
        n_combinations=c,
        rule=rule,
        best_is=best,
        rank_oos=rank,
        logits=logits,
        sr_is=sr_is,
        sr_oos=oos_best,
        sr_oos_all=sr_oos_all,
        prob_loss=float(np.mean(oos_best < loss_threshold)),
        degradation_slope=float(slope),
        degradation_intercept=float(intercept),
        rank_method=rank_method,
        omega_denom=omega_denom,
        block_policy=block_policy,
        degradation_mode=degradation_mode,
        ddof=ddof,
        loss_threshold=float(loss_threshold),
        n_rows_input=t,
        n_rows_used=n_rows_used,
        block_lengths=block_lengths,
    )


@dataclass(frozen=True)
class StochasticDominance:
    """Empirical stochastic dominance of ``selected`` over ``benchmark`` (p. 18).

    ``grid`` holds the pooled distinct values, ``cdf_*`` the empirical CDFs there and
    ``sd2[k]`` the integral of ``F_benchmark - F_selected`` from -inf to ``grid[k]`` when
    ``integrated_sd2=True`` (canonical), or the unintegrated CDF difference
    ``F_benchmark - F_selected`` when ``integrated_sd2=False`` (the convention of ``pypbo``
    and R ``pbo`` plots).
    """

    grid: FloatArray
    cdf_selected: FloatArray
    cdf_benchmark: FloatArray
    sd2: FloatArray
    first_order: bool
    second_order: bool
    integrated_sd2: bool = True


def stochastic_dominance(
    selected: ArrayLike,
    benchmark: ArrayLike,
    *,
    integrate_sd2: bool = True,
) -> StochasticDominance:
    """Does the OOS performance of the selected strategy dominate that of all strategies?

    First order: ``F_selected <= F_benchmark`` everywhere (compared exactly, as counts).
    Second order (``integrate_sd2=True``, default): ``SD2(x) = integral_{-inf}^{x} (F_benchmark -
    F_selected) dt >= 0`` everywhere; SD2 is an integral, not the CDF difference itself.
    Setting ``integrate_sd2=False`` reproduces the non-integrated CDF-difference "SD2" used by
    ``pypbo`` and R ``pbo``. Typical use:
    ``stochastic_dominance(res.sr_oos, res.sr_oos_all.ravel())``.
    """
    a = as_float_1d(selected, "selected", min_len=1)
    b = as_float_1d(benchmark, "benchmark", min_len=1)
    grid = np.unique(np.concatenate([a, b]))
    count_a = np.searchsorted(np.sort(a), grid, side="right")
    count_b = np.searchsorted(np.sort(b), grid, side="right")
    first = bool(np.all(count_a * b.size <= count_b * a.size))
    cdf_a = count_a / a.size
    cdf_b = count_b / b.size
    if integrate_sd2:
        sd2 = np.concatenate([[0.0], np.cumsum((cdf_b - cdf_a)[:-1] * np.diff(grid))])
        tol = 1e-12 * float(grid[-1] - grid[0])
        second = bool(sd2.min() >= -tol)
    else:
        sd2 = np.asarray(cdf_b - cdf_a, dtype=np.float64)
        second = bool(sd2.min() >= -1e-12)
    return StochasticDominance(
        grid=grid,
        cdf_selected=cdf_a,
        cdf_benchmark=cdf_b,
        sd2=sd2,
        first_order=first,
        second_order=second,
        integrated_sd2=integrate_sd2,
    )


# ---------------------------------------------------------------------------
# Bailey et al. (Nov 2014) generators, EVT oracle, and Figure 6 study
# ---------------------------------------------------------------------------


def paper_panel(
    rng: np.random.Generator,
    t: int,
    n: int,
    sr_case: float,
    *,
    freq: float = TRADING_DAYS_PER_YEAR,
) -> FloatArray:
    """Bailey et al. (Nov 2014, Sec. 6/7 & Snippet 1) full-sample constrained return panel.

    Draws ``T x N`` iid ``N(0, 1)``, rescales every column (ddof 0) to full-sample annualised SR
    exactly ``0`` with volatility ``1 / sqrt(freq)``, and shifts the last column to full-sample
    annualised SR exactly ``sr_case``. Because ``mean_OOS = -mean_IS`` for every SR=0 column,
    ``sr_case = 0`` gives PBO near ``1.0`` (not ``0.5``).
    """
    if t < 2 or n < 2:
        raise ValueError(f"t and n must be >= 2, got t={t}, n={n}")
    if not math.isfinite(sr_case):
        raise ValueError(f"sr_case must be finite, got {sr_case}")
    if freq <= 0 or not math.isfinite(freq):
        raise ValueError(f"freq must be finite and positive, got {freq}")
    x = rng.standard_normal((t, n))
    x = (x - x.mean(axis=0)) / x.std(axis=0) / math.sqrt(freq)
    x[:, -1] += sr_case / freq
    return np.asarray(x, dtype=np.float64)


def raw_noise_panel(rng: np.random.Generator, t: int, n: int) -> FloatArray:
    """Unconstrained iid ``N(0, 1)`` noise panel (exact expected PBO = :func:`noise_pbo`)."""
    if t < 2 or n < 2:
        raise ValueError(f"t and n must be >= 2, got t={t}, n={n}")
    return np.asarray(rng.standard_normal((t, n)), dtype=np.float64)


def prob_mc_single_split(returns: ArrayLike, *, ddof: Ddof = 0) -> bool:
    """Single chronological half-split overfit indicator (Nov 2014 Snippet 1).

    Splits at ``T // 2`` (first half IS, second half OOS) and returns
    ``sr_oos[n*] < median(sr_oos)``.
    """
    _check_ddof(ddof)
    x = as_float_2d(returns, "returns", min_rows=4)
    if x.shape[1] < 2:
        raise ValueError(f"returns needs at least 2 columns (strategies), got {x.shape[1]}")
    half = x.shape[0] // 2
    if half <= ddof:
        raise ValueError(f"half length {half} must exceed ddof = {ddof}")
    xin = x[:half]
    xout = x[half : 2 * half]
    mu_in = corrected_mean(xin, axis=0)
    var_in = np.sum((xin - mu_in) ** 2, axis=0) / (half - ddof)
    mu_out = corrected_mean(xout, axis=0)
    var_out = np.sum((xout - mu_out) ** 2, axis=0) / (half - ddof)
    if np.any(zero_variance(var_in, mu_in)) or np.any(zero_variance(var_out, mu_out)):
        raise ValueError("a column has zero variance in a split half; its Sharpe is undefined")
    sr_in = mu_in / np.sqrt(var_in)
    sr_out = mu_out / np.sqrt(var_out)
    best = int(np.argmax(sr_in))
    return bool(sr_out[best] < float(np.median(sr_out)))


def evt_pbo(
    sr: float,
    t: int,
    n: int,
    *,
    freq: float = TRADING_DAYS_PER_YEAR,
    n_trials_mode: EvtTrialsMode = "n_minus_1",
) -> float:
    """Extreme Value Theory PBO approximation (Bailey et al., Nov 2014, Eq. 7.2).

    Under the full-sample constrained generator (:func:`paper_panel`), the skilled strategy's
    annualised IS Sharpe ratio is approximately ``N(SR, sigma_c^2)`` with
    ``sigma_c^2 = (freq + SR^2 / 2) / T`` (the full-sample constraint halves the half-sample
    variance), its OOS SR is ``2 * SR - SR_IS``, and the maximum IS SR of the noise strategies is
    Gumbel-approximated by moment-matching ``max_normal_moments(m)`` with
    ``sigma_0 = sqrt(freq / T)``.

    ``n_trials_mode="n_minus_1"`` (default, ``m = N - 1``) reproduces every non-zero ``SR > 0``
    ``Prob_EVT`` entry in Figure 6 within ``0.0036``. ``n_trials_mode="n"`` reproduces the
    ``trials = N`` quirk in printed Snippet 2 (p. 31), which differs by up to ``0.019`` at
    ``N = 10``.
    """
    if t < 2 or n < 2:
        raise ValueError(f"t and n must be >= 2, got t={t}, n={n}")
    if freq <= 0 or not math.isfinite(freq):
        raise ValueError(f"freq must be finite and positive, got {freq}")
    if not math.isfinite(sr) or sr < 0:
        raise ValueError(f"sr must be finite and >= 0, got {sr}")
    if n_trials_mode not in ("n_minus_1", "n"):
        raise ValueError(f"n_trials_mode must be 'n_minus_1' or 'n', got {n_trials_mode!r}")

    sigma_c = math.sqrt((freq + 0.5 * sr * sr) / t)
    sigma_0 = math.sqrt(freq / t)
    m_trials = n - 1 if n_trials_mode == "n_minus_1" else n
    mean_max, var_max = max_normal_moments(m_trials)
    beta = sigma_0 * math.sqrt(var_max) * math.sqrt(6.0) / math.pi
    alpha = sigma_0 * mean_max - EULER_GAMMA * beta

    def gumbel_cdf(z: float) -> float:
        u = -(z - alpha) / beta
        if u > 700.0:
            return 0.0
        if u < -700.0:
            return 1.0
        return math.exp(-math.exp(u))

    def integrand(x: float) -> float:
        return float(stats.norm.pdf(x, sr, sigma_c)) * (1.0 - gumbel_cdf(max(0.0, x)))

    lo = sr - 12.0 * sigma_c
    hi = 2.0 * sr
    pts = [0.0] if lo < 0.0 < hi else None
    phi1 = float(integrate.quad(integrand, lo, hi, points=pts, limit=200)[0])
    phi2 = float(stats.norm.sf(sr / sigma_c))
    return min(1.0, max(0.0, phi1 + phi2))


@dataclass(frozen=True)
class Figure6Row:
    """One row of Bailey et al. (Nov 2014, p. 33) Figure 6, 'CSCV's accuracy'."""

    sr: int
    t: int
    n: int
    paper_mean_cscv: float
    paper_std_cscv: float
    paper_prob_mc: float
    paper_prob_evt: float


#: Complete 48-row transcription of Figure 6 (Bailey et al., Nov 2014, p. 33).
FIGURE6_TABLE: tuple[Figure6Row, ...] = (
    # SR_Case = 0 (all 12 rows report 1.000; only (0, 500, 10) has Std_CSCV = 0.001)
    Figure6Row(0, 500, 500, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 1000, 500, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 2500, 500, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 500, 100, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 1000, 100, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 2500, 100, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 500, 50, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 1000, 50, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 2500, 50, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 500, 10, 1.000, 0.001, 1.000, 1.000),
    Figure6Row(0, 1000, 10, 1.000, 0.000, 1.000, 1.000),
    Figure6Row(0, 2500, 10, 1.000, 0.000, 1.000, 1.000),
    # SR_Case = 1
    Figure6Row(1, 500, 500, 0.993, 0.007, 0.991, 0.994),
    Figure6Row(1, 1000, 500, 0.893, 0.032, 0.872, 0.870),
    Figure6Row(1, 2500, 500, 0.561, 0.022, 0.487, 0.476),
    Figure6Row(1, 500, 100, 0.929, 0.023, 0.924, 0.926),
    Figure6Row(1, 1000, 100, 0.755, 0.034, 0.743, 0.713),
    Figure6Row(1, 2500, 100, 0.371, 0.034, 0.296, 0.288),
    Figure6Row(1, 500, 50, 0.870, 0.031, 0.878, 0.859),
    Figure6Row(1, 1000, 50, 0.666, 0.035, 0.628, 0.626),
    Figure6Row(1, 2500, 50, 0.288, 0.047, 0.199, 0.220),
    Figure6Row(1, 500, 10, 0.618, 0.054, 0.650, 0.608),
    Figure6Row(1, 1000, 10, 0.399, 0.054, 0.354, 0.360),
    Figure6Row(1, 2500, 10, 0.123, 0.048, 0.093, 0.086),
    # SR_Case = 2
    Figure6Row(2, 500, 500, 0.679, 0.037, 0.614, 0.601),
    Figure6Row(2, 1000, 500, 0.301, 0.038, 0.213, 0.204),
    Figure6Row(2, 2500, 500, 0.011, 0.011, 0.000, 0.002),
    Figure6Row(2, 500, 100, 0.488, 0.035, 0.413, 0.405),
    Figure6Row(2, 1000, 100, 0.163, 0.045, 0.098, 0.099),
    Figure6Row(2, 2500, 100, 0.004, 0.006, 0.002, 0.001),
    Figure6Row(2, 500, 50, 0.393, 0.040, 0.300, 0.312),
    Figure6Row(2, 1000, 50, 0.113, 0.044, 0.068, 0.066),
    Figure6Row(2, 2500, 50, 0.002, 0.004, 0.000, 0.000),
    Figure6Row(2, 500, 10, 0.186, 0.054, 0.146, 0.137),
    Figure6Row(2, 1000, 10, 0.041, 0.027, 0.011, 0.023),
    Figure6Row(2, 2500, 10, 0.000, 0.001, 0.000, 0.000),
    # SR_Case = 3
    Figure6Row(3, 500, 500, 0.247, 0.043, 0.174, 0.148),
    Figure6Row(3, 1000, 500, 0.020, 0.017, 0.005, 0.005),
    Figure6Row(3, 2500, 500, 0.000, 0.000, 0.000, 0.000),
    Figure6Row(3, 500, 100, 0.124, 0.042, 0.075, 0.068),
    Figure6Row(3, 1000, 100, 0.007, 0.008, 0.001, 0.002),
    Figure6Row(3, 2500, 100, 0.000, 0.000, 0.000, 0.000),
    Figure6Row(3, 500, 50, 0.088, 0.037, 0.048, 0.045),
    Figure6Row(3, 1000, 50, 0.004, 0.006, 0.002, 0.001),
    Figure6Row(3, 2500, 50, 0.000, 0.000, 0.000, 0.000),
    Figure6Row(3, 500, 10, 0.028, 0.022, 0.010, 0.015),
    Figure6Row(3, 1000, 10, 0.001, 0.002, 0.000, 0.001),
    Figure6Row(3, 2500, 10, 0.000, 0.000, 0.000, 0.000),
)


@dataclass(frozen=True)
class Figure6CellResult:
    """Simulated and analytical reproduction of one Figure 6 row."""

    sr: int
    t: int
    n: int
    n_blocks: int
    reps: int
    our_mean_cscv: float
    our_std_cscv: float
    our_prob_mc: float
    our_mean_prob_loss: float
    our_evt_n_minus_1: float
    our_evt_n_snippet2: float
    paper_mean_cscv: float
    paper_std_cscv: float
    paper_prob_mc: float
    paper_prob_evt: float
    diff_cscv_vs_evt: float
    diff_cscv_vs_paper_cscv: float
    diff_evt_vs_paper_evt: float
    diff_mc_vs_paper_mc: float
    z_cscv_vs_paper_cscv: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sr": self.sr,
            "t": self.t,
            "n": self.n,
            "n_blocks": self.n_blocks,
            "reps": self.reps,
            "our_mean_cscv": self.our_mean_cscv,
            "our_std_cscv": self.our_std_cscv,
            "our_prob_mc": self.our_prob_mc,
            "our_mean_prob_loss": self.our_mean_prob_loss,
            "our_evt_n_minus_1": self.our_evt_n_minus_1,
            "our_evt_n_snippet2": self.our_evt_n_snippet2,
            "paper_mean_cscv": self.paper_mean_cscv,
            "paper_std_cscv": self.paper_std_cscv,
            "paper_prob_mc": self.paper_prob_mc,
            "paper_prob_evt": self.paper_prob_evt,
            "diff_cscv_vs_evt": self.diff_cscv_vs_evt,
            "diff_cscv_vs_paper_cscv": self.diff_cscv_vs_paper_cscv,
            "diff_evt_vs_paper_evt": self.diff_evt_vs_paper_evt,
            "diff_mc_vs_paper_mc": self.diff_mc_vs_paper_mc,
            "z_cscv_vs_paper_cscv": self.z_cscv_vs_paper_cscv,
        }


@dataclass(frozen=True)
class Figure6StudyResult:
    """Aggregate result of the Figure 6 reproduction study."""

    reps: int
    n_blocks: int
    seed: int
    rows: tuple[Figure6CellResult, ...]

    def summary_dict(self) -> dict[str, Any]:
        sr_pos = [r for r in self.rows if r.sr > 0]
        evt_errs = [abs(r.diff_evt_vs_paper_evt) for r in sr_pos]
        cscv_vs_evt = [abs(r.diff_cscv_vs_evt) for r in sr_pos]
        cscv_vs_paper = [r.diff_cscv_vs_paper_cscv for r in sr_pos]
        mc_vs_evt = [abs(r.our_prob_mc - r.our_evt_n_minus_1) for r in sr_pos]
        loss_vs_pbo = [abs(r.our_mean_prob_loss - r.our_mean_cscv) for r in self.rows]
        worst_paper = min(sr_pos, key=lambda r: r.diff_cscv_vs_paper_cscv) if sr_pos else None
        largest_excess: dict[str, Any] | None = (
            {
                "sr": worst_paper.sr,
                "t": worst_paper.t,
                "n": worst_paper.n,
                "our_mean_cscv": worst_paper.our_mean_cscv,
                "paper_mean_cscv": worst_paper.paper_mean_cscv,
                "paper_prob_evt": worst_paper.paper_prob_evt,
                "paper_minus_ours": worst_paper.paper_mean_cscv - worst_paper.our_mean_cscv,
                "z_score": worst_paper.z_cscv_vs_paper_cscv,
            }
            if worst_paper is not None
            else None
        )
        return {
            "reps": self.reps,
            "n_blocks": self.n_blocks,
            "seed": self.seed,
            "n_rows": len(self.rows),
            "sr0_min_mean_cscv": min(
                (r.our_mean_cscv for r in self.rows if r.sr == 0), default=1.0
            ),
            "max_abs_evt_vs_paper_evt_sr_pos": max(evt_errs, default=0.0),
            "mae_our_cscv_vs_evt_sr_pos": float(np.mean(cscv_vs_evt)) if cscv_vs_evt else 0.0,
            "max_abs_our_cscv_vs_evt_sr_pos": max(cscv_vs_evt, default=0.0),
            "mae_our_mc_vs_evt_sr_pos": float(np.mean(mc_vs_evt)) if mc_vs_evt else 0.0,
            "max_abs_prob_loss_vs_pbo": max(loss_vs_pbo, default=0.0),
            "mean_our_cscv_minus_paper_cscv_sr_pos": (
                float(np.mean(cscv_vs_paper)) if cscv_vs_paper else 0.0
            ),
            "largest_paper_cscv_excess": largest_excess,
        }


def _cell_seed(base_seed: int, sr: int, t: int, n: int) -> int:
    h = hashlib.sha256(f"pbo-fig6:{base_seed}:{sr}:{t}:{n}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def _run_figure6_cell_unit(payload: Mapping[str, Any]) -> dict[str, object]:
    """Module-level picklable worker for one Figure 6 cell."""
    sr = int(payload["sr"])
    t = int(payload["t"])
    n = int(payload["n"])
    n_blocks = int(payload["n_blocks"])
    reps = int(payload["reps"])
    seed = int(payload["seed"])
    rng = np.random.default_rng(seed)

    pbos = np.empty(reps, dtype=np.float64)
    losses = np.empty(reps, dtype=np.float64)
    mc_hits = 0
    for i in range(reps):
        panel = paper_panel(rng, t, n, float(sr))
        res = cscv(panel, n_blocks=n_blocks, rule="lt")
        pbos[i] = res.pbo
        losses[i] = res.prob_loss
        if prob_mc_single_split(panel, ddof=0):
            mc_hits += 1

    mean_cscv = float(pbos.mean())
    std_cscv = float(pbos.std(ddof=0))
    prob_mc = mc_hits / reps
    mean_loss = float(losses.mean())
    evt_nm1 = evt_pbo(float(sr), t, n, n_trials_mode="n_minus_1")
    evt_n = evt_pbo(float(sr), t, n, n_trials_mode="n")
    return {
        "sr": sr,
        "t": t,
        "n": n,
        "n_blocks": n_blocks,
        "reps": reps,
        "our_mean_cscv": mean_cscv,
        "our_std_cscv": std_cscv,
        "our_prob_mc": prob_mc,
        "our_mean_prob_loss": mean_loss,
        "our_evt_n_minus_1": evt_nm1,
        "our_evt_n_snippet2": evt_n,
    }


def run_figure6_study(
    *,
    reps: int = 200,
    n_blocks: int = 10,
    seed: int = 12345,
    rows: Sequence[Figure6Row] | None = None,
    workers: int = 1,
    run_dir: Path | None = None,
    force_new: bool = False,
) -> Figure6StudyResult:
    """Reproduce Bailey et al. (Nov 2014, p. 33) Figure 6 across all (or selected) rows.

    When ``run_dir`` is provided, each cell is persisted atomically through
    :class:`sharpecheck.checkpoint.UnitStore` so long runs resume cleanly.
    """
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    if (
        isinstance(n_blocks, bool)
        or not isinstance(n_blocks, (int, np.integer))
        or n_blocks < 2
        or n_blocks % 2
    ):
        raise ValueError(f"n_blocks must be an even integer >= 2, got {n_blocks!r}")
    n_blocks = int(n_blocks)
    target_rows = tuple(FIGURE6_TABLE if rows is None else rows)
    units: list[tuple[str, dict[str, Any]]] = []
    for row in target_rows:
        uid = f"sr{row.sr}_T{row.t}_N{row.n}"
        units.append(
            (
                uid,
                {
                    "sr": row.sr,
                    "t": row.t,
                    "n": row.n,
                    "n_blocks": n_blocks,
                    "reps": reps,
                    "seed": _cell_seed(seed, row.sr, row.t, row.n),
                },
            )
        )

    raw_results: dict[str, dict[str, Any]] = {}
    if run_dir is not None:
        cfg_h = config_hash(
            {
                "study": "figure6",
                "reps": reps,
                "n_blocks": n_blocks,
                "seed": seed,
                "cells": [uid for uid, _ in units],
            }
        )
        store = UnitStore(run_dir, cfg_h, force_new=force_new)
        run_units(store, units, _run_figure6_cell_unit, workers=workers)
        for uid, _ in units:
            raw_results[uid] = store.read(uid)
    else:
        for uid, payload in units:
            raw_results[uid] = dict(_run_figure6_cell_unit(payload))

    out_rows: list[Figure6CellResult] = []
    for row, (uid, _) in zip(target_rows, units, strict=True):
        d = raw_results[uid]
        mean_cscv = float(d["our_mean_cscv"])
        std_cscv = float(d["our_std_cscv"])
        prob_mc = float(d["our_prob_mc"])
        mean_loss = float(d["our_mean_prob_loss"])
        evt_nm1 = float(d["our_evt_n_minus_1"])
        evt_n = float(d["our_evt_n_snippet2"])
        se = std_cscv / math.sqrt(reps) if std_cscv > 0 else 0.0
        z_diff = (mean_cscv - row.paper_mean_cscv) / se if se > 0 else 0.0
        out_rows.append(
            Figure6CellResult(
                sr=row.sr,
                t=row.t,
                n=row.n,
                n_blocks=n_blocks,
                reps=reps,
                our_mean_cscv=mean_cscv,
                our_std_cscv=std_cscv,
                our_prob_mc=prob_mc,
                our_mean_prob_loss=mean_loss,
                our_evt_n_minus_1=evt_nm1,
                our_evt_n_snippet2=evt_n,
                paper_mean_cscv=row.paper_mean_cscv,
                paper_std_cscv=row.paper_std_cscv,
                paper_prob_mc=row.paper_prob_mc,
                paper_prob_evt=row.paper_prob_evt,
                diff_cscv_vs_evt=mean_cscv - evt_nm1,
                diff_cscv_vs_paper_cscv=mean_cscv - row.paper_mean_cscv,
                diff_evt_vs_paper_evt=evt_nm1 - row.paper_prob_evt,
                diff_mc_vs_paper_mc=prob_mc - row.paper_prob_mc,
                z_cscv_vs_paper_cscv=z_diff,
            )
        )
    return Figure6StudyResult(reps=reps, n_blocks=n_blocks, seed=seed, rows=tuple(out_rows))


# ---------------------------------------------------------------------------
# Pinned-SHA specification profiles and differential convention audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PboProfile:
    """Specification profile of a PBO/CSCV implementation audited from source text.

    Every third-party profile carries ``execution_mode="spec_model"`` and its pinned commit SHA:
    no external package is installed or executed.
    """

    name: str
    source_repo: str
    pinned_sha: str
    source_file: str
    execution_mode: Literal["reference", "spec_model"]
    rule: PboRule
    rank_method: RankMethod
    omega_denom: OmegaDenom
    block_policy: BlockPolicy
    degradation_mode: DegradationMode
    ddof: Ddof
    integrate_sd2: bool
    nan_policy: NanPolicy
    zero_var_policy: ZeroVarPolicy
    notes: str


#: Reference and pinned-SHA third-party implementation profiles (audited from text, not run live).
PBO_PROFILES: dict[str, PboProfile] = {
    "canonical": PboProfile(
        name="canonical",
        source_repo="h-a-forster/sharpecheck",
        pinned_sha="local",
        source_file="src/sharpecheck/pbo.py",
        execution_mode="reference",
        rule="lt",
        rank_method="average",
        omega_denom="n_plus_1",
        block_policy="strict",
        degradation_mode="oos_on_is",
        ddof=0,
        integrate_sd2=True,
        nan_policy="raise",
        zero_var_policy="raise",
        notes="Bailey et al. (2017) Alg. 2.3 + Sec. 3.1 (lambda < 0, exact splits, loud refusals).",
    ),
    "pypbo": PboProfile(
        name="pypbo",
        source_repo="esvhd/pypbo",
        pinned_sha="4d723f0",
        source_file="pypbo/pbo.py",
        execution_mode="spec_model",
        rule="le",
        rank_method="average",
        omega_denom="n_plus_1",
        block_policy="drop_leading",
        degradation_mode="oos_on_is",
        ddof=1,
        integrate_sd2=False,
        nan_policy="rank_best_oos",
        zero_var_policy="raise",
        notes=(
            "Drops first T mod S rows (L141-144); lambda <= 0 (L250); "
            "non-integrated SD2 (L263-278)."
        ),
    ),
    "fynance": PboProfile(
        name="fynance",
        source_repo="ArthurBernard/Fynance",
        pinned_sha="1ae9d03",
        source_file="fynance/research/overfit.py",
        execution_mode="spec_model",
        rule="le",
        rank_method="average",
        omega_denom="n_plus_1",
        block_policy="uneven",
        degradation_mode="oos_on_is",
        ddof=1,
        integrate_sd2=True,
        nan_policy="nan_wins_is_best_oos",
        zero_var_policy="clamp_1e6",
        notes=(
            "np.array_split (L300); lambda <= 0 (L331); NaN wins IS/best OOS (L315); "
            "std=0 -> +/-1e6 (L116-137)."
        ),
    ),
    "sharpebench": PboProfile(
        name="sharpebench",
        source_repo="general-liquidity/sharpebench",
        pinned_sha="7b199c5",
        source_file="crates/sharpebench-edge/src/pbo.rs",
        execution_mode="spec_model",
        rule="le",
        rank_method="min",
        omega_denom="n_plus_1",
        block_policy="uneven",
        degradation_mode="oos_on_is",
        ddof=1,
        integrate_sd2=True,
        nan_policy="raise",
        zero_var_policy="zero_sr",
        notes=(
            "Min-rank on ties (L153-156); uneven leading blocks (L191-202); "
            "lambda <= 0 (L159); std=0 -> SR 0."
        ),
    ),
    "r_pbo": PboProfile(
        name="r_pbo",
        source_repo="cran/pbo",
        pinned_sha="64b3545",
        source_file="R/pbo.R",
        execution_mode="spec_model",
        rule="le",
        rank_method="average",
        omega_denom="n",
        block_policy="r_overlap",
        degradation_mode="is_on_oos_swapped",
        ddof=0,
        integrate_sd2=False,
        nan_policy="skip_is_best_oos",
        zero_var_policy="raise",
        notes=(
            "omega = r/N -> +inf at r=N (L84); non-int t/s (L43-44); "
            "reversed+swapped lm (L131-133); non-integrated SD2."
        ),
    ),
    "def22": PboProfile(
        name="def22",
        source_repo="Bailey et al. (2017) Def. 2.2",
        pinned_sha="paper-p10",
        source_file="Def. 2.2 (p. 10)",
        execution_mode="spec_model",
        rule="def22",
        rank_method="average",
        omega_denom="n_plus_1",
        block_policy="strict",
        degradation_mode="oos_on_is",
        ddof=0,
        integrate_sd2=True,
        nan_policy="raise",
        zero_var_policy="raise",
        notes="Literal Def. 2.2 threshold r < N / 2: gives 1/2 - 1/N on noise for even N.",
    ),
}


@dataclass(frozen=True)
class ProfileRunResult:
    """Outcome of running one :class:`PboProfile` on a return matrix."""

    profile: str
    execution_mode: Literal["reference", "spec_model"]
    pinned_sha: str
    status: Literal["ok", "error"]
    error: str | None
    pbo: float
    prob_loss: float
    degradation_slope: float
    degradation_intercept: float
    sd2_holds: bool | None
    has_infinite_logit: bool
    n_rows_input: int
    n_rows_used: int
    n_combinations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "execution_mode": self.execution_mode,
            "pinned_sha": self.pinned_sha,
            "status": self.status,
            "error": self.error,
            "pbo": self.pbo,
            "prob_loss": self.prob_loss,
            "degradation_slope": self.degradation_slope,
            "degradation_intercept": self.degradation_intercept,
            "sd2_holds": self.sd2_holds,
            "has_infinite_logit": self.has_infinite_logit,
            "n_rows_input": self.n_rows_input,
            "n_rows_used": self.n_rows_used,
            "n_combinations": self.n_combinations,
        }


def _sharpe_with_edge_policies(
    half_data: FloatArray,
    *,
    ddof: Ddof,
    zero_var_policy: ZeroVarPolicy,
) -> FloatArray:
    """Direct per-column Sharpe on a joined half, honoring spec-model NaN/zero-var policies."""
    mean = np.mean(half_data, axis=0)
    std = np.std(half_data, axis=0, ddof=ddof)
    out = np.empty(half_data.shape[1], dtype=np.float64)
    for j in range(half_data.shape[1]):
        m = float(mean[j])
        s = float(std[j])
        if math.isnan(m) or math.isnan(s):
            out[j] = math.nan
            continue
        if bool(zero_variance(s * s, m)):
            if zero_var_policy == "raise":
                raise ValueError(
                    "a column has zero variance in a CSCV half; its Sharpe is undefined"
                )
            if zero_var_policy == "clamp_1e6":
                out[j] = 1e6 if m > 0 else (-1e6 if m < 0 else 0.0)
            else:  # zero_sr
                out[j] = 0.0
        else:
            out[j] = m / s
    return out


def _run_edge_spec_cscv(
    x: FloatArray,
    n_blocks: int,
    profile: PboProfile,
) -> CscvResult:
    """Direct-loop spec emulator for panels with NaN or zero-variance columns."""
    t, n = x.shape
    if n < 2:
        raise ValueError(f"returns needs at least 2 columns (strategies), got {n}")
    if np.isinf(x).any():
        raise ValueError("returns contains infinite values")
    mask, _, _, (is_half, oos_half) = _design(n_blocks)
    blocks, n_rows_used = _split_blocks(x, n_blocks, profile.block_policy)
    lengths = np.array([b.shape[0] for b in blocks], dtype=np.float64)
    block_lengths = tuple(int(v) for v in lengths)
    if (
        np.min(is_half[0] @ lengths) <= profile.ddof
        or np.min(oos_half[0] @ lengths) <= profile.ddof
    ):
        raise ValueError(
            f"CSCV half length must exceed ddof = {profile.ddof}; got block lengths {block_lengths}"
        )
    c = mask.shape[0]

    sr_is_all = np.empty((c, n), dtype=np.float64)
    sr_oos_all = np.empty((c, n), dtype=np.float64)
    for idx in range(c):
        is_idx = [b for b in range(n_blocks) if bool(mask[idx, b])]
        oos_idx = [b for b in range(n_blocks) if not bool(mask[idx, b])]
        xin = np.vstack([blocks[b] for b in is_idx])
        xout = np.vstack([blocks[b] for b in oos_idx])
        sr_is_all[idx] = _sharpe_with_edge_policies(
            xin, ddof=profile.ddof, zero_var_policy=profile.zero_var_policy
        )
        sr_oos_all[idx] = _sharpe_with_edge_policies(
            xout, ddof=profile.ddof, zero_var_policy=profile.zero_var_policy
        )

    best = np.empty(c, dtype=np.int64)
    rank = np.empty(c, dtype=np.float64)
    oos_best = np.empty(c, dtype=np.float64)
    sr_is = np.empty(c, dtype=np.float64)

    for idx in range(c):
        row_is = sr_is_all[idx]
        row_oos = sr_oos_all[idx]
        if profile.nan_policy == "nan_wins_is_best_oos":
            # NumPy argmax returns the index of the first NaN (fynance L315).
            k = int(np.argmax(row_is))
        elif profile.nan_policy == "skip_is_best_oos":
            # R which.max skips NA (R/pbo.R L79).
            finite_idx = np.flatnonzero(~np.isnan(row_is))
            if finite_idx.size == 0:
                raise ValueError("all columns are NaN in IS half")
            k = int(finite_idx[int(np.argmax(row_is[finite_idx]))])
        else:
            # rank_best_oos (pypbo): np.argmax picks first NaN if present in IS; otherwise max
            k = int(np.argmax(row_is))
        best[idx] = k
        sr_is[idx] = row_is[k]
        oos_best[idx] = row_oos[k]

        # Rank in OOS: NaN ranked last (= best, rank N) under scipy/R/fynance rules
        if math.isnan(oos_best[idx]):
            nan_count = int(np.isnan(row_oos).sum())
            non_nan = n - nan_count
            if profile.rank_method == "average":
                rank[idx] = non_nan + 0.5 * (nan_count + 1)
            else:
                rank[idx] = float(non_nan + 1)
        else:
            finite_oos = row_oos[~np.isnan(row_oos)]
            below = int(np.sum(finite_oos < oos_best[idx]))
            ties = int(np.sum(finite_oos == oos_best[idx])) - 1
            if profile.rank_method == "average":
                rank[idx] = 1.0 + below + 0.5 * ties
            else:
                rank[idx] = 1.0 + below

    logits = logit_rank(rank, n, omega_denom=profile.omega_denom)
    overfit = _classify_overfit(rank, logits, n, profile.rule)
    n_overfit = int(overfit.sum())
    finite_pair = np.isfinite(sr_is) & np.isfinite(oos_best)
    if int(finite_pair.sum()) >= 2:
        slope, intercept = _degradation_fit(
            sr_is[finite_pair], oos_best[finite_pair], profile.degradation_mode
        )
    else:
        slope, intercept = math.nan, math.nan
    return CscvResult(
        pbo=n_overfit / c,
        n_overfit=n_overfit,
        n_combinations=c,
        rule=profile.rule,
        best_is=best,
        rank_oos=rank,
        logits=logits,
        sr_is=sr_is,
        sr_oos=oos_best,
        sr_oos_all=sr_oos_all,
        prob_loss=float(np.mean(oos_best < 0.0)),
        degradation_slope=slope,
        degradation_intercept=intercept,
        rank_method=profile.rank_method,
        omega_denom=profile.omega_denom,
        block_policy=profile.block_policy,
        degradation_mode=profile.degradation_mode,
        ddof=profile.ddof,
        loss_threshold=0.0,
        n_rows_input=t,
        n_rows_used=n_rows_used,
        block_lengths=block_lengths,
    )


def run_profile(
    returns: ArrayLike,
    profile_name: str,
    *,
    n_blocks: int = 16,
) -> ProfileRunResult:
    """Evaluate a named :data:`PBO_PROFILES` specification on ``returns``."""
    if profile_name not in PBO_PROFILES:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {sorted(PBO_PROFILES)}")
    prof = PBO_PROFILES[profile_name]
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"returns must be 2-D, got shape {arr.shape}")
    t = int(arr.shape[0])
    has_nan = bool(np.isnan(arr).any())

    try:
        if has_nan and prof.nan_policy != "raise":
            res = _run_edge_spec_cscv(arr, n_blocks, prof)
        elif prof.zero_var_policy != "raise":
            try:
                res = cscv(
                    arr,
                    n_blocks=n_blocks,
                    rule=prof.rule,
                    ddof=prof.ddof,
                    rank_method=prof.rank_method,
                    omega_denom=prof.omega_denom,
                    block_policy=prof.block_policy,
                    degradation_mode=prof.degradation_mode,
                )
            except ValueError as exc:
                if "zero variance" in str(exc):
                    res = _run_edge_spec_cscv(arr, n_blocks, prof)
                else:
                    raise
        else:
            res = cscv(
                arr,
                n_blocks=n_blocks,
                rule=prof.rule,
                ddof=prof.ddof,
                rank_method=prof.rank_method,
                omega_denom=prof.omega_denom,
                block_policy=prof.block_policy,
                degradation_mode=prof.degradation_mode,
            )
    except ValueError as exc:
        return ProfileRunResult(
            profile=prof.name,
            execution_mode=prof.execution_mode,
            pinned_sha=prof.pinned_sha,
            status="error",
            error=str(exc),
            pbo=math.nan,
            prob_loss=math.nan,
            degradation_slope=math.nan,
            degradation_intercept=math.nan,
            sd2_holds=None,
            has_infinite_logit=False,
            n_rows_input=t,
            n_rows_used=0,
            n_combinations=0,
        )

    finite_oos = res.sr_oos[np.isfinite(res.sr_oos)]
    finite_all = res.sr_oos_all[np.isfinite(res.sr_oos_all)]
    if finite_oos.size > 0 and finite_all.size > 0:
        sd = stochastic_dominance(finite_oos, finite_all, integrate_sd2=prof.integrate_sd2)
        sd2_holds: bool | None = sd.second_order
    else:
        sd2_holds = None

    return ProfileRunResult(
        profile=prof.name,
        execution_mode=prof.execution_mode,
        pinned_sha=prof.pinned_sha,
        status="ok",
        error=None,
        pbo=res.pbo,
        prob_loss=res.prob_loss,
        degradation_slope=res.degradation_slope,
        degradation_intercept=res.degradation_intercept,
        sd2_holds=sd2_holds,
        has_infinite_logit=bool(np.any(~np.isfinite(res.logits))),
        n_rows_input=res.n_rows_input,
        n_rows_used=res.n_rows_used,
        n_combinations=res.n_combinations,
    )


def audit_pbo_panel(
    returns: ArrayLike,
    *,
    n_blocks: int = 16,
    profiles: Sequence[str] | None = None,
) -> dict[str, ProfileRunResult]:
    """Run multiple :data:`PBO_PROFILES` on the same return matrix to expose divergences."""
    names = tuple(PBO_PROFILES.keys()) if profiles is None else tuple(profiles)
    return {name: run_profile(returns, name, n_blocks=n_blocks) for name in names}


@dataclass(frozen=True)
class DifferentialScenarioResult:
    """Results of all audited profiles on one diagnostic scenario."""

    scenario: str
    description: str
    n_blocks: int
    n_rows: int
    n_cols: int
    profiles: dict[str, ProfileRunResult]

    def to_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for res in self.profiles.values():
            rows.append(
                {
                    "scenario": self.scenario,
                    "description": self.description,
                    "n_blocks": self.n_blocks,
                    "n_rows": self.n_rows,
                    "n_cols": self.n_cols,
                    **res.to_dict(),
                }
            )
        return rows


def _exact_sr_block(values: FloatArray) -> FloatArray:
    """Two-row block with per-column mean ``values`` and ddof-0 std ``1`` (SR = values)."""
    return np.vstack([values + 1.0, values - 1.0])


def run_differential_audit(
    *,
    seed: int = 12345,
    profiles: Sequence[str] | None = None,
) -> list[DifferentialScenarioResult]:
    """Run the 7 targeted divergence-reproducing scenarios across all pinned-SHA profiles."""
    rng = np.random.default_rng(seed)
    names = tuple(PBO_PROFILES.keys()) if profiles is None else tuple(profiles)
    scenarios: list[tuple[str, str, FloatArray, int]] = []

    # 1. Even-N iid noise (catches Def 2.2 r < N/2 shift)
    scenarios.append(
        (
            "even_n_noise",
            "Raw iid N(0,1) noise, T=1008, N=10, S=16 (exposes Def 2.2 r < N/2)",
            raw_noise_panel(rng, 1008, 10),
            16,
        )
    )

    # 2. Odd-N exact median rank r = (N+1)/2 (exposes lt vs le and omega = r/N)
    odd_panel = np.vstack(
        [
            _exact_sr_block(np.array([0.1, 0.2, 0.3, 0.4, 0.9])),
            _exact_sr_block(np.array([0.5, 0.1, 0.9, 0.7, 0.6])),
        ]
    )
    scenarios.append(
        (
            "odd_n_median_rank",
            "Deterministic N=5, S=2 with OOS rank = 3 (lambda = 0; exposes lt vs le and r/N)",
            odd_panel,
            2,
        )
    )

    # 3. OOS all-tied (exposes sharpebench min-rank inflation -> PBO 1.0)
    tie_panel = np.vstack(
        [
            _exact_sr_block(np.array([0.25, 0.5, 0.75, 1.0])),
            _exact_sr_block(np.full(4, 0.5)),
        ]
    )
    scenarios.append(
        (
            "oos_all_tied",
            "Deterministic N=4, S=2 with all OOS SRs tied at 0.5 (exposes sharpebench min-rank)",
            tie_panel,
            2,
        )
    )

    # 4. Non-divisible T % S != 0 (T=1000, S=16 -> remainder 8)
    scenarios.append(
        (
            "non_divisible_t_mod_s",
            "Non-divisible T=1000, N=10, S=16 (strict vs drop_leading vs uneven vs r_overlap)",
            raw_noise_panel(rng, 1000, 10),
            16,
        )
    )

    # 5. All-NaN column (exposes fynance/pypbo NaN-wins PBO=0 and r_pbo silent NA skip)
    nan_panel = raw_noise_panel(rng, 100, 5)
    nan_panel[:, 2] = math.nan
    scenarios.append(
        (
            "nan_column",
            "All-NaN col 2, T=100, N=5, S=10 (exposes NaN-wins PBO=0 and r_pbo silent skip)",
            nan_panel,
            10,
        )
    )

    # 6. Constant positive column (exposes fynance +/-1e6 and sharpebench SR=0)
    const_panel = raw_noise_panel(rng, 100, 5)
    const_panel[:, 1] = 0.01
    scenarios.append(
        (
            "constant_positive_col",
            "Constant +0.01 col 1, T=100, N=5, S=10 (exposes fynance +1e6 and sharpebench 0.0)",
            const_panel,
            10,
        )
    )

    # 7. Paper SR=0 generator (exposes R pbo reversed/swapped degradation regression & lambda=+inf)
    sr0_panel = paper_panel(rng, 1000, 50, 0.0)
    scenarios.append(
        (
            "paper_sr0_degradation",
            "Paper SR=0 panel, T=1000, N=50, S=10 (exposes R swapped lm & lambda=+inf)",
            sr0_panel,
            10,
        )
    )

    out: list[DifferentialScenarioResult] = []
    for name, desc, panel, nb in scenarios:
        res = audit_pbo_panel(panel, n_blocks=nb, profiles=names)
        out.append(
            DifferentialScenarioResult(
                scenario=name,
                description=desc,
                n_blocks=nb,
                n_rows=panel.shape[0],
                n_cols=panel.shape[1],
                profiles=res,
            )
        )
    return out


def audit_ken_french_pbo(
    data_dir: Path,
    *,
    datasets: Sequence[str] = ("ff25", "ind10"),
    section: str = "value-weighted",
    n_blocks: int = 16,
    profiles: Sequence[str] | None = None,
) -> list[DifferentialScenarioResult]:
    """Run the multi-profile PBO audit on cached Ken French excess-return panels.

    Reads only local cached zips in ``data_dir/raw/`` via :mod:`sharpecheck.data` (no network
    calls). Evaluates both the full unaligned sample (e.g. ``T = 1204``, where ``1204 % 16 = 4``
    exposes block-policy divergences) and the leading-trimmed divisible sample (``T = 1200``),
    so every profile can be compared on identical rows as well.
    """
    from sharpecheck.data import excess_returns, load_monthly

    factors = load_monthly("ff3", data_dir)
    out: list[DifferentialScenarioResult] = []
    names = tuple(PBO_PROFILES.keys()) if profiles is None else tuple(profiles)
    for ds in datasets:
        ports = load_monthly(ds, data_dir, section=section)
        ex = excess_returns(ports, factors).dropna()
        arr = ex.to_numpy(dtype=np.float64)
        t, n = arr.shape
        # Full sample (naturally tests T % S != 0 when T is not divisible by n_blocks)
        out.append(
            DifferentialScenarioResult(
                scenario=f"ken_french_{ds}_full",
                description=(
                    f"Ken French {ds} ({section}) excess returns, full T={t}, N={n}, S={n_blocks}"
                ),
                n_blocks=n_blocks,
                n_rows=t,
                n_cols=n,
                profiles=audit_pbo_panel(arr, n_blocks=n_blocks, profiles=names),
            )
        )
        # Trimmed to multiple of n_blocks (explicitly dropping oldest rem rows)
        rem = t % n_blocks
        if rem:
            arr_trim = arr[rem:]
            out.append(
                DifferentialScenarioResult(
                    scenario=f"ken_french_{ds}_trimmed",
                    description=(
                        f"Ken French {ds} ({section}) excess returns, explicit trimmed "
                        f"T={arr_trim.shape[0]}, N={n}, S={n_blocks}"
                    ),
                    n_blocks=n_blocks,
                    n_rows=arr_trim.shape[0],
                    n_cols=n,
                    profiles=audit_pbo_panel(arr_trim, n_blocks=n_blocks, profiles=names),
                )
            )
    return out


# ---------------------------------------------------------------------------
# Artifact writers and publication-grade 300 DPI audit figure
# ---------------------------------------------------------------------------


def write_pbo_audit(
    out_dir: Path,
    *,
    figure6: Figure6StudyResult | None = None,
    differential: Sequence[DifferentialScenarioResult] | None = None,
    extra_summary: Mapping[str, Any] | None = None,
) -> Path:
    """Write derived PBO audit CSV/JSON artifacts into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "external_packages_executed_live": False,
        "external_audit_basis": (
            "pinned-SHA source-text specification models (no unvetted installs)"
        ),
        "profiles": {
            name: {
                "source_repo": p.source_repo,
                "pinned_sha": p.pinned_sha,
                "source_file": p.source_file,
                "execution_mode": p.execution_mode,
                "rule": p.rule,
                "rank_method": p.rank_method,
                "omega_denom": p.omega_denom,
                "block_policy": p.block_policy,
                "degradation_mode": p.degradation_mode,
                "ddof": p.ddof,
                "integrate_sd2": p.integrate_sd2,
                "nan_policy": p.nan_policy,
                "zero_var_policy": p.zero_var_policy,
            }
            for name, p in PBO_PROFILES.items()
        },
    }

    if figure6 is not None:
        fig6_rows = [r.to_dict() for r in figure6.rows]
        if fig6_rows:
            fig6_csv = out_dir / "figure6_reproduction.csv"
            with fig6_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(fig6_rows[0].keys()))
                writer.writeheader()
                writer.writerows(fig6_rows)
        summary["figure6"] = figure6.summary_dict()

    if differential is not None:
        diff_rows: list[dict[str, Any]] = []
        for sc in differential:
            diff_rows.extend(sc.to_rows())
        if diff_rows:
            diff_csv = out_dir / "differential_audit.csv"
            with diff_csv.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(diff_rows[0].keys()))
                writer.writeheader()
                writer.writerows(diff_rows)
        summary["differential_scenarios"] = [
            {
                "scenario": sc.scenario,
                "n_blocks": sc.n_blocks,
                "n_rows": sc.n_rows,
                "n_cols": sc.n_cols,
                "statuses": {k: v.status for k, v in sc.profiles.items()},
                "pbos": {k: (v.pbo if v.status == "ok" else None) for k, v in sc.profiles.items()},
            }
            for sc in differential
        ]

    if extra_summary is not None:
        summary.update(extra_summary)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(_jsonable(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return out_dir


def plot_pbo_audit(
    figure6: Figure6StudyResult,
    path: Path,
    *,
    noise_seed: int = 12345,
    dpi: int = 300,
) -> bool:
    """Render a 3-panel 300 DPI PBO/CSCV audit figure (requires ``matplotlib``).

    Panel A: Bailey et al. Figure 6 reproduction — canonical CSCV vs EVT vs published
    ``Mean_CSCV``, highlighting the +0.06 to +0.10 systematic upward gap in the paper's table.
    Panel B: Noise-law convention bias for odd/even ``N`` (``lambda < 0`` vs ``lambda <= 0`` vs
    Def. 2.2 ``r < N/2``) and raw iid noise (~0.5) vs full-sample re-centred noise (~1.0).
    Panel C: Single-panel PBO distribution comparing raw iid noise (~0.5, wide finite-S spread)
    against full-sample SR=0 re-centred noise (~1.0) across 120 panels (``T=400, N=20, S=10``).
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - optional dependency
        return False

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    c_bg = "#fafaf7"
    c_ink = "#1f2421"
    c_muted = "#5c6360"
    c_blue = "#0072b2"
    c_vermilion = "#d55e00"
    c_teal = "#009e73"
    c_purple = "#cc79a7"

    fig = plt.figure(figsize=(14.2, 4.9), facecolor=c_bg)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.0, 1.0], wspace=0.28, top=0.80, bottom=0.15)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axes:
        ax.set_facecolor(c_bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#c8c8c0")
        ax.spines["bottom"].set_color("#c8c8c0")
        ax.grid(True, color="#e6e6e0", linewidth=0.65, zorder=0)

    # --- Panel A: Figure 6 CSCV vs EVT vs paper Mean_CSCV ---
    ax_a = axes[0]
    sr_pos = [r for r in figure6.rows if r.sr > 0]
    evt_vals = np.array([r.our_evt_n_minus_1 for r in sr_pos])
    our_vals = np.array([r.our_mean_cscv for r in sr_pos])
    pap_vals = np.array([r.paper_mean_cscv for r in sr_pos])

    ax_a.plot([0, 1], [0, 1], linestyle="--", color="#888880", linewidth=1.0, zorder=1)
    for x0, y_our, y_pap in zip(evt_vals, our_vals, pap_vals, strict=True):
        if abs(y_pap - y_our) > 0.03:
            ax_a.plot([x0, x0], [y_our, y_pap], color="#e3b8a0", linewidth=1.1, zorder=2)
    ax_a.scatter(
        evt_vals,
        pap_vals,
        s=34,
        marker="^",
        color=c_vermilion,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
        label="Paper Fig. 6 Mean_CSCV",
    )
    ax_a.scatter(
        evt_vals,
        our_vals,
        s=34,
        marker="o",
        color=c_blue,
        alpha=0.90,
        edgecolors="white",
        linewidths=0.4,
        zorder=5,
        label=f"Canonical CSCV (S={figure6.n_blocks}, K={figure6.reps})",
    )
    if sr_pos:
        worst = max(sr_pos, key=lambda r: r.paper_mean_cscv - r.our_mean_cscv)
        ax_a.annotate(
            f"({worst.sr},{worst.t},{worst.n}): +{worst.paper_mean_cscv - worst.our_mean_cscv:.3f}",
            xy=(worst.our_evt_n_minus_1, worst.paper_mean_cscv),
            xytext=(0.03, 0.56),
            fontsize=7.7,
            color=c_ink,
            arrowprops={"arrowstyle": "->", "color": c_muted, "lw": 0.9},
        )
    ax_a.set_xlim(-0.02, 1.03)
    ax_a.set_ylim(-0.02, 1.03)
    ax_a.set_xlabel("Analytical Eq. 7.2 Prob_EVT (N - 1)", fontsize=8.8, color=c_ink)
    ax_a.set_ylabel("Mean CSCV PBO", fontsize=8.8, color=c_ink)
    ax_a.set_title(
        "A. Figure 6: Canonical CSCV vs Paper Mean_CSCV",
        fontsize=9.8,
        fontweight="bold",
        color=c_ink,
        loc="left",
        pad=8,
    )
    ax_a.legend(loc="lower right", frameon=True, facecolor=c_bg, edgecolor="#dcdcd6", fontsize=7.6)

    # --- Panel B: Exact pure-noise expectation across conventions (N = 3..25) ---
    ax_b = axes[1]
    ns = list(range(3, 26))
    y_lt = [float(noise_pbo(n, "lt", omega_denom="n_plus_1")) for n in ns]
    y_le = [float(noise_pbo(n, "le", omega_denom="n_plus_1")) for n in ns]
    y_def22 = [float(noise_pbo(n, "def22")) for n in ns]

    ax_b.axhline(0.5, color="#888880", linestyle=":", linewidth=0.9, zorder=1)
    ax_b.plot(
        ns,
        y_le,
        "-s",
        ms=3.5,
        color=c_vermilion,
        lw=1.3,
        label=r"$\lambda \leq 0$ (pypbo/fynance/sb)",
    )
    ax_b.plot(
        ns,
        y_lt,
        "-o",
        ms=3.5,
        color=c_blue,
        lw=1.4,
        label=r"$\lambda < 0$ (canonical & R pbo)",
    )
    ax_b.plot(ns, y_def22, "--^", ms=3.4, color=c_purple, lw=1.2, label=r"Def. 2.2 ($r < N/2$)")
    ax_b.set_xlim(2.5, 25.5)
    ax_b.set_ylim(0.22, 0.72)
    ax_b.set_xlabel("Number of candidate strategies (N)", fontsize=8.8, color=c_ink)
    ax_b.set_ylabel("Exact E[PBO] on pure iid noise", fontsize=8.8, color=c_ink)
    ax_b.set_title(
        "B. Pure-Noise Convention Bias (Odd vs Even N)",
        fontsize=9.8,
        fontweight="bold",
        color=c_ink,
        loc="left",
        pad=8,
    )
    ax_b.legend(loc="upper right", frameon=True, facecolor=c_bg, edgecolor="#dcdcd6", fontsize=7.5)

    # --- Panel C: Raw noise vs paper re-centred noise (distribution & finite-S spread) ---
    ax_c = axes[2]
    rng = np.random.default_rng(noise_seed)
    raw_vals = np.array([cscv(raw_noise_panel(rng, 400, 20), n_blocks=10).pbo for _ in range(120)])
    cen_vals = np.array([cscv(paper_panel(rng, 400, 20, 0.0), n_blocks=10).pbo for _ in range(120)])
    bins = [float(b) for b in np.linspace(0.0, 1.0, 21)]
    ax_c.hist(
        raw_vals,
        bins=bins,
        alpha=0.72,
        color=c_teal,
        edgecolor="white",
        label=f"Raw iid noise (mean {raw_vals.mean():.2f}, sd {raw_vals.std():.2f})",
    )
    ax_c.hist(
        cen_vals,
        bins=bins,
        alpha=0.82,
        color=c_vermilion,
        edgecolor="white",
        label=f"Full-sample SR=0 (mean {cen_vals.mean():.3f})",
    )
    ax_c.axvline(0.5, color=c_ink, linestyle="--", linewidth=1.0, zorder=5)
    ax_c.set_xlim(-0.02, 1.04)
    ax_c.set_xlabel("Single-panel CSCV PBO (T=400, N=20, S=10)", fontsize=8.8, color=c_ink)
    ax_c.set_ylabel("Count across 120 panels", fontsize=8.8, color=c_ink)
    ax_c.set_title(
        "C. Raw Noise (~0.5) vs Re-Centred Noise (~1.0)",
        fontsize=9.8,
        fontweight="bold",
        color=c_ink,
        loc="left",
        pad=8,
    )
    ax_c.legend(loc="upper left", frameon=True, facecolor=c_bg, edgecolor="#dcdcd6", fontsize=7.5)

    fig.suptitle(
        "CSCV Probability of Backtest Overfitting: Figure 6 Verification & Convention Audit",
        fontsize=12.6,
        fontweight="bold",
        color=c_ink,
        y=0.955,
    )
    fig.text(
        0.5,
        0.89,
        "Bailey et al. (Nov 2014 / 2017) targets vs pinned-SHA implementation conventions",
        ha="center",
        va="center",
        fontsize=9.0,
        color=c_muted,
    )
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=c_bg)
    plt.close(fig)
    return True


__all__ = [
    "FIGURE6_TABLE",
    "PBO_PROFILES",
    "TRADING_DAYS_PER_YEAR",
    "BlockPolicy",
    "CscvResult",
    "Ddof",
    "DegradationMode",
    "DifferentialScenarioResult",
    "EvtTrialsMode",
    "Figure6CellResult",
    "Figure6Row",
    "Figure6StudyResult",
    "NanPolicy",
    "OmegaDenom",
    "PboProfile",
    "PboRule",
    "ProfileRunResult",
    "RankMethod",
    "StochasticDominance",
    "ZeroVarPolicy",
    "audit_ken_french_pbo",
    "audit_pbo_panel",
    "cscv",
    "cscv_combinations",
    "evt_pbo",
    "logit_rank",
    "noise_pbo",
    "paper_panel",
    "plot_pbo_audit",
    "prob_mc_single_split",
    "raw_noise_panel",
    "run_differential_audit",
    "run_figure6_study",
    "run_profile",
    "stochastic_dominance",
    "write_pbo_audit",
]
