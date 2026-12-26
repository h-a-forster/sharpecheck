"""Exact rational portfolio ledger, performance metrics, and convention-divergence audit.

Every rational quantity (cash, positions, fees, turnover, wealth curve, cumulative return,
arithmetic mean, sample variance, max drawdown, Omega ratio) is computed exactly in
``fractions.Fraction``. Irrational quantities (volatility, Sharpe ratio, Sortino ratio,
geometric mean, CAGR, Calmar ratio, log-return metrics) are computed with mathematically
certified closed rational enclosures ``[lo, hi]`` using integer square roots and outward-
rounded dyadic interval arithmetic, with certified IEEE-754 ``float64`` and arbitrary-
precision ``Decimal`` bounds.

Conventions match ``docs/DESIGN.md`` section 3 unless overridden:
- Inputs are per-period returns in decimals (pass ``Fraction``, ``Decimal``, ``int``, or
  decimal ``str`` for exact decimal fidelity; ``float`` converts via its exact IEEE-754
  value unless ``from_decimal_str=True``).
- ``ddof = 0`` by default (population-moment convention), with ``ddof = 1`` supported.
- Statistically undefined metrics (e.g. zero volatility, zero downside deviation, zero
  drawdown) return an undefined :class:`Enclosure` (``is_defined is False``, ``to_float()``
  is ``nan``, and ``reason`` states why). Invalid inputs raise ``ValueError``.
"""

from __future__ import annotations

import calendar
import csv
import datetime as dt
import io
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from sharpecheck.data import DATASETS, MISSING, SECTION_MARKERS, _csv_text, read_manifest

RationalLike = Fraction | int | Decimal | str | float
Ddof = Literal[0, 1]
CagrBasis = Literal["periods", "calendar_days"]
SharpeMode = Literal["excess", "annualized_rf", "cagr_rf"]
SortinoMode = Literal["full", "negative_only", "negative_only_centered"]

DEFAULT_BITS: int = 192


# ---------------------------------------------------------------------------
# Exact rational conversion and certified dyadic interval arithmetic
# ---------------------------------------------------------------------------


def to_fraction(value: RationalLike, *, from_decimal_str: bool = False) -> Fraction:
    """Coerce a numeric or string value to an exact :class:`fractions.Fraction`.

    Parameters
    ----------
    value:
        ``Fraction``, ``int``, ``Decimal``, decimal/rational ``str``, or finite ``float``.
        Booleans are rejected.
    from_decimal_str:
        When ``value`` is a ``float``, use ``Fraction(str(value))`` instead of the exact
        IEEE-754 binary rational ``Fraction(value)``.
    """
    if isinstance(value, bool):
        raise TypeError("boolean values are not valid rational inputs")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"non-finite Decimal value: {value!r}")
        return Fraction(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("empty string is not a valid rational value")
        try:
            return Fraction(text)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"invalid rational string: {value!r}") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float value: {value!r}")
        return Fraction(str(value)) if from_decimal_str else Fraction(value)
    raise TypeError(f"unsupported rational input type: {type(value).__name__}")


def _dyadic_from_fraction(q: Fraction, bits: int) -> tuple[int, int]:
    """Outward-rounded dyadic enclosure ``[lo / 2^bits, hi / 2^bits]`` for ``q``."""
    num = q.numerator << bits
    den = q.denominator
    lo = num // den
    hi = -((-num) // den)
    return lo, hi


def _dyadic_add(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return a[0] + b[0], a[1] + b[1]


def _dyadic_sub(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    return a[0] - b[1], a[1] - b[0]


def _dyadic_mul(a: tuple[int, int], b: tuple[int, int], bits: int) -> tuple[int, int]:
    p0 = a[0] * b[0]
    p1 = a[0] * b[1]
    p2 = a[1] * b[0]
    p3 = a[1] * b[1]
    lo = min(p0, p1, p2, p3) >> bits
    hi = -((-max(p0, p1, p2, p3)) >> bits)
    return lo, hi


def _dyadic_div_pos_int(a: tuple[int, int], d: int) -> tuple[int, int]:
    return a[0] // d, -((-a[1]) // d)


def _dyadic_div(a: tuple[int, int], b: tuple[int, int], bits: int) -> tuple[int, int]:
    if b[0] <= 0 <= b[1]:
        raise ZeroDivisionError("interval division by interval containing zero")
    floors: list[int] = []
    ceils: list[int] = []
    for x in a:
        for y in b:
            num = x << bits
            if y > 0:
                floors.append(num // y)
                ceils.append(-((-num) // y))
            else:
                floors.append((-num) // (-y))
                ceils.append(-(num // (-y)))
    return min(floors), max(ceils)


def _dyadic_sqrt(a: tuple[int, int], bits: int) -> tuple[int, int]:
    if a[0] < 0:
        raise ValueError("dyadic sqrt requires non-negative lower bound")
    lo = math.isqrt(a[0] << bits)
    hi_arg = a[1] << bits
    hi_root = math.isqrt(hi_arg)
    hi = hi_root if hi_root * hi_root == hi_arg else hi_root + 1
    return lo, hi


def _dyadic_round(a: tuple[int, int], from_bits: int, to_bits: int) -> tuple[int, int]:
    shift = from_bits - to_bits
    if shift == 0:
        return a
    if shift > 0:
        return a[0] >> shift, -((-a[1]) >> shift)
    up = -shift
    return a[0] << up, a[1] << up


def _dyadic_atanh_rational(t: Fraction, wbits: int) -> tuple[int, int]:
    """Certified enclosure of ``2 * atanh(t) = ln((1+t)/(1-t))`` for ``|t| <= 1/5``."""
    if t == 0:
        return 0, 0
    t_iv = _dyadic_from_fraction(t, wbits)
    t2_iv = _dyadic_from_fraction(t * t, wbits)
    # 2 * sum_{j=0}^{K-1} t^{2j+1} / (2j+1)
    total = (0, 0)
    power = t_iv
    j = 0
    while True:
        term = _dyadic_div_pos_int(power, 2 * j + 1)
        total = _dyadic_add(total, term)
        j += 1
        power = _dyadic_mul(power, t2_iv, wbits)
        # Remainder bound: |sum_{m>=j} t^{2m+1}/(2m+1)| <= |power| / ((2j+1) * (1 - t^2))
        # Since |t| <= 1/5, 1/(1 - t^2) <= 25/24 < 2.
        mag = max(abs(power[0]), abs(power[1]))
        rem_bound = (2 * mag) // (2 * j + 1) + 1
        if mag == 0 or rem_bound <= 1:
            # Final conservative remainder bound on 2 * sum: multiply by 2 below.
            rem = (25 * mag) // (24 * (2 * j + 1)) + 1
            total = (total[0], total[1] + rem) if t > 0 else (total[0] - rem, total[1])
            break
    return total[0] << 1, total[1] << 1


@lru_cache(maxsize=16)
def _dyadic_ln2(bits: int) -> tuple[int, int]:
    """Certified enclosure of ``ln(2) = ln(4/3) + ln(3/2)`` at ``bits`` precision."""
    wbits = bits + 32
    a = _dyadic_atanh_rational(Fraction(1, 7), wbits)  # ln(4/3)
    b = _dyadic_atanh_rational(Fraction(1, 5), wbits)  # ln(3/2)
    return _dyadic_round(_dyadic_add(a, b), wbits, bits)


def _dyadic_ln(q: Fraction, bits: int) -> tuple[int, int]:
    """Certified enclosure of ``ln(q)`` for rational ``q > 0``."""
    if q <= 0:
        raise ValueError(f"ln requires positive argument, got {q}")
    if q == 1:
        return 0, 0
    k = q.numerator.bit_length() - q.denominator.bit_length()
    u = q / Fraction(1 << k) if k >= 0 else q * Fraction(1 << (-k))
    # Guarantee u in [3/4, 3/2] so |(u - 1)/(u + 1)| <= 1/5.
    while u > Fraction(3, 2):
        u = u / 2
        k += 1
    while u < Fraction(3, 4):
        u = u * 2
        k -= 1
    t = (u - 1) / (u + 1)
    extra = 48 + max(0, abs(k).bit_length() + 4)
    wbits = bits + extra
    ln_u = _dyadic_atanh_rational(t, wbits)
    if k != 0:
        ln2_lo, ln2_hi = _dyadic_ln2(wbits)
        shift_iv = (k * ln2_lo, k * ln2_hi) if k > 0 else (k * ln2_hi, k * ln2_lo)
        ln_u = _dyadic_add(ln_u, shift_iv)
    return _dyadic_round(ln_u, wbits, bits)


def _dyadic_exp(x: tuple[int, int], bits: int) -> tuple[int, int]:
    """Certified enclosure of ``exp([x_lo / 2^bits, x_hi / 2^bits])``."""
    # Choose halving count s so |x / 2^s| <= 2^-8.
    max_abs = max(abs(x[0]), abs(x[1]))
    if max_abs == 0:
        one = 1 << bits
        return one, one
    # max_abs / 2^bits <= 2^(max_abs.bit_length() - bits)
    int_bits = max(0, max_abs.bit_length() - bits)
    s = int_bits + 9
    wbits = bits + 2 * s + 48
    # Lift x to wbits and halve by s (net shift = wbits - bits - s).
    net = wbits - bits - s
    if net >= 0:
        z = (x[0] << net, x[1] << net)
    else:
        rshift = -net
        z = (x[0] >> rshift, -((-x[1]) >> rshift))
    # Now |z| / 2^wbits <= 2^-8 < 1/2.
    # Taylor series: sum_{j=0}^{K-1} z^j / j!
    one_w = 1 << wbits
    total = (one_w, one_w)
    term = (one_w, one_w)
    j = 1
    while True:
        term = _dyadic_div_pos_int(_dyadic_mul(term, z, wbits), j)
        total = _dyadic_add(total, term)
        mag = max(abs(term[0]), abs(term[1]))
        if mag <= 1:
            # Remainder bound: for |z| <= 1/2, |sum_{m > j} z^m / m!| <= 2 * |z|^{j+1}/(j+1)!
            # <= |term| * 2 * (1/2) / (j+1) <= mag.
            rem = mag + 2
            total = (max(0, total[0] - rem), total[1] + rem)
            break
        j += 1
    # Square s times (monotone on [0, inf)).
    cur_lo, cur_hi = max(0, total[0]), total[1]
    for _ in range(s):
        cur_lo = (cur_lo * cur_lo) >> wbits
        cur_hi = -((-(cur_hi * cur_hi)) >> wbits)
    return _dyadic_round((cur_lo, cur_hi), wbits, bits)


def _safe_float(q: Fraction) -> float:
    try:
        return float(q)
    except OverflowError:
        return math.inf if q > 0 else -math.inf


def _float_floor(q: Fraction) -> float:
    try:
        f = float(q)
    except OverflowError:
        return sys.float_info.max if q > 0 else -math.inf
    if math.isfinite(f) and Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def _float_ceil(q: Fraction) -> float:
    try:
        f = float(q)
    except OverflowError:
        return math.inf if q > 0 else -sys.float_info.max
    if math.isfinite(f) and Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


def _decimal_floor(q: Fraction, digits: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = digits
        ctx.rounding = ROUND_FLOOR
        return Decimal(q.numerator) / Decimal(q.denominator)


def _decimal_ceil(q: Fraction, digits: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = digits
        ctx.rounding = ROUND_CEILING
        return Decimal(q.numerator) / Decimal(q.denominator)


@dataclass(frozen=True)
class Enclosure:
    """Mathematically certified closed rational enclosure ``[lo, hi]`` for a real quantity.

    When the true value is itself rational, ``exact`` holds that ``Fraction`` and
    ``lo == hi == exact``. When a quantity is statistically undefined (e.g. Sharpe ratio
    with zero variance), ``lo`` and ``hi`` are ``None``, ``is_defined`` is ``False``,
    ``to_float()`` returns ``nan``, and ``reason`` states why.
    """

    lo: Fraction | None
    hi: Fraction | None
    exact: Fraction | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.lo is None or self.hi is None:
            if self.lo is not None or self.hi is not None or self.exact is not None:
                raise ValueError("undefined Enclosure must have lo=hi=exact=None")
            if not self.reason:
                raise ValueError("undefined Enclosure must specify a reason")
            return
        if self.lo > self.hi:
            raise ValueError(f"invalid Enclosure bounds: lo={self.lo} > hi={self.hi}")
        if self.reason is not None:
            raise ValueError("defined Enclosure cannot carry an undefined reason")
        if self.exact is not None and not (self.lo == self.exact == self.hi):
            raise ValueError("exact Enclosure must satisfy lo == exact == hi")

    @classmethod
    def from_exact(cls, value: RationalLike) -> Enclosure:
        q = to_fraction(value)
        return cls(lo=q, hi=q, exact=q)

    @classmethod
    def undefined(cls, reason: str) -> Enclosure:
        return cls(lo=None, hi=None, exact=None, reason=reason)

    @property
    def is_defined(self) -> bool:
        return self.lo is not None and self.hi is not None

    @property
    def is_exact(self) -> bool:
        return self.exact is not None

    @property
    def width(self) -> Fraction | None:
        if self.lo is None or self.hi is None:
            return None
        return self.hi - self.lo

    @property
    def midpoint(self) -> Fraction | None:
        if self.lo is None or self.hi is None:
            return None
        if self.exact is not None:
            return self.exact
        return (self.lo + self.hi) / 2

    def to_float(self) -> float:
        """Midpoint (or exact value) as ``float``, or ``nan`` if undefined."""
        if self.lo is None or self.hi is None:
            return math.nan
        if self.exact is not None:
            return _safe_float(self.exact)
        return _safe_float((self.lo + self.hi) / 2)

    def to_float_bounds(self) -> tuple[float, float]:
        """Certified IEEE-754 float64 bounds ``(f_lo, f_hi)`` with ``f_lo <= lo <= hi <= f_hi``."""
        if self.lo is None or self.hi is None:
            return (math.nan, math.nan)
        return (_float_floor(self.lo), _float_ceil(self.hi))

    def to_decimal_bounds(self, digits: int = 50) -> tuple[Decimal, Decimal]:
        """Certified ``Decimal`` bounds ``(d_lo, d_hi)`` at ``digits`` significant figures."""
        if digits < 1:
            raise ValueError(f"digits must be >= 1, got {digits}")
        if self.lo is None or self.hi is None:
            nan = Decimal("NaN")
            return (nan, nan)
        return (_decimal_floor(self.lo, digits), _decimal_ceil(self.hi, digits))

    def contains(self, value: RationalLike) -> bool:
        """True if ``value`` lies in ``[lo, hi]`` (False when undefined or non-finite)."""
        if self.lo is None or self.hi is None:
            return False
        try:
            q = to_fraction(value)
        except ValueError:
            return False
        return self.lo <= q <= self.hi

    def neg(self) -> Enclosure:
        if self.lo is None or self.hi is None:
            return self
        if self.exact is not None:
            return Enclosure.from_exact(-self.exact)
        return Enclosure(lo=-self.hi, hi=-self.lo)

    def add(self, other: Enclosure | RationalLike) -> Enclosure:
        rhs = other if isinstance(other, Enclosure) else Enclosure.from_exact(other)
        if not self.is_defined:
            return self
        if not rhs.is_defined:
            return rhs
        assert self.lo is not None and self.hi is not None
        assert rhs.lo is not None and rhs.hi is not None
        if self.exact is not None and rhs.exact is not None:
            return Enclosure.from_exact(self.exact + rhs.exact)
        return Enclosure(lo=self.lo + rhs.lo, hi=self.hi + rhs.hi)

    def sub(self, other: Enclosure | RationalLike) -> Enclosure:
        rhs = other if isinstance(other, Enclosure) else Enclosure.from_exact(other)
        return self.add(rhs.neg())

    def mul(self, other: Enclosure | RationalLike) -> Enclosure:
        rhs = other if isinstance(other, Enclosure) else Enclosure.from_exact(other)
        if not self.is_defined:
            return self
        if not rhs.is_defined:
            return rhs
        assert self.lo is not None and self.hi is not None
        assert rhs.lo is not None and rhs.hi is not None
        if self.exact is not None and rhs.exact is not None:
            return Enclosure.from_exact(self.exact * rhs.exact)
        prods = (self.lo * rhs.lo, self.lo * rhs.hi, self.hi * rhs.lo, self.hi * rhs.hi)
        return Enclosure(lo=min(prods), hi=max(prods))

    def div(
        self, other: Enclosure | RationalLike, *, reason_zero: str = "division_by_zero"
    ) -> Enclosure:
        rhs = other if isinstance(other, Enclosure) else Enclosure.from_exact(other)
        if not self.is_defined:
            return self
        if not rhs.is_defined:
            return rhs
        assert self.lo is not None and self.hi is not None
        assert rhs.lo is not None and rhs.hi is not None
        if rhs.lo <= 0 <= rhs.hi:
            return Enclosure.undefined(reason_zero)
        if self.exact is not None and rhs.exact is not None:
            return Enclosure.from_exact(self.exact / rhs.exact)
        quots = (self.lo / rhs.lo, self.lo / rhs.hi, self.hi / rhs.lo, self.hi / rhs.hi)
        return Enclosure(lo=min(quots), hi=max(quots))

    def abs(self) -> Enclosure:
        if self.lo is None or self.hi is None:
            return self
        if self.exact is not None:
            return Enclosure.from_exact(abs(self.exact))
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return Enclosure(lo=-self.hi, hi=-self.lo)
        return Enclosure(lo=Fraction(0), hi=max(-self.lo, self.hi))

    def to_dict(self, digits: int = 20) -> dict[str, Any]:
        if not self.is_defined:
            return {
                "defined": False,
                "value": None,
                "float_lo": None,
                "float_hi": None,
                "decimal_lo": None,
                "decimal_hi": None,
                "exact": None,
                "width": None,
                "reason": self.reason,
            }
        f_lo, f_hi = self.to_float_bounds()
        d_lo, d_hi = self.to_decimal_bounds(digits)
        w = self.width
        return {
            "defined": True,
            "value": self.to_float(),
            "float_lo": f_lo,
            "float_hi": f_hi,
            "decimal_lo": str(d_lo),
            "decimal_hi": str(d_hi),
            "exact": f"{self.exact.numerator}/{self.exact.denominator}"
            if self.exact is not None
            else None,
            "width": _safe_float(w) if w is not None else None,
            "reason": None,
        }


def sqrt_enclosure(value: RationalLike, *, bits: int = DEFAULT_BITS) -> Enclosure:
    """Certified enclosure of ``sqrt(q)`` via exact integer square root.

    Returns an exact :class:`Enclosure` whenever ``q`` is a rational square.
    """
    if bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits}")
    q = to_fraction(value)
    if q < 0:
        raise ValueError(f"sqrt requires non-negative input, got {q}")
    if q == 0:
        return Enclosure.from_exact(Fraction(0))
    p, d = q.numerator, q.denominator
    sp, sd = math.isqrt(p), math.isqrt(d)
    if sp * sp == p and sd * sd == d:
        return Enclosure.from_exact(Fraction(sp, sd))
    scale = 1 << bits
    scaled_num = p << (2 * bits)
    n_floor, rem = divmod(scaled_num, d)
    k = math.isqrt(n_floor)
    if rem == 0 and k * k == n_floor:
        return Enclosure.from_exact(Fraction(k, scale))
    return Enclosure(lo=Fraction(k, scale), hi=Fraction(k + 1, scale))


def ln_enclosure(value: RationalLike, *, bits: int = DEFAULT_BITS) -> Enclosure:
    """Certified enclosure of ``ln(q)`` for rational ``q > 0``."""
    if bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits}")
    q = to_fraction(value)
    if q <= 0:
        raise ValueError(f"ln requires positive input, got {q}")
    if q == 1:
        return Enclosure.from_exact(Fraction(0))
    lo_i, hi_i = _dyadic_ln(q, bits)
    scale = 1 << bits
    return Enclosure(lo=Fraction(lo_i, scale), hi=Fraction(hi_i, scale))


def exp_enclosure(value: RationalLike | Enclosure, *, bits: int = DEFAULT_BITS) -> Enclosure:
    """Certified enclosure of ``exp(x)`` for rational or enclosed ``x``."""
    if bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits}")
    if isinstance(value, Enclosure):
        if not value.is_defined:
            return value
        assert value.lo is not None and value.hi is not None
        if value.exact == 0:
            return Enclosure.from_exact(Fraction(1))
        lo_i = _dyadic_from_fraction(value.lo, bits)[0]
        hi_i = _dyadic_from_fraction(value.hi, bits)[1]
    else:
        q = to_fraction(value)
        if q == 0:
            return Enclosure.from_exact(Fraction(1))
        lo_i, hi_i = _dyadic_from_fraction(q, bits)
    e_lo, e_hi = _dyadic_exp((lo_i, hi_i), bits)
    scale = 1 << bits
    return Enclosure(lo=Fraction(e_lo, scale), hi=Fraction(e_hi, scale))


def pow_rational_enclosure(
    base: RationalLike, exponent: RationalLike, *, bits: int = DEFAULT_BITS
) -> Enclosure:
    """Certified enclosure of ``base ** exponent`` for ``base > 0`` and rational ``exponent``."""
    if bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits}")
    q = to_fraction(base)
    exp = to_fraction(exponent)
    if q < 0:
        raise ValueError(f"pow_rational_enclosure requires non-negative base, got {q}")
    if q == 0:
        if exp <= 0:
            raise ValueError("0 cannot be raised to a non-positive exponent")
        return Enclosure.from_exact(Fraction(0))
    if exp == 0 or q == 1:
        return Enclosure.from_exact(Fraction(1))
    if exp.denominator == 1:
        return Enclosure.from_exact(q**exp.numerator)
    if exp == Fraction(1, 2):
        return sqrt_enclosure(q, bits=bits)
    if exp == Fraction(-1, 2):
        return sqrt_enclosure(Fraction(1) / q, bits=bits)
    # Use certified exp(exp * ln(q)) with extra guard bits for multiplication.
    wbits = bits + max(32, abs(exp.numerator).bit_length() + 16)
    ln_iv = _dyadic_ln(q, wbits)
    exp_iv = _dyadic_from_fraction(exp, wbits)
    prod = _dyadic_mul(ln_iv, exp_iv, wbits)
    res_lo, res_hi = _dyadic_exp(prod, wbits)
    lo_i, hi_i = _dyadic_round((res_lo, res_hi), wbits, bits)
    scale = 1 << bits
    return Enclosure(lo=Fraction(lo_i, scale), hi=Fraction(hi_i, scale))


def _signed_sqrt_ratio(
    numerator: Fraction,
    variance: Fraction,
    scale: Fraction = Fraction(1),
    *,
    bits: int = DEFAULT_BITS,
    reason_zero: str = "zero_variance",
) -> Enclosure:
    """Certified enclosure of ``numerator / sqrt(variance) * sqrt(scale)``."""
    if variance == 0:
        return Enclosure.undefined(reason_zero)
    if numerator == 0:
        return Enclosure.from_exact(Fraction(0))
    mag = sqrt_enclosure(scale * numerator * numerator / variance, bits=bits)
    return mag if numerator > 0 else mag.neg()


# ---------------------------------------------------------------------------
# Fast exact wealth, drawdown, and single-series performance metrics
# ---------------------------------------------------------------------------


def _product_tree(factors: Sequence[Fraction]) -> Fraction:
    """Exact product of Fractions via balanced integer product tree (one final gcd)."""
    n = len(factors)
    if n == 0:
        return Fraction(1)
    nums = [f.numerator for f in factors]
    dens = [f.denominator for f in factors]
    while len(nums) > 1:
        next_nums: list[int] = []
        next_dens: list[int] = []
        for i in range(0, len(nums) - 1, 2):
            next_nums.append(nums[i] * nums[i + 1])
            next_dens.append(dens[i] * dens[i + 1])
        if len(nums) % 2 == 1:
            next_nums.append(nums[-1])
            next_dens.append(dens[-1])
        nums = next_nums
        dens = next_dens
    return Fraction(nums[0], dens[0])


@dataclass(frozen=True)
class DrawdownResult:
    """Exact rational maximum drawdown and underwater duration statistics.

    Indices refer to the wealth curve ``W_0 = 1, W_1, ..., W_T`` where ``W_t`` is wealth
    after applying ``returns[0..t-1]``. ``max_drawdown`` is a non-negative ``Fraction`` in
    ``[0, 1]`` equal to ``1 - W_trough / W_peak``.
    """

    max_drawdown: Fraction
    peak_index: int
    trough_index: int
    recovery_index: int | None
    peak_to_trough_duration: int
    recovery_duration: int | None
    max_underwater_duration: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_drawdown": float(self.max_drawdown),
            "max_drawdown_exact": f"{self.max_drawdown.numerator}/{self.max_drawdown.denominator}",
            "peak_index": self.peak_index,
            "trough_index": self.trough_index,
            "recovery_index": self.recovery_index,
            "peak_to_trough_duration": self.peak_to_trough_duration,
            "recovery_duration": self.recovery_duration,
            "max_underwater_duration": self.max_underwater_duration,
        }


def compute_drawdown(returns: Sequence[Fraction]) -> DrawdownResult:
    """Exact maximum drawdown, peak/trough/recovery indices, and max underwater duration."""
    if not returns:
        raise ValueError("returns must be non-empty")
    growth = [Fraction(1) + r for r in returns]
    for g in growth:
        if g < 0:
            raise ValueError("simple return < -1 produces negative wealth")

    # Track ratio W_t / W_peak directly to avoid full-history integer growth.
    cur_num = 1
    cur_den = 1
    cur_peak = 0
    best_num = 1
    best_den = 1
    best_peak = 0
    best_trough = 0
    underwater_start: int | None = None
    max_underwater = 0
    wiped_out = False

    for idx, g in enumerate(growth, start=1):
        if wiped_out:
            if underwater_start is not None:
                max_underwater = max(max_underwater, idx - underwater_start)
            continue
        if g == 0:
            cur_num = 0
            cur_den = 1
            wiped_out = True
            if underwater_start is None:
                underwater_start = cur_peak
            max_underwater = max(max_underwater, idx - underwater_start)
            if best_num > 0:
                best_num = 0
                best_den = 1
                best_peak = cur_peak
                best_trough = idx
            continue

        cur_num *= g.numerator
        cur_den *= g.denominator
        if cur_num >= cur_den:
            if underwater_start is not None:
                max_underwater = max(max_underwater, idx - underwater_start)
                underwater_start = None
            cur_num = 1
            cur_den = 1
            cur_peak = idx
        else:
            if underwater_start is None:
                underwater_start = cur_peak
            max_underwater = max(max_underwater, idx - underwater_start)
            if cur_num * best_den < best_num * cur_den:
                best_num = cur_num
                best_den = cur_den
                best_peak = cur_peak
                best_trough = idx

    if best_num == best_den:
        return DrawdownResult(
            max_drawdown=Fraction(0),
            peak_index=0,
            trough_index=0,
            recovery_index=0,
            peak_to_trough_duration=0,
            recovery_duration=0,
            max_underwater_duration=0,
        )

    max_dd = Fraction(best_den - best_num, best_den)
    recovery_idx: int | None = None
    if best_num > 0:
        rec_num = best_num
        rec_den = best_den
        for idx in range(best_trough + 1, len(growth) + 1):
            g = growth[idx - 1]
            if g == 0:
                break
            rec_num *= g.numerator
            rec_den *= g.denominator
            if rec_num >= rec_den:
                recovery_idx = idx
                break

    return DrawdownResult(
        max_drawdown=max_dd,
        peak_index=best_peak,
        trough_index=best_trough,
        recovery_index=recovery_idx,
        peak_to_trough_duration=best_trough - best_peak,
        recovery_duration=(recovery_idx - best_peak) if recovery_idx is not None else None,
        max_underwater_duration=max_underwater,
    )


def _exact_mean_and_var(values: Sequence[Fraction], ddof: Ddof) -> tuple[Fraction, Fraction | None]:
    n = len(values)
    mean = sum(values, Fraction(0)) / n
    if n <= ddof:
        return mean, None
    ss = sum(((x - mean) * (x - mean) for x in values), Fraction(0))
    return mean, ss / (n - ddof)


def _normalize_rf(rf: RationalLike | Sequence[RationalLike], nobs: int) -> tuple[Fraction, ...]:
    if isinstance(rf, (Fraction, int, Decimal, str, float)):
        q = to_fraction(rf)
        return (q,) * nobs
    if isinstance(rf, Sequence):
        if len(rf) != nobs:
            raise ValueError(f"rf length ({len(rf)}) must match returns length ({nobs})")
        return tuple(to_fraction(x) for x in rf)
    raise TypeError(f"unsupported rf input type: {type(rf).__name__}")


@dataclass(frozen=True)
class PerformanceSummary:
    """Exact rational and certified-enclosure performance summary for a return series."""

    nobs: int
    periods_per_year: Fraction
    ddof: Ddof
    mar: Fraction
    cagr_basis: CagrBasis
    calendar_days: int | None
    days_per_year: Fraction
    sharpe_mode: SharpeMode
    sortino_mode: SortinoMode
    terminal_wealth: Fraction
    cumulative_return: Fraction
    arithmetic_mean: Fraction
    excess_mean: Fraction
    variance: Fraction | None
    excess_variance: Fraction | None
    geometric_mean: Enclosure
    cagr: Enclosure
    volatility: Enclosure
    annualized_volatility: Enclosure
    sharpe: Enclosure
    annualized_sharpe: Enclosure
    sortino: Enclosure
    annualized_sortino: Enclosure
    calmar: Enclosure
    omega: Enclosure
    drawdown: DrawdownResult

    def to_dict(self, digits: int = 20) -> dict[str, Any]:
        return {
            "nobs": self.nobs,
            "periods_per_year": float(self.periods_per_year),
            "ddof": self.ddof,
            "mar": float(self.mar),
            "cagr_basis": self.cagr_basis,
            "calendar_days": self.calendar_days,
            "days_per_year": float(self.days_per_year),
            "sharpe_mode": self.sharpe_mode,
            "sortino_mode": self.sortino_mode,
            "terminal_wealth": Enclosure.from_exact(self.terminal_wealth).to_dict(digits),
            "cumulative_return": Enclosure.from_exact(self.cumulative_return).to_dict(digits),
            "arithmetic_mean": Enclosure.from_exact(self.arithmetic_mean).to_dict(digits),
            "excess_mean": Enclosure.from_exact(self.excess_mean).to_dict(digits),
            "geometric_mean": self.geometric_mean.to_dict(digits),
            "cagr": self.cagr.to_dict(digits),
            "volatility": self.volatility.to_dict(digits),
            "annualized_volatility": self.annualized_volatility.to_dict(digits),
            "sharpe": self.sharpe.to_dict(digits),
            "annualized_sharpe": self.annualized_sharpe.to_dict(digits),
            "sortino": self.sortino.to_dict(digits),
            "annualized_sortino": self.annualized_sortino.to_dict(digits),
            "calmar": self.calmar.to_dict(digits),
            "omega": self.omega.to_dict(digits),
            "drawdown": self.drawdown.to_dict(),
        }


def evaluate_returns(
    returns: Sequence[RationalLike],
    *,
    rf: RationalLike | Sequence[RationalLike] = Fraction(0),
    periods_per_year: RationalLike = Fraction(252),
    ddof: Ddof = 0,
    mar: RationalLike = Fraction(0),
    cagr_basis: CagrBasis = "periods",
    calendar_days: int | None = None,
    days_per_year: RationalLike = Fraction(365),
    sharpe_mode: SharpeMode = "excess",
    sortino_mode: SortinoMode = "full",
    bits: int = DEFAULT_BITS,
) -> PerformanceSummary:
    """Compute exact rational and certified-enclosure performance metrics.

    Parameters
    ----------
    returns:
        Per-period simple returns in decimals (each ``>= -1``).
    rf:
        Constant per-period risk-free rate or sequence aligned with ``returns``.
    periods_per_year:
        Annualization periods per year (e.g. ``252`` daily, ``12`` monthly, ``365`` calendar).
    ddof:
        Variance denominator degrees of freedom: ``0`` (default, ``sharpecheck`` DESIGN 3)
        or ``1`` (Bessel-corrected sample variance).
    mar:
        Per-period minimum acceptable return threshold for Sortino and Omega ratios.
    cagr_basis:
        ``"periods"`` uses ``years = T / periods_per_year``; ``"calendar_days"`` uses
        ``years = calendar_days / days_per_year`` (requires ``calendar_days > 0``).
    sharpe_mode:
        ``"excess"`` uses ``mean(r_t - rf_t) / sd(r_t - rf_t)``;
        ``"annualized_rf"`` subtracts ``mean(rf)`` from ``mean(r)`` and divides by ``sd(r)``;
        ``"cagr_rf"`` uses ``(CAGR(r) - CAGR(rf)) / annualized_vol(r)`` (annualized only;
        per-period divides by ``sqrt(periods_per_year)``).
    sortino_mode:
        ``"full"`` uses full-sample ``sqrt(sum(min(u_t, 0)^2) / T)`` (Sortino & Price 1994);
        ``"negative_only"`` divides by the count of negative observations ``N_-``;
        ``"negative_only_centered"`` uses the sample standard deviation (with ``ddof``) of
        the strictly negative observations around their own mean.
    """
    if not returns:
        raise ValueError("returns must be non-empty")
    if isinstance(ddof, bool) or ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof}")
    if cagr_basis not in ("periods", "calendar_days"):
        raise ValueError(f"cagr_basis must be 'periods' or 'calendar_days', got {cagr_basis!r}")
    if sharpe_mode not in ("excess", "annualized_rf", "cagr_rf"):
        raise ValueError(f"unsupported sharpe_mode: {sharpe_mode!r}")
    if sortino_mode not in ("full", "negative_only", "negative_only_centered"):
        raise ValueError(f"unsupported sortino_mode: {sortino_mode!r}")

    ppy = to_fraction(periods_per_year)
    if ppy <= 0:
        raise ValueError(f"periods_per_year must be positive, got {ppy}")
    dpy = to_fraction(days_per_year)
    if dpy <= 0:
        raise ValueError(f"days_per_year must be positive, got {dpy}")
    if cagr_basis == "calendar_days":
        if (
            calendar_days is None
            or isinstance(calendar_days, bool)
            or not isinstance(calendar_days, int)
            or calendar_days <= 0
        ):
            raise ValueError(
                "calendar_days must be a positive integer when cagr_basis='calendar_days'"
            )
        years = Fraction(calendar_days) / dpy
    else:
        years = Fraction(len(returns)) / ppy

    r_frac = tuple(to_fraction(x) for x in returns)
    nobs = len(r_frac)
    for r in r_frac:
        if r < -1:
            raise ValueError(f"simple return must be >= -1, got {r}")
    rf_frac = _normalize_rf(rf, nobs)
    mar_frac = to_fraction(mar)
    excess_frac = tuple(r - f for r, f in zip(r_frac, rf_frac, strict=True))

    growth = [Fraction(1) + r for r in r_frac]
    terminal_wealth = _product_tree(growth)
    cumulative_return = terminal_wealth - 1
    drawdown = compute_drawdown(r_frac)

    r_mean, r_var = _exact_mean_and_var(r_frac, ddof)
    e_mean, e_var = _exact_mean_and_var(excess_frac, ddof)

    # Geometric mean and CAGR
    if terminal_wealth == 0:
        geom_mean = Enclosure.from_exact(Fraction(-1))
        cagr = Enclosure.from_exact(Fraction(-1))
    else:
        geom_mean = pow_rational_enclosure(terminal_wealth, Fraction(1, nobs), bits=bits).sub(1)
        cagr = pow_rational_enclosure(terminal_wealth, Fraction(1) / years, bits=bits).sub(1)

    # Volatility
    if r_var is None:
        vol = Enclosure.undefined("insufficient_observations")
        ann_vol = Enclosure.undefined("insufficient_observations")
    else:
        vol = sqrt_enclosure(r_var, bits=bits)
        ann_vol = sqrt_enclosure(ppy * r_var, bits=bits)

    # Sharpe ratio
    if sharpe_mode == "excess":
        if e_var is None:
            sharpe = Enclosure.undefined("insufficient_observations")
            ann_sharpe = Enclosure.undefined("insufficient_observations")
        else:
            sharpe = _signed_sqrt_ratio(e_mean, e_var, Fraction(1), bits=bits)
            ann_sharpe = _signed_sqrt_ratio(e_mean, e_var, ppy, bits=bits)
    elif sharpe_mode == "annualized_rf":
        if r_var is None:
            sharpe = Enclosure.undefined("insufficient_observations")
            ann_sharpe = Enclosure.undefined("insufficient_observations")
        else:
            sharpe = _signed_sqrt_ratio(e_mean, r_var, Fraction(1), bits=bits)
            ann_sharpe = _signed_sqrt_ratio(e_mean, r_var, ppy, bits=bits)
    else:  # cagr_rf
        rf_growth = [Fraction(1) + f for f in rf_frac]
        if any(g <= 0 for g in rf_growth):
            ann_sharpe = Enclosure.undefined("non_positive_rf_wealth")
            sharpe = Enclosure.undefined("non_positive_rf_wealth")
        else:
            rf_wealth = _product_tree(rf_growth)
            rf_cagr = pow_rational_enclosure(rf_wealth, Fraction(1) / years, bits=bits).sub(1)
            ann_sharpe = cagr.sub(rf_cagr).div(ann_vol, reason_zero="zero_variance")
            sharpe = ann_sharpe.div(sqrt_enclosure(ppy, bits=bits))

    # Sortino ratio on target-adjusted excess returns u_t = (r_t - rf_t) - mar
    u_frac = tuple(e - mar_frac for e in excess_frac)
    u_mean = e_mean - mar_frac
    neg_u = [u for u in u_frac if u < 0]
    if not neg_u:
        sortino = Enclosure.undefined("no_downside_observations")
        ann_sortino = Enclosure.undefined("no_downside_observations")
    elif sortino_mode == "full":
        v_down = sum((u * u for u in neg_u), Fraction(0)) / nobs
        sortino = _signed_sqrt_ratio(
            u_mean, v_down, Fraction(1), bits=bits, reason_zero="zero_downside_deviation"
        )
        ann_sortino = _signed_sqrt_ratio(
            u_mean, v_down, ppy, bits=bits, reason_zero="zero_downside_deviation"
        )
    elif sortino_mode == "negative_only":
        v_down = sum((u * u for u in neg_u), Fraction(0)) / len(neg_u)
        sortino = _signed_sqrt_ratio(
            u_mean, v_down, Fraction(1), bits=bits, reason_zero="zero_downside_deviation"
        )
        ann_sortino = _signed_sqrt_ratio(
            u_mean, v_down, ppy, bits=bits, reason_zero="zero_downside_deviation"
        )
    else:  # negative_only_centered
        _, v_neg = _exact_mean_and_var(neg_u, ddof)
        if v_neg is None:
            sortino = Enclosure.undefined("insufficient_downside_observations")
            ann_sortino = Enclosure.undefined("insufficient_downside_observations")
        else:
            sortino = _signed_sqrt_ratio(
                u_mean, v_neg, Fraction(1), bits=bits, reason_zero="zero_downside_deviation"
            )
            ann_sortino = _signed_sqrt_ratio(
                u_mean, v_neg, ppy, bits=bits, reason_zero="zero_downside_deviation"
            )

    # Calmar ratio = CAGR / max_drawdown
    if drawdown.max_drawdown == 0:
        calmar = Enclosure.undefined("zero_drawdown")
    else:
        calmar = cagr.div(drawdown.max_drawdown, reason_zero="zero_drawdown")

    # Omega ratio at threshold mar on total returns r_t (exact rational!)
    upside = sum((r - mar_frac for r in r_frac if r > mar_frac), Fraction(0))
    downside = sum((mar_frac - r for r in r_frac if r < mar_frac), Fraction(0))
    if downside == 0:
        omega = Enclosure.undefined("no_downside_mass")
    else:
        omega = Enclosure.from_exact(upside / downside)

    return PerformanceSummary(
        nobs=nobs,
        periods_per_year=ppy,
        ddof=ddof,
        mar=mar_frac,
        cagr_basis=cagr_basis,
        calendar_days=calendar_days,
        days_per_year=dpy,
        sharpe_mode=sharpe_mode,
        sortino_mode=sortino_mode,
        terminal_wealth=terminal_wealth,
        cumulative_return=cumulative_return,
        arithmetic_mean=r_mean,
        excess_mean=e_mean,
        variance=r_var,
        excess_variance=e_var,
        geometric_mean=geom_mean,
        cagr=cagr,
        volatility=vol,
        annualized_volatility=ann_vol,
        sharpe=sharpe,
        annualized_sharpe=ann_sharpe,
        sortino=sortino,
        annualized_sortino=ann_sortino,
        calmar=calmar,
        omega=omega,
        drawdown=drawdown,
    )


# ---------------------------------------------------------------------------
# Exact transaction / position ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True, init=False)
class Trade:
    """One exact portfolio transaction at bar ``period``."""

    period: int
    asset: str
    quantity: Fraction
    price: Fraction
    fee_bps: Fraction
    commission: Fraction

    def __init__(
        self,
        period: int,
        asset: str,
        quantity: RationalLike,
        price: RationalLike,
        fee_bps: RationalLike = Fraction(0),
        commission: RationalLike = Fraction(0),
    ) -> None:
        if isinstance(period, bool) or period < 0:
            raise ValueError(f"period must be a non-negative integer, got {period!r}")
        if not asset or not asset.strip():
            raise ValueError("asset symbol must be non-empty")
        qty = to_fraction(quantity)
        px = to_fraction(price)
        bps = to_fraction(fee_bps)
        comm = to_fraction(commission)
        if px <= 0:
            raise ValueError(f"trade price must be positive, got {px}")
        if bps < 0:
            raise ValueError(f"fee_bps must be non-negative, got {bps}")
        if comm < 0:
            raise ValueError(f"commission must be non-negative, got {comm}")
        object.__setattr__(self, "period", period)
        object.__setattr__(self, "asset", asset)
        object.__setattr__(self, "quantity", qty)
        object.__setattr__(self, "price", px)
        object.__setattr__(self, "fee_bps", bps)
        object.__setattr__(self, "commission", comm)

    @property
    def notional(self) -> Fraction:
        return abs(self.quantity * self.price)

    @property
    def fee_amount(self) -> Fraction:
        return self.notional * self.fee_bps / Fraction(10_000) + self.commission

    @property
    def cash_flow(self) -> Fraction:
        return -(self.quantity * self.price) - self.fee_amount


@dataclass(frozen=True)
class LedgerSnapshot:
    """Exact end-of-period mark-to-market state of a portfolio ledger."""

    period: int
    label: str | None
    cash: Fraction
    positions: Mapping[str, Fraction]
    market_value: Fraction
    equity: Fraction
    period_fees: Fraction
    traded_notional: Fraction
    gross_turnover: Fraction
    one_way_turnover: Fraction
    period_return: Fraction | None


@dataclass(frozen=True)
class LedgerHistory:
    """Complete exact mark-to-market ledger trajectory and derived return series."""

    initial_cash: Fraction
    initial_positions: Mapping[str, Fraction]
    initial_equity: Fraction
    snapshots: tuple[LedgerSnapshot, ...]
    equity_curve: tuple[Fraction, ...]
    returns: tuple[Fraction, ...]
    total_fees: Fraction
    total_traded_notional: Fraction
    mean_gross_turnover: Fraction
    mean_one_way_turnover: Fraction
    net_return_from_initial: Fraction
    cumulative_return_from_bars: Fraction

    def performance(
        self,
        *,
        rf: RationalLike | Sequence[RationalLike] = Fraction(0),
        periods_per_year: RationalLike = Fraction(252),
        ddof: Ddof = 0,
        mar: RationalLike = Fraction(0),
        cagr_basis: CagrBasis = "periods",
        calendar_days: int | None = None,
        days_per_year: RationalLike = Fraction(365),
        sharpe_mode: SharpeMode = "excess",
        sortino_mode: SortinoMode = "full",
        bits: int = DEFAULT_BITS,
    ) -> PerformanceSummary:
        """Evaluate exact performance metrics on the ledger's simple period returns."""
        return evaluate_returns(
            self.returns,
            rf=rf,
            periods_per_year=periods_per_year,
            ddof=ddof,
            mar=mar,
            cagr_basis=cagr_basis,
            calendar_days=calendar_days,
            days_per_year=days_per_year,
            sharpe_mode=sharpe_mode,
            sortino_mode=sortino_mode,
            bits=bits,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_bars": len(self.snapshots),
            "n_returns": len(self.returns),
            "initial_equity": float(self.initial_equity),
            "terminal_equity": float(self.equity_curve[-1]),
            "total_fees": float(self.total_fees),
            "total_traded_notional": float(self.total_traded_notional),
            "mean_gross_turnover": float(self.mean_gross_turnover),
            "mean_one_way_turnover": float(self.mean_one_way_turnover),
            "net_return_from_initial": float(self.net_return_from_initial),
            "cumulative_return_from_bars": float(self.cumulative_return_from_bars),
        }


class PortfolioLedger:
    """Exact rational cash, share, fee, and mark-to-market portfolio ledger."""

    def __init__(
        self,
        initial_cash: RationalLike,
        initial_positions: Mapping[str, RationalLike] | None = None,
        *,
        allow_short: bool = True,
        allow_margin: bool = True,
    ) -> None:
        self.initial_cash: Fraction = to_fraction(initial_cash)
        self.initial_positions: dict[str, Fraction] = {}
        if initial_positions is not None:
            for asset, qty in initial_positions.items():
                q = to_fraction(qty)
                if not allow_short and q < 0:
                    raise ValueError(
                        f"negative initial position for {asset!r} with allow_short=False"
                    )
                if q != 0:
                    self.initial_positions[asset] = q
        if not allow_margin and self.initial_cash < 0:
            raise ValueError("negative initial_cash with allow_margin=False")
        self.allow_short = allow_short
        self.allow_margin = allow_margin

    def run(
        self,
        prices: Sequence[Mapping[str, RationalLike]],
        trades: Sequence[Trade] = (),
        *,
        labels: Sequence[str] | None = None,
    ) -> LedgerHistory:
        """Replay ``trades`` across mark-to-market ``prices`` bars with exact arithmetic."""
        n_bars = len(prices)
        if n_bars < 2:
            raise ValueError("prices must contain at least 2 valuation bars")
        if labels is not None and len(labels) != n_bars:
            raise ValueError(f"labels length ({len(labels)}) must match prices length ({n_bars})")

        price_bars: list[dict[str, Fraction]] = []
        for t, bar in enumerate(prices):
            parsed: dict[str, Fraction] = {}
            for asset, px in bar.items():
                q = to_fraction(px)
                if q <= 0:
                    raise ValueError(f"non-positive price for {asset!r} at period {t}: {q}")
                parsed[asset] = q
            price_bars.append(parsed)

        trades_by_period: dict[int, list[Trade]] = {}
        for tr in trades:
            if tr.period >= n_bars:
                raise ValueError(f"trade period {tr.period} out of range for {n_bars} bars")
            trades_by_period.setdefault(tr.period, []).append(tr)

        cash = self.initial_cash
        positions = dict(self.initial_positions)

        init_mv = Fraction(0)
        for asset, qty in positions.items():
            if asset not in price_bars[0]:
                raise ValueError(f"missing period-0 price for initial position {asset!r}")
            init_mv += qty * price_bars[0][asset]
        initial_equity = cash + init_mv
        if initial_equity <= 0:
            raise ValueError(f"initial equity must be positive, got {initial_equity}")

        snapshots: list[LedgerSnapshot] = []
        equity_curve: list[Fraction] = []
        returns: list[Fraction] = []
        total_fees = Fraction(0)
        total_notional = Fraction(0)

        for t in range(n_bars):
            bar_prices = price_bars[t]
            ref_equity = initial_equity if t == 0 else equity_curve[-1]
            if ref_equity <= 0:
                raise ValueError(f"non-positive equity at period {t - 1}: {ref_equity}")

            period_fees = Fraction(0)
            traded_notional = Fraction(0)
            for tr in trades_by_period.get(t, ()):
                new_qty = positions.get(tr.asset, Fraction(0)) + tr.quantity
                if not self.allow_short and new_qty < 0:
                    raise ValueError(
                        f"short position in {tr.asset!r} at period {t} disallowed ({new_qty})"
                    )
                cash += tr.cash_flow
                if not self.allow_margin and cash < 0:
                    raise ValueError(f"negative cash at period {t} disallowed ({cash})")
                if new_qty == 0:
                    positions.pop(tr.asset, None)
                else:
                    positions[tr.asset] = new_qty
                period_fees += tr.fee_amount
                traded_notional += tr.notional

            mv = Fraction(0)
            for asset, qty in positions.items():
                if asset not in bar_prices:
                    raise ValueError(f"missing price for held asset {asset!r} at period {t}")
                mv += qty * bar_prices[asset]
            equity = cash + mv
            if equity < 0:
                raise ValueError(f"negative equity at period {t}: {equity}")

            gross_to = traded_notional / ref_equity
            one_way_to = gross_to / 2
            period_ret = None if t == 0 else (equity - equity_curve[-1]) / equity_curve[-1]

            snapshots.append(
                LedgerSnapshot(
                    period=t,
                    label=labels[t] if labels is not None else None,
                    cash=cash,
                    positions=dict(positions),
                    market_value=mv,
                    equity=equity,
                    period_fees=period_fees,
                    traded_notional=traded_notional,
                    gross_turnover=gross_to,
                    one_way_turnover=one_way_to,
                    period_return=period_ret,
                )
            )
            equity_curve.append(equity)
            if period_ret is not None:
                returns.append(period_ret)
            total_fees += period_fees
            total_notional += traded_notional

        mean_gross = sum((s.gross_turnover for s in snapshots), Fraction(0)) / n_bars
        mean_one_way = mean_gross / 2
        net_from_init = (equity_curve[-1] - initial_equity) / initial_equity
        cum_from_bars = (equity_curve[-1] - equity_curve[0]) / equity_curve[0]

        return LedgerHistory(
            initial_cash=self.initial_cash,
            initial_positions=dict(self.initial_positions),
            initial_equity=initial_equity,
            snapshots=tuple(snapshots),
            equity_curve=tuple(equity_curve),
            returns=tuple(returns),
            total_fees=total_fees,
            total_traded_notional=total_notional,
            mean_gross_turnover=mean_gross,
            mean_one_way_turnover=mean_one_way,
            net_return_from_initial=net_from_init,
            cumulative_return_from_bars=cum_from_bars,
        )


# ---------------------------------------------------------------------------
# Certified log-return Sharpe and convention-divergence audit
# ---------------------------------------------------------------------------


def _certified_log_sharpe(
    r_frac: Sequence[Fraction],
    rf_frac: Sequence[Fraction],
    ppy: Fraction,
    ddof: Ddof,
    bits: int,
) -> Enclosure:
    """Certified enclosure of annualized Sharpe on excess log returns ``ln((1+r)/(1+rf))``."""
    n = len(r_frac)
    if n <= ddof:
        return Enclosure.undefined("insufficient_observations")
    wbits = max(bits, 96) + 32
    ratios: list[Fraction] = []
    for r, f in zip(r_frac, rf_frac, strict=True):
        gr = Fraction(1) + r
        gf = Fraction(1) + f
        if gr <= 0 or gf <= 0:
            return Enclosure.undefined("non_positive_gross_return")
        ratios.append(gr / gf)
    if all(x == ratios[0] for x in ratios):
        return Enclosure.undefined("zero_variance")
    logs: list[tuple[int, int]] = [_dyadic_ln(ratio, wbits) for ratio in ratios]

    sum_lo = sum(iv[0] for iv in logs)
    sum_hi = sum(iv[1] for iv in logs)
    mean_iv = _dyadic_div_pos_int((sum_lo, sum_hi), n)

    ss_lo = 0
    ss_hi = 0
    for iv in logs:
        diff = _dyadic_sub(iv, mean_iv)
        # Tight square interval: if 0 in diff, lower bound of square is 0!
        if diff[0] <= 0 <= diff[1]:
            sq_lo = 0
            m = max(-diff[0], diff[1])
            sq_hi = -((-(m * m)) >> wbits)
        else:
            sq_lo, sq_hi = _dyadic_mul(diff, diff, wbits)
        ss_lo += sq_lo
        ss_hi += sq_hi
    var_iv = _dyadic_div_pos_int((ss_lo, ss_hi), n - ddof)
    if var_iv[0] <= 0:
        if var_iv[1] == 0:
            return Enclosure.undefined("zero_variance")
        return Enclosure.undefined("indeterminate_zero_variance")
    sd_iv = _dyadic_sqrt(var_iv, wbits)
    sr_iv = _dyadic_div(mean_iv, sd_iv, wbits)
    ann_factor = _dyadic_sqrt(_dyadic_from_fraction(ppy, wbits), wbits)
    ann_sr_iv = _dyadic_mul(sr_iv, ann_factor, wbits)
    lo_i, hi_i = _dyadic_round(ann_sr_iv, wbits, bits)
    scale = 1 << bits
    return Enclosure(lo=Fraction(lo_i, scale), hi=Fraction(hi_i, scale))


def _float64_ulp_distance(a: float, b: float) -> int:
    """Signed IEEE-754 float64 ULP distance ``a - b`` (positive when ``a > b``)."""
    import struct

    def _ordered_int(x: float) -> int:
        raw = int(struct.unpack(">q", struct.pack(">d", x))[0])
        return raw if raw >= 0 else -(raw & 0x7FFF_FFFF_FFFF_FFFF)

    return _ordered_int(a) - _ordered_int(b)


@dataclass(frozen=True)
class ConventionDelta:
    """Exact comparison between a reference convention and an alternative convention."""

    convention: str
    metric: str
    reference_label: str
    alternative_label: str
    reference: Enclosure
    alternative: Enclosure
    abs_diff: Enclosure
    rel_diff: Enclosure

    def to_dict(self, digits: int = 16) -> dict[str, Any]:
        return {
            "convention": self.convention,
            "metric": self.metric,
            "reference_label": self.reference_label,
            "alternative_label": self.alternative_label,
            "reference": self.reference.to_float(),
            "alternative": self.alternative.to_float(),
            "abs_diff": self.abs_diff.to_float(),
            "rel_diff": self.rel_diff.to_float(),
            "rel_diff_pct": 100.0 * self.rel_diff.to_float() if self.rel_diff.is_defined else None,
            "reference_enclosure": self.reference.to_dict(digits),
            "alternative_enclosure": self.alternative.to_dict(digits),
        }


@dataclass(frozen=True)
class FloatDriftSummary:
    """Exact measurement of IEEE-754 ``float64`` naive compounding drift vs exact wealth."""

    exact_wealth: Fraction
    float64_wealth: float
    abs_error: Fraction | None
    rel_error: Fraction | None
    ulp_distance: int | None
    dollar_drift_per_million: Fraction | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact_wealth": _safe_float(self.exact_wealth),
            "float64_wealth": self.float64_wealth,
            "abs_error": _safe_float(self.abs_error) if self.abs_error is not None else math.nan,
            "rel_error": _safe_float(self.rel_error) if self.rel_error is not None else math.nan,
            "ulp_distance": self.ulp_distance,
            "dollar_drift_per_million": (
                _safe_float(self.dollar_drift_per_million)
                if self.dollar_drift_per_million is not None
                else math.nan
            ),
        }


@dataclass(frozen=True)
class ConventionAuditResult:
    """Complete exact convention-divergence audit for one return series."""

    name: str
    nobs: int
    periods_per_year: Fraction
    baseline: PerformanceSummary
    deltas: tuple[ConventionDelta, ...]
    float_drift: FloatDriftSummary

    def by_convention(self) -> dict[str, ConventionDelta]:
        return {d.convention: d for d in self.deltas}

    def to_dict(self, digits: int = 16) -> dict[str, Any]:
        return {
            "name": self.name,
            "nobs": self.nobs,
            "periods_per_year": float(self.periods_per_year),
            "deltas": [d.to_dict(digits) for d in self.deltas],
            "float_drift": self.float_drift.to_dict(),
        }


def _make_delta(
    convention: str,
    metric: str,
    reference_label: str,
    alternative_label: str,
    reference: Enclosure,
    alternative: Enclosure,
) -> ConventionDelta:
    abs_diff = alternative.sub(reference)
    rel_diff = abs_diff.div(reference.abs(), reason_zero="zero_reference")
    return ConventionDelta(
        convention=convention,
        metric=metric,
        reference_label=reference_label,
        alternative_label=alternative_label,
        reference=reference,
        alternative=alternative,
        abs_diff=abs_diff,
        rel_diff=rel_diff,
    )


def audit_conventions(
    returns: Sequence[RationalLike],
    *,
    rf: RationalLike | Sequence[RationalLike] = Fraction(0),
    periods_per_year: RationalLike = Fraction(252),
    calendar_days: int | None = None,
    mar: RationalLike = Fraction(0),
    name: str = "series",
    bits: int = 128,
) -> ConventionAuditResult:
    """Quantify exact convention distortions on one exact return series.

    Audited convention pairs:
    1. ``sortino_neg_only``: negative-only denominator ``N_-`` vs full-sample ``T``.
    2. ``sortino_neg_centered``: centered std of negative subset vs full-sample LPM2.
    3. ``ddof1_vs_ddof0_sharpe``: Bessel ``ddof=1`` vs population ``ddof=0`` Sharpe.
    4. ``ddof1_vs_ddof0_vol``: Bessel ``ddof=1`` vs population ``ddof=0`` volatility.
    5. ``sharpe_const_rf``: constant-mean RF subtraction (using total-return ``sd(r)``) vs
       per-period excess ``r_t - rf_t``.
    6. ``sharpe_cagr_rf``: geometric ``(CAGR(r) - CAGR(rf)) / vol`` vs exact excess Sharpe.
    7. ``sharpe_log_returns``: excess log-return Sharpe vs simple excess-return Sharpe.
    8. ``drawdown_log_additive``: additive log-wealth drawdown ``-ln(1 - MDD)`` vs simple MDD.
    9. ``annualize_365_vs_252``: ``sqrt(365)`` vs ``sqrt(252)`` daily annualization on Sharpe.
    10. ``cagr_calendar_vs_periods`` (when ``calendar_days`` is supplied): ``calendar_days / 365``
        vs ``T / periods_per_year`` CAGR basis.
    11. ``float64_wealth_drift``: naive sequential ``float64`` compounding vs exact ``Fraction``.
    """
    r_frac = tuple(to_fraction(x) for x in returns)
    nobs = len(r_frac)
    if nobs == 0:
        raise ValueError("returns must be non-empty")
    rf_frac = _normalize_rf(rf, nobs)
    ppy = to_fraction(periods_per_year)

    base = evaluate_returns(
        r_frac,
        rf=rf_frac,
        periods_per_year=ppy,
        ddof=0,
        mar=mar,
        cagr_basis="periods",
        sharpe_mode="excess",
        sortino_mode="full",
        bits=bits,
    )
    ddof1 = evaluate_returns(
        r_frac,
        rf=rf_frac,
        periods_per_year=ppy,
        ddof=1,
        mar=mar,
        cagr_basis="periods",
        sharpe_mode="excess",
        sortino_mode="full",
        bits=bits,
    )
    sort_neg = evaluate_returns(
        r_frac,
        rf=rf_frac,
        periods_per_year=ppy,
        ddof=0,
        mar=mar,
        sortino_mode="negative_only",
        bits=bits,
    )
    sort_cent = evaluate_returns(
        r_frac,
        rf=rf_frac,
        periods_per_year=ppy,
        ddof=1,
        mar=mar,
        sortino_mode="negative_only_centered",
        bits=bits,
    )
    sr_const_rf = evaluate_returns(
        r_frac,
        rf=rf_frac,
        periods_per_year=ppy,
        ddof=0,
        sharpe_mode="annualized_rf",
        bits=bits,
    )
    sr_cagr_rf = evaluate_returns(
        r_frac,
        rf=rf_frac,
        periods_per_year=ppy,
        ddof=0,
        sharpe_mode="cagr_rf",
        bits=bits,
    )
    sr_log = _certified_log_sharpe(r_frac, rf_frac, ppy, 0, bits)

    # Simple MDD vs additive log-return drawdown -ln(1 - MDD)
    mdd_simple = Enclosure.from_exact(base.drawdown.max_drawdown)
    if base.drawdown.max_drawdown == 0:
        mdd_log = Enclosure.from_exact(Fraction(0))
    elif base.drawdown.max_drawdown >= 1:
        mdd_log = Enclosure.undefined("complete_wipeout")
    else:
        mdd_log = ln_enclosure(Fraction(1) - base.drawdown.max_drawdown, bits=bits).neg()

    # 252 vs 365 annualization on per-period Sharpe
    sr_252 = base.sharpe.mul(sqrt_enclosure(Fraction(252), bits=bits))
    sr_365 = base.sharpe.mul(sqrt_enclosure(Fraction(365), bits=bits))

    deltas: list[ConventionDelta] = [
        _make_delta(
            "sortino_neg_only",
            "Annualized Sortino",
            "full-N LPM2 (Sortino-Price)",
            "negative-only denominator (N_-)",
            base.annualized_sortino,
            sort_neg.annualized_sortino,
        ),
        _make_delta(
            "sortino_neg_centered",
            "Annualized Sortino",
            "full-N LPM2 (Sortino-Price)",
            "negative-only centered std (ddof=1)",
            base.annualized_sortino,
            sort_cent.annualized_sortino,
        ),
        _make_delta(
            "ddof1_vs_ddof0_sharpe",
            "Annualized Sharpe",
            "ddof=0",
            "ddof=1",
            base.annualized_sharpe,
            ddof1.annualized_sharpe,
        ),
        _make_delta(
            "ddof1_vs_ddof0_vol",
            "Annualized Volatility",
            "ddof=0",
            "ddof=1",
            base.annualized_volatility,
            ddof1.annualized_volatility,
        ),
        _make_delta(
            "sharpe_const_rf",
            "Annualized Sharpe",
            "per-period excess (r_t - rf_t)",
            "mean-rf shortcut with sd(r)",
            base.annualized_sharpe,
            sr_const_rf.annualized_sharpe,
        ),
        _make_delta(
            "sharpe_cagr_rf",
            "Annualized Sharpe",
            "per-period excess (r_t - rf_t)",
            "CAGR-rf shortcut ((CAGR-rf)/vol)",
            base.annualized_sharpe,
            sr_cagr_rf.annualized_sharpe,
        ),
        _make_delta(
            "sharpe_log_returns",
            "Annualized Sharpe",
            "simple excess returns",
            "log excess returns ln((1+r)/(1+rf))",
            base.annualized_sharpe,
            sr_log,
        ),
        _make_delta(
            "drawdown_log_additive",
            "Max Drawdown",
            "simple wealth drawdown",
            "additive log-return drawdown -ln(1-MDD)",
            mdd_simple,
            mdd_log,
        ),
        _make_delta(
            "annualize_365_vs_252",
            "Annualized Sharpe",
            "sqrt(252) trading-day scaling",
            "sqrt(365) calendar-day scaling",
            sr_252,
            sr_365,
        ),
    ]

    if calendar_days is not None:
        cagr_cal = evaluate_returns(
            r_frac,
            rf=rf_frac,
            periods_per_year=ppy,
            ddof=0,
            cagr_basis="calendar_days",
            calendar_days=calendar_days,
            days_per_year=Fraction(365),
            bits=bits,
        ).cagr
        deltas.append(
            _make_delta(
                "cagr_calendar_vs_periods",
                "CAGR",
                f"equal periods (T/{ppy})",
                f"calendar days ({calendar_days}/365)",
                base.cagr,
                cagr_cal,
            )
        )

    # Exact float64 naive compounding drift vs exact Fraction terminal wealth
    w_f64 = 1.0
    for r in r_frac:
        w_f64 *= 1.0 + _safe_float(r)
    w_exact = base.terminal_wealth
    if math.isfinite(w_f64):
        w_f64_frac = Fraction(w_f64)
        abs_err_val = w_f64_frac - w_exact
        abs_err: Fraction | None = abs_err_val
        rel_err: Fraction | None = abs_err_val / w_exact if w_exact != 0 else Fraction(0)
        w_exact_f64 = _safe_float(w_exact)
        ulp_dist: int | None = (
            _float64_ulp_distance(w_f64, w_exact_f64) if math.isfinite(w_exact_f64) else None
        )
        dollar_drift: Fraction | None = abs_err_val * Fraction(1_000_000)
        alt_wealth = Enclosure.from_exact(w_f64_frac)
    else:
        abs_err = None
        rel_err = None
        ulp_dist = None
        dollar_drift = None
        alt_wealth = Enclosure.undefined("float64_overflow")

    drift = FloatDriftSummary(
        exact_wealth=w_exact,
        float64_wealth=w_f64,
        abs_error=abs_err,
        rel_error=rel_err,
        ulp_distance=ulp_dist,
        dollar_drift_per_million=dollar_drift,
    )
    deltas.append(
        _make_delta(
            "float64_wealth_drift",
            "Terminal Wealth",
            "exact Fraction compounding",
            "naive float64 compounding",
            Enclosure.from_exact(w_exact),
            alt_wealth,
        )
    )

    return ConventionAuditResult(
        name=name,
        nobs=nobs,
        periods_per_year=ppy,
        baseline=base,
        deltas=tuple(deltas),
        float_drift=drift,
    )


# ---------------------------------------------------------------------------
# Exact Ken French CSV loader and multi-portfolio audit
# ---------------------------------------------------------------------------


def parse_monthly_exact(
    text: str, section: str = "value-weighted", *, factors: bool = False
) -> tuple[tuple[str, ...], dict[str, tuple[Fraction | None, ...]]]:
    """Parse a Ken French monthly CSV block directly into exact decimal ``Fraction`` returns.

    Values are converted from percent strings (e.g. ``"1.44"`` -> ``Fraction(144, 10000)``)
    without intermediate ``float64`` rounding. Missing sentinels (-99.99, -999) become ``None``.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if factors:
        start = next((i for i, ln in enumerate(lines) if ln.strip().startswith(",Mkt-RF")), None)
        if start is None:
            raise ValueError("factor header ',Mkt-RF' not found")
        header_idx = start
    else:
        if section not in SECTION_MARKERS:
            raise ValueError(f"section must be one of {sorted(SECTION_MARKERS)}")
        marker = SECTION_MARKERS[section]
        pos = next((i for i, ln in enumerate(lines) if marker in ln), None)
        if pos is None:
            raise ValueError(f"section marker {marker!r} not found")
        header_idx = pos + 1

    header = [h.strip() for h in lines[header_idx].split(",")]
    if header[0] != "" or len(header) < 2:
        raise ValueError(f"unexpected header line: {lines[header_idx]!r}")
    cols = header[1:]
    missing_fracs = {Fraction(str(m)) for m in MISSING}

    dates: list[str] = []
    col_data: dict[str, list[Fraction | None]] = {c: [] for c in cols}
    for ln in lines[header_idx + 1 :]:
        if not ln.strip():
            break
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) != len(header):
            raise ValueError(f"row width {len(parts)} != header width {len(header)}: {ln!r}")
        if not re.fullmatch(r"\d{6}", parts[0]) or not 1 <= int(parts[0][4:6]) <= 12:
            raise ValueError(f"expected a valid YYYYMM date, got {parts[0]!r}")
        dates.append(parts[0])
        for c, tok in zip(cols, parts[1:], strict=True):
            raw = Fraction(tok)
            col_data[c].append(None if raw in missing_fracs else raw / 100)
    if not dates:
        raise ValueError("empty monthly block")
    return tuple(dates), {c: tuple(vals) for c, vals in col_data.items()}


def load_monthly_exact(
    name: str, cache_dir: Path, section: str = "value-weighted"
) -> tuple[tuple[str, ...], dict[str, tuple[Fraction | None, ...]]]:
    """Load exact decimal ``Fraction`` monthly returns from a cached Ken French zip."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    path = Path(cache_dir) / "raw" / DATASETS[name]
    if not path.exists():
        raise FileNotFoundError(
            f"missing cached Ken French file {path.as_posix()}; run `sharpecheck data fetch` first"
        )
    text = _csv_text(path.read_bytes())
    return parse_monthly_exact(text, section, factors=name.startswith("ff3"))


def _span_calendar_days(first_yyyymm: str, last_yyyymm: str) -> int:
    """Exact calendar days covered by consecutive monthly returns from ``first`` to ``last``."""
    y0, m0 = int(first_yyyymm[:4]), int(first_yyyymm[4:6])
    y1, m1 = int(last_yyyymm[:4]), int(last_yyyymm[4:6])
    start = dt.date(y0, m0, 1)
    end_day = calendar.monthrange(y1, m1)[1]
    end = dt.date(y1, m1, end_day)
    return (end - start).days + 1


@dataclass(frozen=True)
class KenFrenchAuditSummary:
    """Aggregated exact convention-divergence audit over Ken French datasets."""

    start_month: str
    end_month: str
    nobs: int
    calendar_days: int
    section: str
    datasets: tuple[str, ...]
    manifest: Mapping[str, Any]
    results: tuple[tuple[str, ConventionAuditResult], ...]  # (dataset_name, audit_result)

    def to_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for ds_name, audit in self.results:
            for d in audit.deltas:
                rows.append(
                    {
                        "dataset": ds_name,
                        "portfolio": audit.name,
                        "nobs": audit.nobs,
                        "convention": d.convention,
                        "metric": d.metric,
                        "reference_label": d.reference_label,
                        "alternative_label": d.alternative_label,
                        "reference": d.reference.to_float(),
                        "alternative": d.alternative.to_float(),
                        "abs_diff": d.abs_diff.to_float(),
                        "rel_diff": d.rel_diff.to_float(),
                        "rel_diff_pct": 100.0 * d.rel_diff.to_float()
                        if d.rel_diff.is_defined
                        else math.nan,
                    }
                )
        return rows

    def summary_dict(self) -> dict[str, Any]:
        by_conv: dict[str, list[ConventionDelta]] = {}
        for _, audit in self.results:
            for d in audit.deltas:
                by_conv.setdefault(d.convention, []).append(d)

        conv_stats: dict[str, dict[str, Any]] = {}
        for conv, items in by_conv.items():
            rels = [100.0 * d.rel_diff.to_float() for d in items if d.rel_diff.is_defined]
            abss = [d.abs_diff.to_float() for d in items if d.abs_diff.is_defined]
            rels_sorted = sorted(rels)
            n = len(rels_sorted)
            med: float | None
            if n == 0:
                med = None
            elif n % 2 == 1:
                med = rels_sorted[n // 2]
            else:
                med = 0.5 * (rels_sorted[n // 2 - 1] + rels_sorted[n // 2])
            conv_stats[conv] = {
                "metric": items[0].metric,
                "reference_label": items[0].reference_label,
                "alternative_label": items[0].alternative_label,
                "n_portfolios": len(items),
                "rel_diff_pct_min": min(rels_sorted) if rels_sorted else None,
                "rel_diff_pct_median": med,
                "rel_diff_pct_max": max(rels_sorted) if rels_sorted else None,
                "abs_diff_min": min(abss) if abss else None,
                "abs_diff_max": max(abss) if abss else None,
            }

        drifts = [audit.float_drift for _, audit in self.results]
        ulps = [abs(x.ulp_distance) for x in drifts if x.ulp_distance is not None]
        rel_errs = [abs(_safe_float(x.rel_error)) for x in drifts if x.rel_error is not None]
        dollars = [
            abs(_safe_float(x.dollar_drift_per_million))
            for x in drifts
            if x.dollar_drift_per_million is not None
        ]
        exact_wealths = [_safe_float(x.exact_wealth) for x in drifts]
        return {
            "start_month": self.start_month,
            "end_month": self.end_month,
            "nobs": self.nobs,
            "calendar_days": self.calendar_days,
            "section": self.section,
            "n_portfolios": len(self.results),
            "datasets": list(self.datasets),
            "data_manifest": {
                k: {
                    "file": v.get("file"),
                    "sha256": v.get("sha256"),
                    "vintage": v.get("vintage"),
                }
                for k, v in self.manifest.items()
                if k in set(self.datasets) | {"ff3"}
            },
            "conventions": conv_stats,
            "float64_drift_summary": {
                "max_abs_ulp": max(ulps) if ulps else None,
                "max_abs_rel_error": max(rel_errs) if rel_errs else None,
                "max_abs_dollar_drift_per_million": max(dollars) if dollars else None,
                "max_exact_wealth": max(exact_wealths) if exact_wealths else None,
            },
        }


def audit_ken_french(
    cache_dir: Path,
    *,
    datasets: Sequence[str] = ("ff3", "ind10", "ff25"),
    section: str = "value-weighted",
    start: str | None = None,
    end: str | None = None,
    bits: int = 128,
) -> KenFrenchAuditSummary:
    """Run the exact convention-divergence audit across cached Ken French datasets.

    Requires ``ff3`` (for exact monthly ``RF`` and ``Mkt = Mkt-RF + RF``) plus any subset
    of portfolio datasets (default: ``("ff3", "ind10", "ff25")``, yielding 36 equity
    portfolios).
    """
    cache_dir = Path(cache_dir)
    ff_dates, ff_cols = load_monthly_exact("ff3", cache_dir)
    rf_map: dict[str, Fraction] = {}
    mkt_map: dict[str, Fraction] = {}
    for d_str, mkt_rf, rf_v in zip(ff_dates, ff_cols["Mkt-RF"], ff_cols["RF"], strict=True):
        if mkt_rf is None or rf_v is None:
            continue
        if start is not None and d_str < start.replace("-", ""):
            continue
        if end is not None and d_str > end.replace("-", ""):
            continue
        rf_map[d_str] = rf_v
        mkt_map[d_str] = mkt_rf + rf_v

    common_dates = sorted(rf_map)
    loaded_portfolios: list[tuple[str, dict[str, dict[str, Fraction]]]] = []
    if "ff3" in datasets:
        loaded_portfolios.append(("ff3", {"Mkt": mkt_map}))

    for ds in datasets:
        if ds == "ff3":
            continue
        dates, cols = load_monthly_exact(ds, cache_dir, section=section)
        ds_maps: dict[str, dict[str, Fraction]] = {}
        for col_name, vals in cols.items():
            col_map = {
                d_str: v
                for d_str, v in zip(dates, vals, strict=True)
                if v is not None and d_str in rf_map
            }
            ds_maps[col_name] = col_map
            common_dates = [d for d in common_dates if d in col_map]
        loaded_portfolios.append((ds, ds_maps))

    if not common_dates:
        raise ValueError("no overlapping complete months across requested Ken French datasets")

    cal_days = _span_calendar_days(common_dates[0], common_dates[-1])
    rf_series = tuple(rf_map[d] for d in common_dates)

    results: list[tuple[str, ConventionAuditResult]] = []
    for ds_name, ds_maps in loaded_portfolios:
        for col_name, col_map in ds_maps.items():
            r_series = tuple(col_map[d] for d in common_dates)
            audit = audit_conventions(
                r_series,
                rf=rf_series,
                periods_per_year=Fraction(12),
                calendar_days=cal_days,
                name=col_name,
                bits=bits,
            )
            results.append((ds_name, audit))

    return KenFrenchAuditSummary(
        start_month=f"{common_dates[0][:4]}-{common_dates[0][4:6]}",
        end_month=f"{common_dates[-1][:4]}-{common_dates[-1][4:6]}",
        nobs=len(common_dates),
        calendar_days=cal_days,
        section=section,
        datasets=tuple(datasets),
        manifest=read_manifest(cache_dir),
        results=tuple(results),
    )


def write_ken_french_audit(
    summary: KenFrenchAuditSummary, out_dir: Path
) -> tuple[Path, Path, Path]:
    """Write derived summary tables (CSV + JSON + per-portfolio drift CSV) into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "convention_audit.csv"
    rows = summary.to_rows()
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    csv_path.write_text(buf.getvalue(), encoding="utf-8")

    drift_path = out_dir / "float64_drift.csv"
    drift_buf = io.StringIO()
    drift_fields = [
        "dataset",
        "portfolio",
        "exact_wealth",
        "float64_wealth",
        "abs_error",
        "rel_error",
        "ulp_distance",
        "dollar_drift_per_million",
    ]
    dwriter = csv.DictWriter(drift_buf, fieldnames=drift_fields)
    dwriter.writeheader()
    for ds_name, audit in summary.results:
        d = audit.float_drift
        dwriter.writerow(
            {
                "dataset": ds_name,
                "portfolio": audit.name,
                "exact_wealth": _safe_float(d.exact_wealth),
                "float64_wealth": d.float64_wealth,
                "abs_error": _safe_float(d.abs_error) if d.abs_error is not None else math.nan,
                "rel_error": _safe_float(d.rel_error) if d.rel_error is not None else math.nan,
                "ulp_distance": d.ulp_distance,
                "dollar_drift_per_million": (
                    _safe_float(d.dollar_drift_per_million)
                    if d.dollar_drift_per_million is not None
                    else math.nan
                ),
            }
        )
    drift_path.write_text(drift_buf.getvalue(), encoding="utf-8")

    json_path = out_dir / "summary.json"
    json_path.write_text(json.dumps(summary.summary_dict(), indent=2) + "\n", encoding="utf-8")
    return csv_path, drift_path, json_path


def plot_convention_audit(
    summary: KenFrenchAuditSummary,
    path: Path,
    *,
    dpi: int = 300,
) -> bool:
    """Generate a 300 DPI Okabe-Ito publication figure of exact convention distortions."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:  # pragma: no cover - optional dependency
        return False

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Okabe-Ito colorblind-safe palette
    c_blue = "#0072B2"
    c_vermilion = "#D55E00"
    c_green = "#009E73"
    c_orange = "#E69F00"
    c_purple = "#CC79A7"
    c_sky = "#56B4E9"
    c_ink = "#1f2328"
    c_muted = "#57606a"
    c_bg = "#fcfcfb"

    ds_color = {"ff3": c_vermilion, "ind10": c_blue, "ff25": c_green}
    ds_label = {
        "ff3": "CRSP Market (1)",
        "ind10": "10 Industries (10)",
        "ff25": "25 Size x B/M (25)",
    }

    # Panel A: Relative distortion (%) across the 36 portfolios by convention
    conv_order: list[tuple[str, str]] = [
        ("drawdown_log_additive", "Max DD: additive log vs simple"),
        ("sortino_neg_centered", "Sortino: neg-only centered vs full-$N$"),
        ("annualize_365_vs_252", r"Sharpe: $\sqrt{365}$ vs $\sqrt{252}$"),
        ("cagr_calendar_vs_periods", "CAGR: cal-days/365 vs $T$/12"),
        ("ddof1_vs_ddof0_sharpe", "Sharpe: ddof=1 vs ddof=0"),
        ("sharpe_const_rf", "Sharpe: mean-RF/sd($r$) vs excess"),
        ("sharpe_log_returns", "Sharpe: log vs simple excess"),
        ("sharpe_cagr_rf", "Sharpe: (CAGR$-$RF)/vol vs excess"),
        ("sortino_neg_only", "Sortino: neg-only $N_-$ vs full-$N$"),
    ]

    fig = plt.figure(figsize=(13.8, 8.6), facecolor=c_bg)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.22, 1.0],
        width_ratios=[1.22, 1.0],
        hspace=0.38,
        wspace=0.28,
        left=0.21,
        right=0.96,
        top=0.80,
        bottom=0.085,
    )
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    for ax in (ax_a, ax_b, ax_c):
        ax.set_facecolor(c_bg)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#b8b8b2")
        ax.spines["bottom"].set_color("#b8b8b2")
        ax.tick_params(colors=c_ink, labelsize=8.6)

    # --- Panel A: Horizontal strip + min-max range + median diamond ---
    y_positions = list(range(len(conv_order) - 1, -1, -1))
    ax_a.axvline(0.0, color="#666660", linestyle="--", linewidth=1.0, zorder=1)
    ax_a.grid(axis="x", color="#e6e6e0", linewidth=0.65, zorder=0)

    all_vals_a: list[float] = []
    for row_i, (conv_key, _) in enumerate(conv_order):
        y = y_positions[row_i]
        vals_all: list[float] = []
        for ds_i, ds in enumerate(("ff25", "ind10", "ff3")):
            ds_vals = [
                100.0 * audit.by_convention()[conv_key].rel_diff.to_float()
                for d_name, audit in summary.results
                if d_name == ds
                and conv_key in audit.by_convention()
                and audit.by_convention()[conv_key].rel_diff.is_defined
            ]
            if not ds_vals:
                continue
            vals_all.extend(ds_vals)
            jitter = (-0.16, 0.0, 0.16)[ds_i]
            ax_a.scatter(
                ds_vals,
                [y + jitter] * len(ds_vals),
                s=22 if ds != "ff3" else 36,
                color=ds_color[ds],
                alpha=0.78 if ds != "ff3" else 0.95,
                edgecolors="white",
                linewidths=0.4,
                zorder=3 + ds_i,
            )
        if vals_all:
            all_vals_a.extend(vals_all)
            lo_v, hi_v = min(vals_all), max(vals_all)
            s_vals = sorted(vals_all)
            med_v = (
                s_vals[len(s_vals) // 2]
                if len(s_vals) % 2 == 1
                else 0.5 * (s_vals[len(s_vals) // 2 - 1] + s_vals[len(s_vals) // 2])
            )
            ax_a.plot([lo_v, hi_v], [y, y], color="#90908a", linewidth=1.5, zorder=2)
            ax_a.scatter(
                [med_v],
                [y],
                marker="D",
                s=34,
                facecolors="white",
                edgecolors=c_ink,
                linewidths=1.3,
                zorder=7,
            )
            # Place concise median annotation on the clean right margin or beside max
            label_txt = f"{med_v:+.1f}%" if abs(med_v) >= 1.0 else f"{med_v:+.2f}%"
            ax_a.text(
                hi_v + 4.5,
                y,
                label_txt,
                va="center",
                ha="left",
                fontsize=8.0,
                fontweight="bold",
                color=c_ink,
            )

    xmin_a = min(-55.0, min(all_vals_a) - 8.0)
    xmax_a = max(145.0, max(all_vals_a) + 26.0)
    ax_a.set_xlim(xmin_a, xmax_a)
    ax_a.set_ylim(-0.7, len(conv_order) - 0.3)
    ax_a.set_yticks(y_positions, [lbl for _, lbl in conv_order], fontsize=8.8)
    ax_a.set_xlabel(
        "Relative distortion vs exact reference convention (%)",
        fontsize=9.2,
        color=c_ink,
    )
    ax_a.set_title(
        "A. Exact Relative Convention Distortions Across 36 Ken French Portfolios",
        fontsize=10.4,
        fontweight="bold",
        color=c_ink,
        loc="left",
        pad=8,
    )

    # --- Panel B: 10 Industry Portfolios Sortino divergence (exact vs neg-only vs neg-centered) ---
    ind_audits = [audit for ds, audit in summary.results if ds == "ind10"]
    ind_audits.sort(key=lambda a: a.baseline.annualized_sortino.to_float())
    ind_names = [a.name for a in ind_audits]
    y_b = list(range(len(ind_audits)))
    sr_full = [a.baseline.annualized_sortino.to_float() for a in ind_audits]
    sr_neg = [a.by_convention()["sortino_neg_only"].alternative.to_float() for a in ind_audits]
    sr_cent = [a.by_convention()["sortino_neg_centered"].alternative.to_float() for a in ind_audits]
    ax_b.grid(axis="x", color="#e6e6e0", linewidth=0.65, zorder=0)
    for idx in y_b:
        lo_s = min(sr_neg[idx], sr_cent[idx], sr_full[idx])
        hi_s = max(sr_neg[idx], sr_cent[idx], sr_full[idx])
        ax_b.plot(
            [lo_s, hi_s],
            [idx, idx],
            color="#c8c8c0",
            linewidth=1.6,
            zorder=1,
        )
    ax_b.scatter(sr_full, y_b, color=c_blue, s=44, zorder=4, label="Full-$N$ LPM2 (exact ref)")
    ax_b.scatter(
        sr_neg, y_b, color=c_vermilion, marker="s", s=38, zorder=4, label="Neg-only ($N_-$)"
    )
    ax_b.scatter(
        sr_cent, y_b, color=c_purple, marker="^", s=42, zorder=4, label="Neg-only centered"
    )
    ax_b.set_yticks(y_b, ind_names, fontsize=8.4)
    ax_b.set_ylim(-0.7, len(ind_audits) - 0.3)
    ax_b.set_xlim(0.28, max(sr_full + sr_cent) + 0.08)
    ax_b.set_xlabel(
        "Annualized Sortino ratio (monthly returns, 1926–2026)", fontsize=8.8, color=c_ink
    )
    ax_b.set_title(
        "B. 10 Industry Portfolios: Sortino Divergence",
        fontsize=10.0,
        fontweight="bold",
        color=c_ink,
        loc="left",
        pad=8,
    )
    ax_b.legend(
        loc="lower right",
        frameon=True,
        facecolor=c_bg,
        edgecolor="#dcdcd6",
        fontsize=7.8,
    )

    # --- Panel C: Exact vs float64 compounding drift over 100+ years ---
    ax_c.grid(True, color="#e6e6e0", linewidth=0.65, zorder=0)
    ax_c.axhline(0.0, color="#666660", linestyle="--", linewidth=0.9, zorder=1)
    xs_w: list[float] = []
    ys_ulp: list[int] = []
    for ds in ("ff25", "ind10", "ff3"):
        sub = [
            audit
            for d_name, audit in summary.results
            if d_name == ds and audit.float_drift.ulp_distance is not None
        ]
        w_vals = [_safe_float(a.float_drift.exact_wealth) for a in sub]
        ulps = [a.float_drift.ulp_distance for a in sub if a.float_drift.ulp_distance is not None]
        xs_w.extend(w_vals)
        ys_ulp.extend(ulps)
        ax_c.scatter(
            w_vals,
            ulps,
            s=30 if ds != "ff3" else 52,
            color=ds_color[ds],
            alpha=0.85,
            edgecolors="white",
            linewidths=0.45,
            zorder=4,
        )
    ax_c.set_xscale("log")
    if ys_ulp:
        ulp_pad = max(12, int(0.18 * (max(ys_ulp) - min(ys_ulp) + 1)))
        ax_c.set_ylim(min(ys_ulp) - ulp_pad, max(ys_ulp) + ulp_pad)
    ax_c.set_xlabel(
        "Exact terminal wealth multiple ($W_T / W_0$, log scale)", fontsize=8.8, color=c_ink
    )
    ax_c.set_ylabel("Naive float64 drift (signed IEEE-754 ULPs)", fontsize=8.8, color=c_ink)
    ax_c.set_title(
        "C. 100-Year float64 Compounding Drift vs Exact Fraction",
        fontsize=10.0,
        fontweight="bold",
        color=c_ink,
        loc="left",
        pad=8,
    )
    # Annotate worst absolute ULP portfolio cleanly
    finite_ulp_pairs = [
        (d_name, audit)
        for d_name, audit in summary.results
        if audit.float_drift.ulp_distance is not None
    ]
    if finite_ulp_pairs:
        _, worst_audit = max(
            finite_ulp_pairs,
            key=lambda pair: abs(pair[1].float_drift.ulp_distance or 0),
        )
        w_x = _safe_float(worst_audit.float_drift.exact_wealth)
        w_y = worst_audit.float_drift.ulp_distance or 0
        offset_y = -18 if w_y > 0 else 14
        ax_c.annotate(
            f"{worst_audit.name}: {w_y:+d} ULPs",
            xy=(w_x, w_y),
            xytext=(-12, offset_y),
            textcoords="offset points",
            ha="right",
            fontsize=7.9,
            color=c_ink,
            arrowprops={"arrowstyle": "->", "color": c_muted, "lw": 0.9},
        )

    # Shared figure title, subtitle, and legend
    vintage_str = ""
    if "ff3" in summary.manifest and summary.manifest["ff3"].get("vintage"):
        vintage_str = f"  ·  CRSP vintage {summary.manifest['ff3']['vintage']}"
    fig.suptitle(
        "Performance Metric Convention Distortions on Ken French Portfolios",
        fontsize=13.2,
        fontweight="bold",
        color=c_ink,
        y=0.972,
    )
    fig.text(
        0.5,
        0.928,
        f"Exact rational reference vs library shortcuts  ·  {summary.nobs:,} monthly returns "
        f"({summary.start_month} to {summary.end_month}, "
        f"{len(summary.results)} portfolios){vintage_str}",
        ha="center",
        va="center",
        fontsize=9.2,
        color=c_muted,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=ds_color[ds],
            markeredgecolor="white",
            markersize=6.8,
            label=ds_label[ds],
        )
        for ds in ("ff3", "ind10", "ff25")
    ] + [
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor=c_ink,
            markeredgewidth=1.3,
            markersize=6.2,
            label="Median across 36 portfolios",
        )
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.892),
        ncol=4,
        frameon=False,
        fontsize=8.6,
    )
    # Keep unused Okabe-Ito colors referenced only when needed (no lint noise)
    _ = (c_orange, c_sky)

    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=c_bg)
    plt.close(fig)
    return True


__all__ = [
    "CagrBasis",
    "ConventionAuditResult",
    "ConventionDelta",
    "DEFAULT_BITS",
    "Ddof",
    "DrawdownResult",
    "Enclosure",
    "FloatDriftSummary",
    "KenFrenchAuditSummary",
    "LedgerHistory",
    "LedgerSnapshot",
    "PerformanceSummary",
    "PortfolioLedger",
    "RationalLike",
    "SharpeMode",
    "SortinoMode",
    "Trade",
    "audit_conventions",
    "audit_ken_french",
    "compute_drawdown",
    "evaluate_returns",
    "exp_enclosure",
    "ln_enclosure",
    "load_monthly_exact",
    "parse_monthly_exact",
    "plot_convention_audit",
    "pow_rational_enclosure",
    "sqrt_enclosure",
    "to_fraction",
    "write_ken_french_audit",
]
