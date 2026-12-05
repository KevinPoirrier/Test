"""Experimental L_phi schedule and a one-step parameter governor.

``L_PHI`` = 6.552 is a design hypothesis: a target a governor may steer
toward. It is not an established constant, and this module does not
estimate it from data.

The schedule used with that target is::

    L_n = 6.552 * (1 - 0.9 ** n)

The sequence increases toward 6.552. For n = 10 the expression rounds to
4.267459 at six decimal places.

``govern`` is one control step. It nudges a scalar the caller already holds
toward a declared target, then optionally clamps it. It does not predict a
future measurement.
"""

from __future__ import annotations

import math

# Experimental design target. Not an established empirical constant.
L_PHI: float = 6.552

# Contraction used by the published schedule L_n = L_PHI * (1 - RATIO**n).
RATIO: float = 0.9


def _as_finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def l_n(n: int, *, l_phi: float = L_PHI, ratio: float = RATIO) -> float:
    """Return term ``n`` of ``L_n = l_phi * (1 - ratio**n)``.

    Parameters
    ----------
    n:
        Non-negative index. ``n = 0`` returns 0.
    l_phi:
        Limit of the schedule. The default is the experimental target 6.552.
    ratio:
        Contraction in ``[0, 1)``. The default is 0.9.

    With the defaults the sequence is strictly increasing and converges to
    6.552 from below. ``l_n(10)`` rounds to 4.267459.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("n must be an int")
    if n < 0:
        raise ValueError("n must be >= 0")
    target = _as_finite("l_phi", l_phi)
    contraction = _as_finite("ratio", ratio)
    if not 0.0 <= contraction < 1.0:
        raise ValueError("ratio must be in [0, 1)")
    return float(target * (1.0 - contraction**n))


def govern(
    value: float,
    *,
    target: float = L_PHI,
    rate: float = 0.1,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
    """Steer ``value`` one step toward ``target``, then clamp.

    The update before clamping is::

        steered = value + rate * (target - value)

    ``rate = 0`` leaves the steered value unchanged. ``rate = 1`` sets it
    to ``target``. ``rate`` must lie in ``[0, 1]``. ``lower`` and ``upper``
    are optional hard bounds applied after the steer, including when
    ``rate`` is 0. If ``target`` itself lies outside the bounds, the clamp
    wins: the governor will not return a value past its rails.

    This is a control step, not a predictor. It does not look at outcomes
    and it does not forecast the next observation. It only moves a scalar
    the caller already controls toward a target the caller declared.
    """
    current = _as_finite("value", value)
    goal = _as_finite("target", target)
    step = _as_finite("rate", rate)
    if not 0.0 <= step <= 1.0:
        raise ValueError("rate must be in [0, 1]")
    lo = None if lower is None else _as_finite("lower", lower)
    hi = None if upper is None else _as_finite("upper", upper)
    if lo is not None and hi is not None and lo > hi:
        raise ValueError("lower must be <= upper")
    steered = current + step * (goal - current)
    if lo is not None and steered < lo:
        steered = lo
    if hi is not None and steered > hi:
        steered = hi
    return float(steered)
