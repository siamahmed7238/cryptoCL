"""Small number-formatting helpers shared by signals, reports and alerts."""
from __future__ import annotations

import math


def _missing(x) -> bool:
    if x is None:
        return True
    try:
        f = float(x)
    except (TypeError, ValueError):
        return True
    return math.isnan(f) or math.isinf(f)


def price(x) -> str:
    """Price with a sensible number of decimals for any magnitude."""
    if _missing(x):
        return "n/a"
    x = float(x)
    ax = abs(x)
    if ax >= 1000:
        return f"{x:,.2f}"
    if ax >= 1:
        return f"{x:.4f}"
    if ax >= 0.01:
        return f"{x:.5f}"
    return f"{x:.8f}"


def usd(x) -> str:
    """Compact money amount: 1.2B, 34.5M, 800K."""
    if _missing(x):
        return "n/a"
    x = float(x)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= div:
            return f"{x / div:.1f}{unit}"
    return f"{x:.0f}"


def pct(x, digits: int = 1) -> str:
    """Signed percentage: +1.2%."""
    if _missing(x):
        return "n/a"
    return f"{float(x):+.{digits}f}%"


def num(x, digits: int = 1) -> str:
    if _missing(x):
        return "n/a"
    return f"{float(x):.{digits}f}"
