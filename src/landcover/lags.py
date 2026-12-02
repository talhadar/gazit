"""Calendar arithmetic for seasonal (anchor + lag) maps.

A seasonal run with lag offsets ``[3, 6, 9]`` classifies month M from M and the composites 3, 6 and 9 months
earlier. At prediction time these are real calendar months (M = 2022-01 uses 2021-10, 2021-07 and 2021-04).
A lag without usable scenes falls back to one month earlier, then one month later (the model accepts a lag
within one month of its nominal gap).
"""
from __future__ import annotations

from typing import Sequence

YearMonth = tuple[int, int]


def lag_month(year: int, month: int, k: int) -> YearMonth:
    """The calendar month ``k`` months before (``year``, ``month``)."""
    y, m = divmod(year * 12 + month - 1 - k, 12)
    return y, m + 1


def lag_months(year: int, month: int, offsets: Sequence[int]) -> list[YearMonth]:
    """Nominal lag months, in ``offsets`` order."""
    return [lag_month(year, month, k) for k in offsets]


def lag_candidates(year: int, month: int, k: int) -> list[YearMonth]:
    """Months to try for the lag ``k``, best first: M-k, then M-k-1, then M-k+1."""
    return [lag_month(year, month, k + d) for d in (0, 1, -1)]
