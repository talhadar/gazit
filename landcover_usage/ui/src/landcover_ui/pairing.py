"""The default From / To pair for a comparison. Pure: no I/O, no web.

Months are calendar months, given as ``(year, month)`` in chronological order (as the viewer lists them). The
rule, with "span" meaning first loaded month to last loaded month:

* exactly two different months loaded -> first vs last, whatever the gap (a start/end comparison);
* otherwise (three or more different months):
* span of 12 months or less -> first vs last;
* longer -> first vs the same calendar month a year later; if that month is not loaded, the nearest earlier
  loaded month, with a note saying which month was used and the actual gap.

The result names positions in the list, not months, so two maps of the same month (from two jobs) stay distinct;
the first of them is used.
"""
from __future__ import annotations

from typing import Sequence

Month = tuple[int, int]


def _idx(m: Month) -> int:
    return m[0] * 12 + (m[1] - 1)


def fmt(m: Month) -> str:
    return f"{m[0]:04d}-{m[1]:02d}"


def _gap(n: int) -> str:
    return f"{n} month{'' if n == 1 else 's'}"


def pick_pair(months: Sequence[Month | None]) -> dict:
    """``{"from": i | None, "to": j | None, "note": str}``; positions index into ``months``."""
    known = [(i, m) for i, m in enumerate(months) if m is not None]
    if len(known) < 2 or len({m for _, m in known}) < 2:
        return {"from": None, "to": None,
                "note": "Only one month is loaded; load at least two to compare." if len(known) < 2
                else "All loaded maps are the same month; load a different month to compare."}
    known.sort(key=lambda p: (_idx(p[1]), p[0]))
    (fi, first), (li, last) = known[0], known[-1]
    span = _idx(last) - _idx(first)
    if len({m for _, m in known}) == 2:
        return {"from": fi, "to": li,
                "note": f"Two months loaded: {fmt(first)} to {fmt(last)} ({_gap(span)})."}
    if span <= 12:
        return {"from": fi, "to": li,
                "note": f"Span of {_gap(span)}: first vs last ({fmt(first)} to {fmt(last)})."}
    target = _idx(first) + 12
    for i, m in known:
        if _idx(m) == target:
            return {"from": fi, "to": i, "note": f"Span of {_gap(span)}: first vs one year later ({fmt(first)} to {fmt(m)})."}
    want = (target // 12, target % 12 + 1)
    # nearest earlier loaded month; the first month itself is no comparison, so then the nearest later one
    earlier = [p for p in known if _idx(first) < _idx(p[1]) < target]
    if earlier:
        i, m = max(earlier, key=lambda p: (_idx(p[1]), -p[0]))
        gap = _idx(m) - _idx(first)
        return {"from": fi, "to": i,
                "note": f"{fmt(want)} is not loaded; used {fmt(m)} instead, a gap of {_gap(gap)} from {fmt(first)}."}
    i, m = min((p for p in known if _idx(p[1]) > target), key=lambda p: (_idx(p[1]), p[0]))
    gap = _idx(m) - _idx(first)
    return {"from": fi, "to": i,
            "note": f"{fmt(want)} is not loaded and nothing earlier lies after {fmt(first)}; "
                    f"used {fmt(m)} instead, a gap of {_gap(gap)}."}
