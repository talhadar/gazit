"""Per-class comparison of two class maps from their counts and legends. Pure: no raster access, no web."""
from __future__ import annotations

UNKNOWN_COLOR = [125, 141, 134]
COVERAGE_GAP = 0.03      # sides whose share of the polygon with data differs by more than this are flagged


def _pct(n: int, total: int) -> float:
    return n / total * 100 if total else 0.0


def class_table(a: dict, b: dict, legend_a: list[dict], legend_b: list[dict]) -> list[dict]:
    """One row per class code present in either map (or either legend), sorted by code.

    ``a`` and ``b`` are count results (``counts``, ``nodata``, ``total``). Names and colours come from the map's
    own legend: the From map's first, then the To map's; a code in neither is "class N". ``d_pp`` is in
    percentage points of classified pixels.
    """
    la, lb = {r["code"]: r for r in legend_a}, {r["code"]: r for r in legend_b}
    ca, cb = a["counts"], b["counts"]
    codes = sorted({int(c) for c in ca} | {int(c) for c in cb})
    rows = []
    for c in codes:
        leg = la.get(c) or lb.get(c)
        pa, pb = ca.get(c, ca.get(str(c), 0)), cb.get(c, cb.get(str(c), 0))
        rows.append({"code": c, "name": leg["name"] if leg else f"class {c}",
                     "color": list(leg["color"]) if leg else UNKNOWN_COLOR, "unknown": leg is None,
                     "from": {"pixels": pa, "pct": _pct(pa, a["total"])},
                     "to": {"pixels": pb, "pct": _pct(pb, b["total"])},
                     "d_pixels": pb - pa, "d_pp": _pct(pb, b["total"]) - _pct(pa, a["total"])})
    return rows


def warnings(model_a: str | None, model_b: str | None, legend_a: list[dict], legend_b: list[dict]) -> list[str]:
    """Reasons the two maps may not be comparable: a different model, or a different class list."""
    out = []
    if model_a and model_b and model_a != model_b:
        out.append(f"The two maps come from different models ({model_a} and {model_b}); "
                   "a change may reflect the class definitions, not the land.")
    na = {r["code"]: str(r["name"]).strip().lower() for r in legend_a}
    nb = {r["code"]: str(r["name"]).strip().lower() for r in legend_b}
    if na and nb and na != nb:
        diff = sorted(c for c in set(na) | set(nb) if na.get(c) != nb.get(c))
        out.append("The two maps use different class lists (codes " + ", ".join(map(str, diff)) +
                   "); read the per-class change with care.")
    return out


def coverage_warnings(a: dict, b: dict, label_a: str, label_b: str) -> list[str]:
    """A warning when the two sides see noticeably different shares of the polygon (``coverage`` in 0..1).

    Missing data (cloud, a different extent) would otherwise read as land-cover change in the class table.
    """
    ca, cb = a["coverage"], b["coverage"]
    if round(abs(ca - cb), 6) <= COVERAGE_GAP:
        return []
    return [f"The two maps cover different shares of the polygon ({label_a}: {ca * 100:.0f}%, {label_b}: {cb * 100:.0f}%); "
            "part of any change may be missing data, not land cover."]
