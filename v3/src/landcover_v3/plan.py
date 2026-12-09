"""Job planner: the months each mode needs for a tile-month map, what must be built, which existing composite
stands in for a missing seasonal lag, and whether the class map already exists (then nothing is built)."""
from __future__ import annotations

from .composite_io import composite_done
from .features import LAGS, MODES, real_lag_month, real_year
from .paths import composite_path, prediction_path

Month = tuple[int, int]
FALLBACK_OFFSETS = (-1, 1)      # months relative to the wanted lag month, tried after the exact one (as in predict)


def fmt(c: Month) -> str:
    return f"{c[0]}-{c[1]:02d}"


def months_needed(mode: str, month: Month) -> list[tuple[str, Month]]:
    """``(role, month)`` the map of ``month`` needs: single M; seasonal M, M-3, M-6, M-9; yearly M-11..M."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; known: {list(MODES)}")
    if mode == "single":
        return [("anchor", month)]
    if mode == "seasonal":
        return [("anchor", month), *((f"lag{k}", real_lag_month(month, k)) for k in LAGS)]
    return [("stack", c) if c != month else ("anchor", c) for c in real_year(month)]


def plan_job(tile: str, year: int, month: int, mode: str, run: str) -> dict:
    """What to do for one map. ``build`` lists the tile-months to build (missing composite or SCL sidecar); a
    seasonal lag whose month is missing but whose neighbour (M-k-1, then M-k+1) exists uses the neighbour; a lag
    with nothing nearby is built and lists its ``fallbacks`` to try if the month has no scenes."""
    out = prediction_path(run, tile, year, month)
    reuse = out.exists()
    items, build = [], []
    for role, c in months_needed(mode, (year, month)):
        item = {"role": role, "wanted": fmt(c), "used": fmt(c), "fallbacks": [], "month": c}
        if role.startswith("lag"):
            near = [c] + [real_lag_month(c, -o) for o in FALLBACK_OFFSETS]
            have = next((x for x in near if composite_path(tile, *x).exists()), None)
            if have is None:
                item["fallbacks"] = [fmt(x) for x in near[1:]]
            else:
                c = have
                item["used"] = fmt(c)
        item["status"] = "present" if composite_done(tile, *c) else "build"
        if item["status"] == "build" and not reuse:
            build.append(c)
        items.append(item)
    return {"tile": tile, "month": fmt((year, month)), "mode": mode, "run": run, "map_key": out.key,
            "reuse": reuse, "composites": items, "build": build}
