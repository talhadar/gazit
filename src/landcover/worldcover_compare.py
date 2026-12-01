"""Out-of-sample check of any class map against ESA WorldCover 2021.

For every WorldCover class, report the share of its pixels predicted as each project class. Cropland and tree
cover together form the *agricultural reference* (orchards are agricultural here), so the headline numbers are
the shares of shrub / grass / bare / built-up WorldCover pixels that the map calls agricultural.

Class codes are read from the map's sidecar ``.json`` (``classes``, ``nodata``, ``builtup_codes``) rather than
hardcoded, so single-image, seasonal and refined maps all work. WorldCover is read only over the map's extent
and resampled nearest-neighbour onto the map's grid.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.warp import transform_bounds

from . import labels
from .labels import Grid, read_aligned, worldcover_cells
from .paths import location

log = logging.getLogger("landcover.worldcover_compare")

WC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "cropland", 50: "built", 60: "bare", 70: "snow",
            80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
AGRI_REFERENCE = {40, 10}  # cropland + tree (orchards are agricultural)
HEADLINE = {"shrub": 20, "grass": 30, "bare": 60, "built": 50}
DEFAULT_CLASSES = {0: "water", 1: "agricultural", 2: "human_made", 3: "other"}
AGRI_NAME = "agricultural"
BUILT_NAMES = ("human_made", "building", "other_human_made")


@dataclass(frozen=True)
class ClassMeta:
    names: dict[int, str]
    nodata: int
    builtup_codes: tuple[int, ...]

    @property
    def agri_code(self) -> int:
        return next(c for c, n in self.names.items() if n == AGRI_NAME)


def load_meta(classmap: "str | Path", sidecar: "str | Path | None" = None) -> ClassMeta:
    """Class codes from the map's ``.json`` (default: ``<name>.json`` next to it, else without ``_class``); a plain
    single-image map without one falls back to the project's default codes."""
    ref = location(classmap)
    stem = ref.name.removesuffix(".tif")
    sc = location(sidecar) if sidecar else ref.sibling(stem + ".json")  # <stem>_class.json (class map store, jobs)
    if not sidecar and not sc.exists():
        sc = ref.sibling(stem.removesuffix("_class") + ".json")
    if sidecar and not sc.exists():
        raise FileNotFoundError(f"class map metadata not found: {sidecar}")
    raw = sc.read_json() if sc.exists() else {}
    if "classes" not in raw:  # no sidecar, or one without codes (e.g. a seasonal run's older <anchor>.json)
        log.warning("no class codes in %s next to the class map; assuming the default codes %s", sc.name, DEFAULT_CLASSES)
        names, nodata, built = dict(DEFAULT_CLASSES), int(raw.get("nodata", 255)), raw.get("builtup_codes")
    else:
        names = {int(k): v for k, v in raw["classes"].items()}
        nodata, built = int(raw.get("nodata", 255)), raw.get("builtup_codes")
    if AGRI_NAME not in names.values():
        raise ValueError(f"class map has no {AGRI_NAME!r} class: {names}")
    if built is None:
        built = [c for c, n in names.items() if n in BUILT_NAMES]
    return ClassMeta(names, nodata, tuple(int(c) for c in built))


def read_classmap(classmap: "str | Path") -> tuple[np.ndarray, Grid]:
    with location(classmap).read() as p, rasterio.open(p) as ds:
        return ds.read(1), Grid(ds.transform, ds.crs, ds.shape)


def read_worldcover(grid: Grid) -> np.ndarray:
    """WorldCover codes on ``grid`` (0 = no data). Every 3° cell touching the extent is read, windowed."""
    bounds = transform_bounds(grid.crs, "EPSG:4326", *grid.bounds)
    out = np.zeros(grid.shape, np.uint8)
    for cell in worldcover_cells(bounds):
        try:
            part = read_aligned([labels.WORLDCOVER_URL.format(cell=cell)], grid)
        except (RasterioIOError, FileNotFoundError):
            log.warning("WorldCover cell %s not available (open water?); skipped", cell)
            continue
        np.copyto(out, part, where=(out == 0) & (part != 0))
    return out


def compare_arrays(pred: np.ndarray, wc: np.ndarray, meta: ClassMeta) -> dict:
    """Per-WorldCover-class composition of the prediction. ``shares`` are fractions of the WorldCover
    class's valid (non-nodata) pixels; keys of ``agricultural_reference`` use the combined cropland+tree."""
    valid = (pred != meta.nodata) & (wc != 0)
    codes = sorted(meta.names)

    def row(mask: np.ndarray) -> dict:
        m = mask & valid
        n = int(m.sum())
        counts = np.bincount(pred[m].astype(np.intp), minlength=256) if n else np.zeros(256, int)
        return {"pixels": n, "shares": {meta.names[c]: (float(counts[c]) / n if n else None) for c in codes}}

    by_wc = {f"{c} {WC_NAMES.get(c, '?')}": row(wc == c) for c in sorted(set(np.unique(wc[valid]).tolist()))}
    ref = row(np.isin(wc, list(AGRI_REFERENCE)))
    built = np.isin(pred, meta.builtup_codes)
    agri = pred == meta.agri_code
    headline = {}
    for name, code in HEADLINE.items():
        r = by_wc.get(f"{code} {WC_NAMES[code]}")
        headline[f"{name}_to_agricultural"] = r["shares"][AGRI_NAME] if r else None
    nv = int(valid.sum())
    return {
        "valid_pixels": nv,
        "map_agricultural_share": float((agri & valid).sum()) / nv if nv else None,
        "map_builtup_share": float((built & valid).sum()) / nv if nv else None,
        "worldcover_agricultural_reference_share": float(np.isin(wc, list(AGRI_REFERENCE))[valid].sum()) / nv
        if nv else None,
        "by_worldcover": by_wc,
        "agricultural_reference": ref,
        "headline": headline,
        "classes": {str(c): meta.names[c] for c in codes},
        "builtup_codes": list(meta.builtup_codes),
    }


def compare_classmap(classmap: "str | Path", sidecar: "str | Path | None" = None) -> dict:
    meta = load_meta(classmap, sidecar)
    pred, grid = read_classmap(classmap)
    res = compare_arrays(pred, read_worldcover(grid), meta)
    res["classmap"] = str(classmap)
    return res


def diff(baseline: dict, candidate: dict) -> dict:
    """Candidate minus baseline for the headline numbers and the overall agricultural share."""
    def d(a, b):
        return None if a is None or b is None else b - a
    return {"headline": {k: {"baseline": baseline["headline"][k], "candidate": candidate["headline"][k],
                             "change": d(baseline["headline"][k], candidate["headline"][k])}
                         for k in baseline["headline"]},
            "map_agricultural_share": {"baseline": baseline["map_agricultural_share"],
                                       "candidate": candidate["map_agricultural_share"],
                                       "change": d(baseline["map_agricultural_share"],
                                                   candidate["map_agricultural_share"])}}


def _pct(x: "float | None") -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def _pp(x: "float | None") -> str:
    return "–" if x is None else f"{x * 100:+.1f} pp"


def _table(res: dict) -> list[str]:
    names = list(res["classes"].values())
    lines = ["| WorldCover class | pixels | " + " | ".join(names) + " |", "|---|---:|" + "---:|" * len(names)]
    rows = {**res["by_worldcover"], "cropland + tree (agricultural reference)": res["agricultural_reference"]}
    for k, r in rows.items():
        lines.append(f"| {k} | {r['pixels']:,} | " + " | ".join(_pct(r["shares"][n]) for n in names) + " |")
    return lines


def to_markdown(candidate: dict, baseline: dict | None = None) -> str:
    out = ["# Class map vs WorldCover 2021", ""]
    if baseline:
        dd = diff(baseline, candidate)
        out += [f"Baseline: `{baseline['classmap']}`", f"Candidate: `{candidate['classmap']}`", "",
                "## Headline: WorldCover class → predicted agricultural", "",
                "| WorldCover class | baseline | candidate | change |", "|---|---:|---:|---:|"]
        out += [f"| {k.removesuffix('_to_agricultural')} | {_pct(v['baseline'])} | {_pct(v['candidate'])} | "
                f"{_pp(v['change'])} |" for k, v in dd["headline"].items()]
        a = dd["map_agricultural_share"]
        out += [f"| *whole map agricultural* | {_pct(a['baseline'])} | {_pct(a['candidate'])} | {_pp(a['change'])} |", ""]
        for title, res in (("Baseline", baseline), ("Candidate", candidate)):
            out += [f"## {title}: share of each WorldCover class predicted as each class", "", *_table(res), ""]
    else:
        out += [f"Map: `{candidate['classmap']}`", "", "## Headline: WorldCover class → predicted agricultural", "",
                "| WorldCover class | agricultural |", "|---|---:|"]
        out += [f"| {k.removesuffix('_to_agricultural')} | {_pct(v)} |" for k, v in candidate["headline"].items()]
        out += ["", f"Whole map agricultural: {_pct(candidate['map_agricultural_share'])} "
                    f"(WorldCover cropland + tree: {_pct(candidate['worldcover_agricultural_reference_share'])})",
                "", "## Share of each WorldCover class predicted as each class", "", *_table(candidate), ""]
    return "\n".join(out)


def run(classmap: str, baseline: str | None, out_dir: "str | Path", sidecar: str | None = None,
        baseline_sidecar: str | None = None) -> dict:
    """Compare ``classmap`` (and optionally ``baseline``) with WorldCover; write ``worldcover_compare.json``/``.md``."""
    cand = compare_classmap(classmap, sidecar)
    base = compare_classmap(baseline, baseline_sidecar) if baseline else None
    report = {"candidate": cand, **({"baseline": base, "diff": diff(base, cand)} if base else {})}
    out = location(out_dir)
    (out / "worldcover_compare.json").write_json(report, indent=2)
    (out / "worldcover_compare.md").write_text(to_markdown(cand, base))
    return report
