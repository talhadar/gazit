"""Excel workbook and PNG charts of a comparison, built from results already computed for the panel.
No raster access, no web.

Charts: a grouped bar chart of From vs To percent per class in the class colours, and an alluvial-style flow chart
(From classes on the left, To classes on the right, ribbons between) drawn directly from the transition matrix.

Sheets: Info, Class stats (every class in every loaded month), Comparison, Transitions (pixels) and
Transitions (row %). The two transition sheets are left out when the pair is on different grids, and Info says so.
Every count and percentage is stored as a number.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import datetime

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


HEAD_FONT = Font(bold=True, color="FFFFFF")
HEAD_FILL = PatternFill("solid", fgColor="2F4F3E")
DIAG_FILL = PatternFill("solid", fgColor="E6E0CC")
INT_FMT, PCT_FMT, PP_FMT = "#,##0", "0.00", "+0.00;-0.00;0.00"
M2_PER_HA = 10_000
HA_FMT, HA_DELTA_FMT = "#,##0.00", "+#,##0.00;-#,##0.00;0.00"
HOW = {"rule": "By the pair rule", "hand": "Chosen by hand"}


COUNTING_RULE = "Pixel centre inside polygon"
CELL_LIMIT = 32000          # a cell holds 32 767 characters; longer text is continued in the rows after it


def polygon_slug(name: str) -> str:
    """A polygon's display name as a file-name suffix: no extension, ASCII letters, digits, ``.``, ``_`` and ``-`` only
    (the name travels in a Content-Disposition header, which must be latin-1). A name with none of those gets a short hash."""
    stem = re.sub(r"\.(geo)?json$", "", str(name), flags=re.I)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")
    return slug or "polygon-" + hashlib.sha1(str(name).encode()).hexdigest()[:6]      # a non-Latin name stays tellable apart


def file_name(area: str, from_label: str, to_label: str, polygon: str | None = None) -> str:
    """``<area>_<from>_<to>[_<polygon>].xlsx`` with anything unsafe in a file name replaced; labels are ``YYYY-MM`` or free text."""
    def clean(s: str) -> str:
        return re.sub(r"[^\w.-]+", "-", str(s)).strip("-.") or "map"
    suffix = f"_{polygon_slug(polygon)}" if polygon is not None else ""
    return f"{clean(area)}_{clean(from_label)}_to_{clean(to_label)}{suffix}.xlsx"


def geojson_cells(geometry: dict, limit: int = CELL_LIMIT) -> list[str]:
    """The compact GeoJSON text, in one piece, or in consecutive pieces when it will not fit in a cell."""
    text = json.dumps(geometry, separators=(",", ":"))
    return [text[i:i + limit] for i in range(0, len(text), limit)] or [""]


def _header(ws, row: int, names: list[str]) -> None:
    for i, n in enumerate(names, 1):
        c = ws.cell(row=row, column=i, value=n)
        c.font, c.fill = HEAD_FONT, HEAD_FILL
        c.alignment = Alignment(horizontal="left" if i == 1 else "center", vertical="center", wrap_text=True)


def _widths(ws, widths: list[int]) -> None:
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _info(ws, info: dict, cmp: dict) -> None:
    t = cmp["transitions"]
    poly = info.get("polygon")
    rows: list[tuple[str, object]] = [
        ("Area", info["area"]),
        ("Exported", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("From", cmp["from"]["label"]), ("From file", cmp["from"].get("file", "")),
        ("From job", cmp["from"].get("job", "")), ("From model", cmp["from"].get("model") or "unknown"),
        ("To", cmp["to"]["label"]), ("To file", cmp["to"].get("file", "")),
        ("To job", cmp["to"].get("job", "")), ("To model", cmp["to"].get("model") or "unknown"),
        ("How the pair was picked", HOW.get(info.get("how"), "By the pair rule")),
        ("Pair note", info.get("note") or ""),
        ("Loaded months", ", ".join(m["label"] for m in info["loaded"])),
        ("Classified pixels, From", cmp["from"]["total"]), ("Classified pixels, To", cmp["to"]["total"]),
        ("No-data pixels, From", cmp["from"]["nodata"]), ("No-data pixels, To", cmp["to"]["nodata"]),
    ]
    if poly:
        rows += [("Polygon", poly["name"]), ("Polygon area (ha)", poly["area_m2"] / M2_PER_HA),
                 ("Counting rule", COUNTING_RULE)]
        rows += [(f"Polygon coverage, {m['label']} (%)", m["coverage"] * 100)
                 for m in info["loaded"] if m.get("coverage") is not None]
        pieces = geojson_cells(poly["geojson"])
        rows += [("Polygon GeoJSON" if i == 0 else f"Polygon GeoJSON (continued, part {i + 1} of {len(pieces)})", piece)
                 for i, piece in enumerate(pieces)]
    if t["available"]:
        rows += [("Pixels compared", t["total"]),
                 ("Pixels left out (no data in one or both maps)", t["excluded"])]
    else:
        rows.append(("Transitions", "Not included: " + t["reason"]))
    for w in cmp["warnings"] or []:
        rows.append(("Warning", w))
    if not cmp["warnings"]:
        rows.append(("Warnings", "None"))
    for r, (k, v) in enumerate(rows, 1):
        a = ws.cell(row=r, column=1, value=k); a.font = Font(bold=True)
        b = ws.cell(row=r, column=2, value=v)
        b.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left")
        if isinstance(v, int):
            b.number_format = INT_FMT
        elif isinstance(v, float):
            b.number_format = PCT_FMT
    _widths(ws, [44, 90])


def _series(ws, series: list[dict], hectares: bool = False) -> None:
    """With ``hectares`` (a polygon is set) every row also gets its area, pixels x the month's pixel area, in the last column."""
    _header(ws, 1, ["Month", "Job", "Code", "Class", "Pixels", "% of classified", "Classified pixels", "No-data pixels"]
            + (["Area (ha)"] if hectares else []))
    r = 2
    for m in series:
        for c in m["classes"]:
            vals = [m["label"], m["job"], c["code"], c["name"], c["pixels"], c["pct"], m["total"], m["nodata"]]
            if hectares:
                vals.append(c["pixels"] * m["pixel_area_m2"] / M2_PER_HA)
            for i, v in enumerate(vals, 1):
                cell = ws.cell(row=r, column=i, value=v)
                cell.number_format = {5: INT_FMT, 6: PCT_FMT, 7: INT_FMT, 8: INT_FMT, 9: HA_FMT}.get(i, "General")
            r += 1
    ws.freeze_panes = "A2"
    _widths(ws, [14, 28, 8, 28, 14, 16, 18, 16] + ([14] if hectares else []))


def _comparison(ws, cmp: dict, hectares: bool = False) -> None:
    """With ``hectares`` three columns follow: the area of each side and the change (To minus From), each side by its own pixel area."""
    f, t = cmp["from"]["label"], cmp["to"]["label"]
    ha_f = cmp["from"].get("pixel_area_m2", 0) / M2_PER_HA
    ha_t = cmp["to"].get("pixel_area_m2", 0) / M2_PER_HA
    _header(ws, 1, ["Code", "Class", f"Pixels {f}", f"% {f}", f"Pixels {t}", f"% {t}", "Change (pixels)", "Change (pp)"]
            + ([f"Area {f} (ha)", f"Area {t} (ha)", "Change (ha)"] if hectares else []))
    for r, c in enumerate(cmp["classes"], 2):
        vals = [c["code"], c["name"], c["from"]["pixels"], c["from"]["pct"], c["to"]["pixels"], c["to"]["pct"],
                c["d_pixels"], c["d_pp"]]
        fmts = [None, None, INT_FMT, PCT_FMT, INT_FMT, PCT_FMT, "+#,##0;-#,##0;0", PP_FMT]
        if hectares:
            a, b = c["from"]["pixels"] * ha_f, c["to"]["pixels"] * ha_t
            vals += [a, b, b - a]
            fmts += [HA_FMT, HA_FMT, HA_DELTA_FMT]
        for i, (v, fm) in enumerate(zip(vals, fmts), 1):
            cell = ws.cell(row=r, column=i, value=v)
            if fm:
                cell.number_format = fm
    n = len(cmp["classes"]) + 2
    ws.cell(row=n, column=2, value="Total classified").font = Font(bold=True)
    ws.cell(row=n, column=3, value=cmp["from"]["total"]).number_format = INT_FMT
    ws.cell(row=n, column=5, value=cmp["to"]["total"]).number_format = INT_FMT
    ws.cell(row=n, column=7, value=cmp["to"]["total"] - cmp["from"]["total"]).number_format = "+#,##0;-#,##0;0"
    ws.cell(row=n + 1, column=2, value="No data")
    ws.cell(row=n + 1, column=3, value=cmp["from"]["nodata"]).number_format = INT_FMT
    ws.cell(row=n + 1, column=5, value=cmp["to"]["nodata"]).number_format = INT_FMT
    if hectares:
        a, b = cmp["from"]["total"] * ha_f, cmp["to"]["total"] * ha_t
        for col, v, fm in ((9, a, HA_FMT), (10, b, HA_FMT), (11, b - a, HA_DELTA_FMT)):
            ws.cell(row=n, column=col, value=v).number_format = fm
    ws.freeze_panes = "A2"
    _widths(ws, [8, 28, 16, 12, 16, 12, 16, 14] + ([18, 18, 14] if hectares else []))


def _matrix(ws, cmp: dict, names: dict[int, str], percent: bool) -> None:
    t = cmp["transitions"]
    codes, m = t["codes"], t["matrix"]
    ws.cell(row=1, column=1, value=f"From {cmp['from']['label']} (rows) to {cmp['to']['label']} (columns)"
            + (", % of each From class" if percent else ", pixels")).font = Font(bold=True)
    _header(ws, 2, ["From \\ To"] + [f"{names.get(c, f'class {c}')} ({c})" for c in codes] + ["Row total"])
    fmt = PCT_FMT if percent else INT_FMT
    for i, ci in enumerate(codes):
        row = 3 + i
        total = sum(m[i])
        ws.cell(row=row, column=1, value=f"{names.get(ci, f'class {ci}')} ({ci})").font = Font(bold=True)
        for j in range(len(codes)):
            v = (m[i][j] / total * 100 if total else 0.0) if percent else m[i][j]
            cell = ws.cell(row=row, column=2 + j, value=v)
            cell.number_format = fmt
            if i == j:
                cell.fill = DIAG_FILL
        tot = ws.cell(row=row, column=2 + len(codes), value=(100.0 if total else 0.0) if percent else total)
        tot.number_format, tot.font = fmt, Font(bold=True)
    if not percent:
        row = 3 + len(codes)
        ws.cell(row=row, column=1, value="Column total").font = Font(bold=True)
        for j in range(len(codes)):
            c = ws.cell(row=row, column=2 + j, value=sum(r[j] for r in m))
            c.number_format, c.font = INT_FMT, Font(bold=True)
        g = ws.cell(row=row, column=2 + len(codes), value=sum(map(sum, m)))
        g.number_format, g.font = INT_FMT, Font(bold=True)
    ws.freeze_panes = "B3"
    _widths(ws, [28] + [16] * (len(codes) + 1))


def build_workbook(info: dict, series: list[dict], cmp: dict) -> bytes:
    """The workbook as bytes.

    ``info``: ``area``, ``how`` ("rule" or "hand"), ``note``, ``loaded`` (list of ``{label}``), and, for statistics
    inside a polygon, ``polygon``: ``{name, area_m2, geojson}`` (``loaded`` entries then carry ``coverage``).
    ``series``: one entry per loaded month, ``{label, job, total, nodata, classes: [{code, name, pixels, pct}]}``
    (with a polygon also ``pixel_area_m2``).
    ``cmp``: the compare route's result (``from``, ``to``, ``classes``, ``transitions``, ``warnings``; with a polygon
    each side carries ``pixel_area_m2``).
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Info"
    _info(ws, info, cmp)
    hectares = bool(info.get("polygon"))
    _series(wb.create_sheet("Class stats"), series, hectares)
    _comparison(wb.create_sheet("Comparison"), cmp, hectares)
    if cmp["transitions"]["available"]:
        names = {c["code"]: c["name"] for c in cmp["classes"]}
        _matrix(wb.create_sheet("Transitions (pixels)"), cmp, names, False)
        _matrix(wb.create_sheet("Transitions (row %)"), cmp, names, True)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()



# ---------------------------------------------------------------------------------------------- PNG charts
BG, INK, INK2, RULE = "#fbf9f3", "#26302a", "#6b7468", "#d9d4c4"
DPI = 150


def chart_file_name(kind: str, area: str, from_label: str, to_label: str, polygon: str | None = None) -> str:
    """``<area>_<from>_to_<to>[_<polygon>]_<kind>.png``; the same cleaning as the workbook name."""
    return file_name(area, from_label, to_label, polygon).removesuffix(".xlsx") + f"_{kind}.png"


def chart_title(cmp: dict, area: str, polygon: str | None = None) -> str:
    """``<area>: <from> to <to>``, followed by ``, inside <polygon>`` for statistics clipped to a polygon."""
    inside = f", inside {polygon}" if polygon is not None else ""
    return f"{area}: {cmp['from']['label']} to {cmp['to']['label']}{inside}"


def _polygon_name(info: dict) -> str | None:
    return (info.get("polygon") or {}).get("name")


def _rgb(c: dict) -> tuple[float, float, float]:
    r, g, b = (c.get("color") or [128, 128, 128])[:3]
    return r / 255, g / 255, b / 255


def _label(c: dict) -> str:
    n = str(c["name"]).replace("_", " ")
    return n[:1].upper() + n[1:]


def _figure(width: float, height: float):
    from matplotlib.figure import Figure     # no pyplot: no global state, safe on server threads
    fig = Figure(figsize=(width, height), dpi=DPI, facecolor=BG)
    return fig


def _png(fig) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    out = io.BytesIO()
    fig.savefig(out, format="png", facecolor=BG)
    return out.getvalue()


def _heading(fig, title: str, sub: str) -> None:
    size = 15 if len(title) <= 60 else max(9.0, 15 * 60 / len(title))      # a long polygon name must not run off the figure
    title, sub = title.replace("$", r"\$"), sub.replace("$", r"\$")        # a name with $ is not mathtext
    fig.text(0.04, 0.965, title, ha="left", va="top", fontsize=size, fontweight="bold", color=INK)
    fig.text(0.04, 0.915, sub, ha="left", va="top", fontsize=9.5, color=INK2)


def build_bar_chart(info: dict, cmp: dict) -> bytes:
    """Grouped bars, From and To percent of classified pixels per class; the From bar is paler, both in the class colour."""
    classes = [c for c in cmp["classes"] if c["from"]["pixels"] or c["to"]["pixels"]]
    n = max(len(classes), 1)
    fig = _figure(max(7.5, 1.15 * n + 2.5), 5.6)
    _heading(fig, chart_title(cmp, info["area"], _polygon_name(info)), "Share of classified pixels, per class")
    ax = fig.add_axes([0.08, 0.2, 0.89, 0.6], facecolor=BG)
    w = 0.38
    top = 1.0
    for i, c in enumerate(classes):
        col = _rgb(c)
        for off, side, alpha in ((-w / 2, "from", 0.45), (w / 2, "to", 1.0)):
            v = c[side]["pct"]
            top = max(top, v)
            ax.bar(i + off, v, w, color=col, alpha=alpha, edgecolor=col, linewidth=1.1)
            ax.text(i + off, v + top * 0.012, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(classes)), [_label(c) for c in classes], fontsize=9, color=INK)
    ax.set_ylim(0, top * 1.12)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylabel("% of classified pixels", fontsize=9, color=INK2)
    ax.tick_params(axis="y", labelsize=8, colors=INK2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=RULE, linewidth=0.7)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor="#888888", alpha=0.45, edgecolor="#888888", label=cmp["from"]["label"]),
                        Patch(facecolor="#888888", edgecolor="#888888", label=cmp["to"]["label"])],
               loc="lower left", bbox_to_anchor=(0.07, 0.01), ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    return _png(fig)


def build_flow_chart(info: dict, cmp: dict) -> bytes:
    """Alluvial-style flow: a column of From classes and a column of To classes, ribbons sized by pixel count.

    Needs the transition matrix; raises ``ValueError`` when the pair is on different grids.
    """
    t = cmp["transitions"]
    if not t["available"]:
        raise ValueError(t["reason"])
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path
    codes, m = t["codes"], t["matrix"]
    by = {c["code"]: c for c in cmp["classes"]}
    k = len(codes)
    rows = [sum(r) for r in m]
    cols = [sum(m[i][j] for i in range(k)) for j in range(k)]
    total = sum(rows)
    fig = _figure(10, max(6.0, 0.55 * k + 3.5))
    _heading(fig, chart_title(cmp, info["area"], _polygon_name(info)),
             f"Where each class went, {cmp['from']['label']} (left) to {cmp['to']['label']} (right). "
             f"Ribbon width is pixel count; pale ribbons stayed in their class.")
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.79])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if not total:
        ax.text(0.5, 0.5, "No pixels compared", ha="center", color=INK2)
        return _png(fig)
    gap = 0.022
    xl, xr, bar = 0.20, 0.80, 0.022
    present_l = [i for i in range(k) if rows[i]]
    present_r = [j for j in range(k) if cols[j]]
    scale = (1 - gap * (max(len(present_l), len(present_r)) - 1)) / total

    def layout(present, sums):
        y, spans = 1.0, {}
        # centre the shorter column so both read as a block
        used = sum(sums[i] for i in present) * scale + gap * (len(present) - 1)
        y = 1.0 - (1.0 - used) / 2
        for i in present:
            h = sums[i] * scale
            spans[i] = [y - h, y]          # bottom, top
            y -= h + gap
        return spans

    left, right = layout(present_l, rows), layout(present_r, cols)
    cur_l = {i: left[i][1] for i in present_l}      # next free y (top-down) inside each node
    cur_r = {j: right[j][1] for j in present_r}
    ribbons = []
    for i in present_l:
        for j in present_r:
            n = m[i][j]
            if not n:
                continue
            h = n * scale
            y0t, y1t = cur_l[i], cur_r[j]
            cur_l[i] -= h
            cur_r[j] -= h
            ribbons.append((i, j, n, y0t, y1t, h))
    ribbons.sort(key=lambda r: (r[0] == r[1], -r[2]))      # changes first so they sit under the pale stay ribbons
    x0, x1 = xl + bar, xr - bar
    xm = (x0 + x1) / 2
    for i, j, n, y0t, y1t, h in ribbons:
        verts = [(x0, y0t), (xm, y0t), (xm, y1t), (x1, y1t), (x1, y1t - h), (xm, y1t - h), (xm, y0t - h), (x0, y0t - h),
                 (x0, y0t)]
        codes_ = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
                  Path.CURVE4, Path.CLOSEPOLY]
        col = _rgb(by.get(codes[i], {}))
        stay = i == j
        ax.add_patch(PathPatch(Path(verts, codes_), facecolor=col, alpha=0.22 if stay else 0.62,
                               edgecolor="none", zorder=1 if stay else 2))
    for spans, sums, x, side in ((left, rows, xl, "l"), (right, cols, xr, "r")):
        for i, (lo, hi) in spans.items():
            c = by.get(codes[i], {"name": f"class {codes[i]}"})
            bx = x if side == "l" else x - bar
            ax.add_patch(Rectangle((bx, lo), bar, hi - lo, facecolor=_rgb(c), edgecolor="none", zorder=3))
            ax.text(bx - 0.012 if side == "l" else bx + bar + 0.012, (lo + hi) / 2,
                    f"{_label(c)}\n{sums[i] / total * 100:.1f}%", ha="right" if side == "l" else "left", va="center",
                    fontsize=8.5, color=INK, linespacing=1.15)
    ax.text(xl + bar / 2, 1.01, cmp["from"]["label"], ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
    ax.text(xr - bar / 2, 1.01, cmp["to"]["label"], ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK)
    return _png(fig)
