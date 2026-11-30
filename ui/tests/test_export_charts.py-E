"""Phase 9: PNG charts of a comparison. Synthetic rasters, no network, no browser."""
import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("matplotlib")
from PIL import Image  # noqa: E402

from landcover_ui import export  # noqa: E402

from ui.tests.test_phase6 import write  # noqa: E402,F401
from ui.tests.test_phase8 import job, write_class  # noqa: E402,F401

PNG = b"\x89PNG\r\n\x1a\n"


def _p(job):
    return {"a": f"job:{job.job_id}/202103", "b": f"job:{job.job_id}/202104"}


def _png(r):
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png" and r.content.startswith(PNG)
    return Image.open(io.BytesIO(r.content))


def test_bar_chart_is_a_png_named_after_area_and_months(job):
    r = job.get("/api/export/bar", params=_p(job))
    im = _png(r)
    assert im.width > im.height * 1.1
    assert 'filename="field_202103_to_202104_bars.png"' in r.headers["content-disposition"]


def test_flow_chart_is_a_png(job):
    r = job.get("/api/export/flow", params=_p(job))
    _png(r)
    assert 'filename="field_202103_to_202104_flow.png"' in r.headers["content-disposition"]


def test_bar_chart_uses_the_class_colours(job):
    cmp = job.get("/api/compare", params=_p(job)).json()
    im = _png(job.get("/api/export/bar", params=_p(job))).convert("RGB")
    seen = {px for _, px in im.getcolors(maxcolors=1 << 20)}
    for c in cmp["classes"]:
        if c["to"]["pixels"]:
            assert tuple(c["color"][:3]) in seen, c["name"]


def test_charts_are_built_from_the_compare_result_alone(job):
    cmp = job.get("/api/compare", params=_p(job)).json()
    info = {"area": "field"}
    assert export.build_bar_chart(info, cmp).startswith(PNG)
    assert export.build_flow_chart(info, cmp).startswith(PNG)
    assert export.chart_title(cmp, "field") == f"field: {cmp['from']['label']} to {cmp['to']['label']}"


def test_flow_chart_with_changing_classes_and_vanishing_class(job):
    arr = np.full((40, 60), 255, np.uint8)
    arr[5:25, 5:35] = 3
    arr[20:25, 30:35] = 0
    write_class(job.folder / "field_202104_class.tif", extra=(slice(5, 12), slice(5, 12)))
    cmp = job.get("/api/compare", params=_p(job)).json()
    assert cmp["transitions"]["available"]
    assert export.build_flow_chart({"area": "field"}, cmp).startswith(PNG)


def test_different_grids_flow_unavailable_bars_still_work(job):
    write(job.folder / "field_202104_class.tif", np.ones((10, 10)), origin=(800000.0, 3600000.0))
    r = job.get("/api/export/flow", params=_p(job))
    assert r.status_code == 422 and "grid" in r.json()["detail"]
    _png(job.get("/api/export/bar", params=_p(job)))
    cmp = job.get("/api/compare", params=_p(job)).json()
    with pytest.raises(ValueError):
        export.build_flow_chart({"area": "field"}, cmp)


def test_bad_requests_are_refused(job):
    for route in ("bar", "flow"):
        r = job.get(f"/api/export/{route}", params={"a": "/etc/passwd", "b": "/etc/hosts"})
        assert r.status_code in (403, 404, 422)
