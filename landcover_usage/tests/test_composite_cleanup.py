from landcover.composite_io import delete_month_composites
from landcover.paths import composite_path, composite_stats_path


def test_deletes_composite_and_sidecars_but_keeps_stats(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_DATA", str(tmp_path))
    tif = composite_path("36RUV", 2024, 1)
    tif.parent.mkdir(parents=True)
    tif.write_bytes(b"x" * 10)
    tif.with_suffix(".png").write_bytes(b"png")
    composite_stats_path("36RUV", 2024, 1).write_text("{}")
    other_month = composite_path("36RUV", 2024, 2)
    other_month.write_bytes(b"y")
    windowed = composite_path("36RUV", 2024, 1, (0, 0, 5, 5))
    windowed.write_bytes(b"w")

    gone = delete_month_composites(["36RUV", "36RVV"], 2024, 1)   # 36RVV has no folder: ignored

    assert sorted(p.name for p, _ in gone) == ["36RUV_202401.png", "36RUV_202401.tif"]
    assert sum(n for _, n in gone) == 13
    assert composite_stats_path("36RUV", 2024, 1).exists()
    assert other_month.exists() and windowed.exists()
    assert delete_month_composites(["36RUV"], 2024, 1) == []
