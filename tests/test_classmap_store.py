import json

import pytest
from shapely.geometry import Polygon

from landcover import classmap_store as S
from landcover.aoi import geometry_id
from landcover.paths import artifact

AOI = Polygon([(33.50, 31.50), (33.53, 31.50), (33.50, 31.53)])


def test_entry_path_for_unrefined_and_refined_models():
    gid = geometry_id(AOI)
    plain = S.entry_ref(AOI, "run1", None, 3)
    refined = S.entry_ref(AOI, "run1", "s2run", 3)
    assert plain.key == f"{gid}/v3/run1" and plain.kind == "classmaps"
    assert refined.key == f"{gid}/v3/run1__s2run"


def test_run_ids_are_taken_from_uris_and_refs():
    assert S.model_key("s3://b/landcover/runs/abc/", "file:///x/runs/def") == "abc__def"
    assert S.model_key(artifact("runs", "abc"), None) == "abc"


def _files(tmp_path):
    d = tmp_path / "made"
    d.mkdir(parents=True)
    files = {"class": d / "a_202403_class.tif", "quality": d / "a_202403_quality.tif",
             "stats": d / "a_202403.stats.json"}
    files["class"].write_bytes(b"class-bytes")
    files["quality"].write_bytes(b"quality-bytes")
    files["stats"].write_text(json.dumps({"pct_clean": 90.0}, indent=1))
    return files


def test_entry_without_stats_is_not_complete(tmp_path):
    entry = S.entry_ref(AOI, "r", None, 1)
    assert not S.is_complete(entry, 2024, 3)
    with (entry / "202403_class.tif").write() as p:
        p.write_bytes(b"x")
    assert not S.is_complete(entry, 2024, 3)


def test_publish_then_copy_roundtrips_bytes_under_job_names(tmp_path):
    entry = S.entry_ref(AOI, "r", None, 1)
    files = _files(tmp_path)
    S.publish(entry, AOI, 2024, 3, files.values())
    assert S.is_complete(entry, 2024, 3) and not S.is_complete(entry, 2024, 4)
    out = tmp_path / "job"
    out.mkdir()
    copied = S.copy_entry(entry, 2024, 3, out, "other")
    assert sorted(p.name for p in copied) == ["other_202403.stats.json", "other_202403_class.tif",
                                              "other_202403_quality.tif"]
    for src in files.values():
        dest = out / src.name.replace("a_", "other_")
        assert dest.read_bytes() == src.read_bytes()


def test_aoi_geojson_sits_in_the_area_folder_and_is_written_once(tmp_path):
    entry = S.entry_ref(AOI, "r", None, 1)
    S.publish(entry, AOI, 2024, 3, _files(tmp_path).values())
    aoi_ref = S.area_ref(AOI) / "aoi.geojson"
    first = aoi_ref.read_text()
    assert json.loads(first)["geometry"]["type"] == "Polygon"
    S.publish(entry, AOI.buffer(0.001), 2024, 3, _files(tmp_path / "again").values())
    assert aoi_ref.read_text() == first


def test_manifest_follows_the_new_names_on_copy(tmp_path):
    entry = S.entry_ref(AOI, "r", "s2", 1)
    files = _files(tmp_path)
    man = files["class"].with_suffix(".json")
    man.write_text(json.dumps({"class_map": "a_202403_class.tif", "quality": "a_202403_quality.tif",
                               "classes": {"4": "building"}}, indent=2))
    S.publish(entry, AOI, 2024, 3, list(files.values()) + [man])
    out = tmp_path / "job"
    out.mkdir()
    S.copy_entry(entry, 2024, 3, out, "b")
    meta = json.loads((out / "b_202403_class.json").read_text())
    assert meta["class_map"] == "b_202403_class.tif" and meta["quality"] == "b_202403_quality.tif"
    assert meta["classes"] == {"4": "building"}


def test_an_interrupted_publish_leaves_no_complete_entry(tmp_path):
    entry = S.entry_ref(AOI, "r", None, 1)
    files = _files(tmp_path)
    files["quality"].unlink()       # the publish dies before reaching the stats file
    with pytest.raises(FileNotFoundError):
        S.publish(entry, AOI, 2024, 3, files.values())
    assert not S.is_complete(entry, 2024, 3)


def test_republish_invalidates_the_entry_while_it_is_rewritten(tmp_path):
    entry = S.entry_ref(AOI, "r", None, 1)
    S.publish(entry, AOI, 2024, 3, _files(tmp_path / "one").values())
    broken = _files(tmp_path / "two")
    broken["class"].unlink()      # publishing a missing file fails after the entry was invalidated
    with pytest.raises(FileNotFoundError):
        S.publish(entry, AOI, 2024, 3, broken.values())
    assert not S.is_complete(entry, 2024, 3)


def test_stats_is_copied_last_and_a_damaged_entry_copies_nothing(tmp_path):
    entry = S.entry_ref(AOI, "r", None, 1)
    S.publish(entry, AOI, 2024, 3, _files(tmp_path).values())
    out = tmp_path / "job"
    assert S.copy_entry(entry, 2024, 3, out, "n")[-1].name == "n_202403.stats.json"
    (entry / "202403_class.tif").delete()
    other = tmp_path / "job2"
    with pytest.raises(FileNotFoundError):
        S.copy_entry(entry, 2024, 3, other, "n")
    assert not other.exists() or not list(other.iterdir())


def test_manifest_names_survive_an_area_name_that_looks_like_a_month(tmp_path):
    entry = S.entry_ref(AOI, "r", "s2", 1)
    files = _files(tmp_path)
    man = files["class"].with_suffix(".json")
    man.write_text(json.dumps({"class_map": "a_202403_class.tif", "quality": "a_202403_quality.tif"}, indent=2))
    S.publish(entry, AOI, 2024, 3, list(files.values()) + [man])
    S.copy_entry(entry, 2024, 3, tmp_path / "job", "site_202401_b")
    meta = json.loads((tmp_path / "job" / "site_202401_b_202403_class.json").read_text())
    assert meta["class_map"] == "site_202401_b_202403_class.tif"
