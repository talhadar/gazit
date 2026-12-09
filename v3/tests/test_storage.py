import pytest
import yaml

from landcover_v3.config import Config
from landcover_v3.storage import (KINDS, InvalidKey, StorageNotConfigured, load_storage, Ref)
from tests.conftest import write_local_storage_yaml


def _write(tmp_path, cfg):
    p = tmp_path / "s" / "storage.yaml"
    p.parent.mkdir(exist_ok=True)
    p.write_text(yaml.safe_dump(cfg))
    return p


def _cfg(**over):
    cfg = {"backends": {"a": {"type": "local", "root": "a"}, "b": {"type": "local", "root": "b"}},
           "artifacts": {k: "a" for k in KINDS}}
    cfg["artifacts"].update(over)
    return cfg


def test_loads_via_env_and_resolves_root_relative_to_config(storage_yaml):
    cfg = load_storage()
    ref = cfg.ref("composites", "T/x.tif")
    assert ref.uri == (storage_yaml.parent / "store" / "composites" / "T" / "x.tif").resolve().as_uri()


def test_fail_fast_without_config(monkeypatch, tmp_path):
    monkeypatch.delenv("LANDCOVER_V3_STORAGE", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(StorageNotConfigured, match="LANDCOVER_V3_STORAGE"):
        load_storage()


def test_explicit_path_beats_env(storage_yaml, tmp_path):
    other = write_local_storage_yaml(tmp_path / "other")
    assert load_storage(other).backends["local"].root == (tmp_path / "other" / "store").resolve()


def test_default_cache_root_next_to_config(storage_yaml):
    assert load_storage().cache_root == storage_yaml.parent.resolve() / ".cache" / "landcover_v3"


def test_rejects_unknown_kind_backend_and_missing_kind(tmp_path):
    with pytest.raises(ValueError, match="unknown artifact kinds"):
        load_storage(_write(tmp_path, _cfg(bogus="a")))
    with pytest.raises(ValueError, match="unknown backend"):
        load_storage(_write(tmp_path, _cfg(runs="nope")))
    cfg = _cfg()
    del cfg["artifacts"]["land"]
    with pytest.raises(ValueError, match="not configured"):
        load_storage(_write(tmp_path, cfg))


def test_rejects_same_and_overlapping_locations(tmp_path):
    with pytest.raises(ValueError, match="overlapping"):
        load_storage(_write(tmp_path, _cfg(runs={"backend": "a", "path": "predictions"})))
    with pytest.raises(ValueError, match="overlapping"):
        load_storage(_write(tmp_path, _cfg(runs={"backend": "a", "path": "predictions/sub"})))
    cfg = _cfg(runs="b")
    cfg["backends"]["b"]["root"] = "a"  # different backend name, same folder
    cfg["artifacts"]["runs"] = {"backend": "b", "path": "predictions"}
    with pytest.raises(ValueError, match="overlapping"):
        load_storage(_write(tmp_path, cfg))


def test_sub_path_and_separate_backends_are_accepted(tmp_path):
    cfg = load_storage(_write(tmp_path, _cfg(predictions={"backend": "b", "path": "delivery"})))
    assert cfg.ref("predictions", "x").uri.endswith("/b/delivery/x")


def test_rejects_unknown_fields(tmp_path):
    cfg = _cfg()
    cfg["surprise"] = 1
    with pytest.raises(ValueError):
        load_storage(_write(tmp_path, cfg))


def test_storage_settings_not_part_of_model_config():
    assert "storage" not in Config.model_fields


@pytest.mark.parametrize("key", ["/abs", "a/../b", "..", "a//b", "a\\b", "./a", "a/", ""])
def test_ref_rejects_bad_keys(storage_yaml, key):
    cfg = load_storage()
    with pytest.raises(InvalidKey):
        cfg.ref("runs", key) if key else (cfg.ref("runs") / key)


def test_ref_write_publishes_only_on_success(storage_yaml):
    ref = load_storage().ref("runs", "r1/model.txt")
    with pytest.raises(RuntimeError):
        with ref.write() as p:
            p.write_text("partial")
            raise RuntimeError("boom")
    assert not ref.exists()
    assert not list(ref.parent.list().objects)  # no leftover temp files

    with ref.write() as p:
        assert p.name.endswith("model.txt")
        p.write_text("done")
        assert not ref.exists()  # not visible until exit
    assert ref.read_text() == "done"


def test_ref_json_text_roundtrip_and_overwrite(storage_yaml):
    ref = load_storage().ref("jobs", "j/job.json")
    ref.write_json({"a": 1})
    assert ref.read_json() == {"a": 1}
    ref.write_json({"a": 2})
    assert ref.read_json() == {"a": 2}


def test_local_read_is_in_place_and_missing_raises(storage_yaml):
    ref = load_storage().ref("labels", "T/l.tif")
    with pytest.raises(FileNotFoundError):
        with ref.read():
            pass
    ref.write_text("x")
    with ref.read() as p:
        assert p == storage_yaml.parent / "store" / "labels" / "T" / "l.tif"


def test_put_if_absent_and_delete(storage_yaml):
    ref = load_storage().ref("runs", "r/.claim")
    assert ref.put_if_absent(b"1") is True
    assert ref.put_if_absent(b"2") is False
    assert ref.read_text() == "1"
    assert ref.delete() is True
    assert ref.delete() is False


def test_list_recursive_and_delimited(storage_yaml):
    cfg = load_storage()
    for k in ("p/a.txt", "p/sub/b.txt", "p/sub/c.txt", "q.txt"):
        cfg.ref("predictions", k).write_text("x")
    root = cfg.ref("predictions", "p")
    assert sorted(r.key for r in root.list().objects) == ["p/a.txt", "p/sub/b.txt", "p/sub/c.txt"]
    d = root.list(delimiter=True)
    assert [r.key for r in d.objects] == ["p/a.txt"]
    assert [r.key for r in d.prefixes] == ["p/sub"]
    assert cfg.ref("predictions", "nothing").list().objects == ()


def test_ref_derivation(storage_yaml):
    r = load_storage().ref("composites", "T/T_202101.tif")
    assert r.name == "T_202101.tif" and r.suffix == ".tif"
    assert r.with_suffix(".stats.json").key == "T/T_202101.stats.json"
    assert r.parent.key == "T" and (r.parent / "z").key == "T/z"
    assert r.sibling("o.tif").key == "T/o.tif"


def test_location_ref_from_local_path(tmp_path):
    ref = Ref.parse(tmp_path / "in" / "aoi.geojson")
    ref.write_text("{}")
    assert (tmp_path / "in" / "aoi.geojson").read_text() == "{}"
    with pytest.raises(NotImplementedError):
        Ref.parse("gs://bucket/key")


def test_folders_are_not_objects(storage_yaml):
    cfg = load_storage()
    cfg.ref("runs", "r1/model.txt").write_text("x")
    folder = cfg.ref("runs", "r1")
    assert not folder.exists()
    assert folder.delete() is False


def test_failed_publish_leaves_no_temp_file(storage_yaml):
    cfg = load_storage()
    cfg.ref("runs", "r1/model.txt").write_text("x")
    with pytest.raises(OSError):
        cfg.ref("runs", "r1").write_text("y")  # a folder sits at the destination
    assert [r.key for r in cfg.ref("runs", "r1").list().objects] == ["r1/model.txt"]


def test_classmaps_defaults_to_the_composites_backend_under_its_own_path(tmp_path):
    arts = {k: "a" for k in KINDS if k != "classmaps"}
    arts["composites"] = "b"
    cfg = load_storage(_write(tmp_path, {"backends": _cfg()["backends"], "artifacts": arts}))
    ref = cfg.ref("classmaps", "x/y.tif")
    assert ref.uri == (tmp_path / "s" / "b" / "classmaps" / "x" / "y.tif").resolve().as_uri()


def test_explicit_classmaps_entry_wins(tmp_path):
    cfg = load_storage(_write(tmp_path, _cfg(classmaps={"backend": "b", "path": "maps"})))
    assert cfg.ref("classmaps", "x.tif").uri == (tmp_path / "s" / "b" / "maps" / "x.tif").resolve().as_uri()
