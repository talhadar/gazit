import hashlib
from pathlib import Path

import numpy as np
import pytest
import rasterio
import responses
import yaml

from landcover_v3 import cli, labels, osm
from landcover_v3.config import Config, Osm, load_config
from landcover_v3.paths import label_meta_path, label_path, label_preview_path, osm_extract_path
from tests.conftest import local
from tests.osm_fixture import BUILDINGS_COUNTED, BUILDINGS_PARTIAL, HOUSE, square, write_composite, write_pbf

CONFIG = Path(__file__).parent.parent / "configs" / "v3.yaml"
URL = "https://download.geofabrik.de/asia/jordan/jordan-261201.osm.pbf"


def make_cfg(tmp_path, **osm_kw) -> tuple[Config, Path]:
    raw = yaml.safe_load(CONFIG.read_text())
    raw["osm"] = {"date": "2026-12-01", "regions": ["asia/jordan"], **osm_kw}
    path = tmp_path / "v3.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path), path


def pbf_bytes(tmp_path, buildings) -> bytes:
    p = tmp_path / "fx" / "x.osm.pbf"
    write_pbf(p, buildings)
    return p.read_bytes()


def serve(body: bytes, md5: str | None = None, url: str = URL):
    responses.add(responses.GET, url, body=body)
    if md5 is None:
        md5 = hashlib.md5(body).hexdigest()  # noqa: S324
    responses.add(responses.GET, url + ".md5", body=f"{md5}  jordan-261201.osm.pbf\n")


@pytest.fixture
def cfg_path(tmp_path):
    return make_cfg(tmp_path)


@responses.activate
def test_fetch_pins_extract_and_does_not_download_again(tmp_path):
    cfg, _ = make_cfg(tmp_path)
    body = pbf_bytes(tmp_path, [HOUSE])
    serve(body)
    (e,) = osm.fetch_extracts(cfg)
    assert (e.region, e.date, e.sha256) == ("asia/jordan", "2026-12-01", hashlib.sha256(body).hexdigest())
    assert local(osm_extract_path("asia/jordan", "2026-12-01")).read_bytes() == body
    manifest = osm.pinned_extracts(cfg)
    assert manifest == [e]
    n = len(responses.calls)
    assert osm.fetch_extracts(cfg) == [e]
    assert len(responses.calls) == n  # nothing requested at all


@responses.activate
def test_fetch_rejects_a_corrupt_download_and_pins_nothing(tmp_path):
    cfg, _ = make_cfg(tmp_path)
    serve(pbf_bytes(tmp_path, [HOUSE]), md5="0" * 32)
    with pytest.raises(RuntimeError, match="md5"):
        osm.fetch_extracts(cfg)
    assert not osm_extract_path("asia/jordan", "2026-12-01").exists()
    with pytest.raises(osm.ExtractsNotFetched):
        osm.pinned_extracts(cfg)


def test_fingerprint_changes_with_extract_date_checksum_and_rules(tmp_path):
    cfg, _ = make_cfg(tmp_path)
    e = osm.Extract("asia/jordan", "2026-12-01", "a" * 64)
    base = labels.label_fingerprint(cfg, [e])
    assert labels.label_fingerprint(cfg, [e]) == base
    assert labels.label_fingerprint(cfg, [osm.Extract("asia/jordan", "2026-12-02", "a" * 64)]) != base
    assert labels.label_fingerprint(cfg, [osm.Extract("asia/jordan", "2026-12-01", "b" * 64)]) != base
    rule = cfg.labels.building.model_copy(update={"min_coverage": 0.6})
    other = cfg.model_copy(update={"labels": cfg.labels.model_copy(update={"building": rule})})
    assert labels.label_fingerprint(other, [e]) != base


@responses.activate
def test_buildings_are_parsed_once_and_cached_per_tile(tmp_path, monkeypatch):
    cfg, _ = make_cfg(tmp_path)
    serve(pbf_bytes(tmp_path, [HOUSE, ("ruins", square(20, 20, 22, 22)), ("no", square(25, 25, 27, 27)),
                               ("construction", square(5, 5, 7, 7)), ("yes", square(1, 1, 3, 3))]))
    osm.fetch_extracts(cfg)
    calls = []
    real = osm.parse_buildings
    monkeypatch.setattr(osm, "parse_buildings", lambda *a, **k: calls.append(1) or real(*a, **k))
    geoms = osm.tile_buildings(cfg, "36RUV")
    assert len(geoms) == 2          # house + yes; ruins/no/construction and the untagged way are excluded
    assert len(osm.tile_buildings(cfg, "36RUV")) == 2
    assert len(calls) == 1


@responses.activate
def test_changed_extract_invalidates_the_feature_cache(tmp_path, monkeypatch):
    cfg, _ = make_cfg(tmp_path)
    serve(pbf_bytes(tmp_path, [HOUSE]))
    osm.fetch_extracts(cfg)
    osm.tile_buildings(cfg, "36RUV")
    key_before = osm.buildings_key(cfg, osm.pinned_extracts(cfg))
    e2 = [osm.Extract("asia/jordan", "2026-12-01", "c" * 64)]
    assert osm.buildings_key(cfg, e2) != key_before


def test_classify_applies_threshold_and_marks_partial_pixels():
    default = Config.model_fields["labels"].default
    cov = np.array([[0.0, 0.01, 0.49], [0.5, 0.75, 1.0]], np.float32)
    assert labels.classify(cov, np.zeros_like(cov), np.zeros_like(cov), default.building,
                           default.other_human_made, default.agricultural).tolist() == [
        [labels.UNLABELLED, labels.PARTIAL, labels.PARTIAL], [labels.BUILDING] * 3]


@responses.activate
def test_labels_build_rasterises_buildings_with_supersampled_coverage(tmp_path):
    cfg, _ = make_cfg(tmp_path)
    serve(pbf_bytes(tmp_path, [HOUSE, ("ruins", square(20, 20, 24, 24))]))
    osm.fetch_extracts(cfg)
    write_composite()
    res = labels.build_tile_labels(cfg, "36RUV")
    assert (res.building_px, res.partial_px) == (BUILDINGS_COUNTED, BUILDINGS_PARTIAL)
    with rasterio.open(local(label_path("36RUV"))) as ds:
        lab, cov = ds.read(1), ds.read(2)
        assert ds.tags()["fingerprint"] == res.fingerprint
    assert (lab[10:13, 10:13] == labels.BUILDING).all()
    assert lab[13, 13] == labels.PARTIAL and cov[13, 13] == 6        # 1/16 of the pixel
    assert cov[10, 10] == 56 and lab[10, 10] == labels.BUILDING      # 9/16 >= 0.5
    assert (lab[20:24, 20:24] == labels.UNLABELLED).all()            # ruins
    assert (lab == labels.BUILDING).sum() == BUILDINGS_COUNTED
    assert label_meta_path("36RUV").read_json()["fingerprint"] == res.fingerprint
    assert label_preview_path("36RUV").exists()
    with rasterio.open(local(label_preview_path("36RUV"))) as png:
        assert png.count == 3


@responses.activate
def test_labels_build_is_idempotent_and_follows_the_fingerprint(tmp_path):
    cfg, _ = make_cfg(tmp_path)
    serve(pbf_bytes(tmp_path, [HOUSE]))
    osm.fetch_extracts(cfg)
    write_composite()
    first = labels.build_tile_labels(cfg, "36RUV")
    assert not first.skipped and labels.build_tile_labels(cfg, "36RUV").skipped
    rule = cfg.labels.building.model_copy(update={"min_coverage": 0.6})
    stricter = cfg.model_copy(update={"labels": cfg.labels.model_copy(update={"building": rule})})
    again = labels.build_tile_labels(stricter, "36RUV")
    assert not again.skipped and again.fingerprint != first.fingerprint
    assert again.building_px == 8        # the 0.5625 corner pixel (10, 10) no longer counts


def test_build_without_a_composite_names_the_problem(tmp_path):
    cfg, _ = make_cfg(tmp_path)
    with pytest.raises(FileNotFoundError, match="no composite"):
        labels.tile_grid("36RUV", cfg)


@responses.activate
def test_cli_osm_fetch_then_labels_build(tmp_path, capsys):
    _, path = make_cfg(tmp_path)
    serve(pbf_bytes(tmp_path, [HOUSE]))
    write_composite()
    assert cli.main(["labels", "build", "-c", str(path), "--tile", "36RUV"]) == 2   # extracts not pinned yet
    assert "osm fetch" in capsys.readouterr().err
    assert cli.main(["osm", "fetch", "-c", str(path)]) == 0
    assert "asia/jordan 2026-12-01 sha256=" in capsys.readouterr().out
    assert cli.main(["labels", "build", "-c", str(path), "--tile", "36RUV"]) == 0
    assert f"36RUV: {BUILDINGS_COUNTED} building px, {BUILDINGS_PARTIAL} partial px" in capsys.readouterr().out
    assert label_preview_path("36RUV").exists()
    assert cli.main(["labels", "build", "-c", str(path), "--tile", "36RUV"]) == 0
    assert "36RUV: up to date" in capsys.readouterr().out


def test_osm_config_validation():
    with pytest.raises(ValueError):
        Osm(date="Dec 1", regions=[])
    with pytest.raises(ValueError):
        Osm(regions=["jordan"])
