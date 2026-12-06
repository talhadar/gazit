"""End to end: `composites build` for one tile-month, then `composites check` reports it valid."""
from dataclasses import replace

import boto3
import pytest
import yaml
from moto import mock_aws

from landcover_v3 import cli
from landcover_v3.paths import composite_path
from landcover_v3.storage import KINDS
from tests.test_composite_io import DirFetcher, data, make_scene  # noqa: F401


@pytest.fixture
def fake_cdse(data, monkeypatch):
    """Scenes and band files served from disk instead of the CDSE catalogue / S3."""
    src = data / "src"
    scene = replace(make_scene(src, "A", 3, 4, 3000), datetime="2026-01-03T08:00:00Z")
    fetcher = DirFetcher(src)
    lookups = []

    def get_scene_table(tile, year, **kw):
        lookups.append((tile, year))
        return [scene] if (tile, year) == ("36RUV", 2026) else []

    monkeypatch.setattr("landcover_v3.search.get_scene_table", get_scene_table)
    monkeypatch.setattr("landcover_v3.credentials.load_credentials", lambda profile=None: None)
    monkeypatch.setattr("landcover_v3.s3fetch.S3Fetcher", lambda creds=None: fetcher)
    fetcher.lookups = lookups
    return fetcher


ARGS = ["composites", "{}", "--tile", "36RUV", "--month", "2026-01"]


def run(action, *extra):
    return cli.main([a.format(action) for a in ARGS] + list(extra))


def test_build_then_check_one_tile_month(fake_cdse, capsys):
    assert run("check") == 1
    assert "missing 36RUV 2026-01" in capsys.readouterr().out
    assert run("build") == 0
    assert composite_path("36RUV", 2026, 1).exists()
    assert run("check") == 0
    assert "1/1 composites present and valid" in capsys.readouterr().out


def test_second_build_does_no_work(fake_cdse):
    assert run("build") == 0
    fake_cdse.calls.clear()
    fake_cdse.lookups.clear()
    assert run("build") == 0
    assert fake_cdse.calls == [] and fake_cdse.lookups == []


def test_check_lists_every_missing_tile_month_of_the_window(capsys):
    assert cli.main(["composites", "check", "--tile", "36RXV"]) == 1
    out = capsys.readouterr().out
    assert "0/12 composites present and valid" in out
    assert "missing 36RXV 2025-12" in out and "missing 36RXV 2026-11" in out


def test_bad_selection_is_a_usage_error(capsys):
    assert cli.main(["composites", "check", "--month", "2026-12"]) == 2
    assert "outside the window" in capsys.readouterr().err


def test_storage_flag_selects_the_config(fake_cdse, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    cfg = {"backends": {"d": {"type": "local", "root": "store2"}}, "artifacts": {k: "d" for k in KINDS}}
    (other / "s.yaml").write_text(yaml.safe_dump(cfg))
    assert cli.main(["--storage", str(other / "s.yaml"), "composites", "build", "--tile", "36RUV",
                     "--month", "2026-01"]) == 0
    assert (other / "store2" / "composites" / "36RUV" / "36RUV_202601.tif").exists()


@mock_aws
def test_composites_on_s3(fake_cdse, tmp_path, monkeypatch, capsys):
    """Composites routed to an S3 bucket (moto): build writes there, check finds them."""
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("LANDCOVER_S3_ACCESS_KEY", "k")
    monkeypatch.setenv("LANDCOVER_S3_SECRET_KEY", "s")
    boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="v3-test")
    cfg = {"backends": {"d": {"type": "local", "root": "store"},
                        "cloud": {"type": "s3", "bucket": "v3-test", "prefix": "v3"}},
           "artifacts": {**{k: "d" for k in KINDS}, "composites": "cloud"}}
    path = tmp_path / "s3cfg" / "s.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("LANDCOVER_V3_STORAGE", str(path))
    assert run("build") == 0
    keys = [o["Key"] for o in boto3.client("s3", region_name="us-east-1")
            .list_objects_v2(Bucket="v3-test")["Contents"]]
    assert "v3/composites/36RUV/36RUV_202601.tif" in keys
    assert run("check") == 0
    assert "1/1 composites present and valid" in capsys.readouterr().out
