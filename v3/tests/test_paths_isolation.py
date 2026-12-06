"""v3 has its own storage selection and never writes into gazit's data folder or landcover_usage."""
import pytest
import yaml

from landcover_v3 import paths
from landcover_v3.storage import KINDS, STORAGE_ENV


def test_default_storage_is_local_under_v3_data(monkeypatch, tmp_path):
    monkeypatch.delenv(STORAGE_ENV, raising=False)
    monkeypatch.chdir(tmp_path)  # no stray .env
    ref = paths.composite_path("36RUV", 2026, 1)
    assert ref.local_path() == paths.V3_ROOT / "data" / "composites" / "36RUV" / "36RUV_202601.tif"
    assert paths.storage().resolved_cache_root == paths.V3_ROOT / ".cache" / "landcover_v3"


def test_old_storage_variable_is_ignored(monkeypatch, tmp_path):
    monkeypatch.delenv(STORAGE_ENV, raising=False)
    monkeypatch.setenv("LANDCOVER_STORAGE", str(tmp_path / "old.yaml"))  # v1/v2's variable
    monkeypatch.chdir(tmp_path)
    assert paths.composite_path("36RUV", 2026, 1).local_path().is_relative_to(paths.V3_ROOT / "data")


def _write(tmp_path, root):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({"backends": {"d": {"type": "local", "root": str(root)}},
                                 "artifacts": {k: "d" for k in KINDS}}))
    return p


@pytest.mark.parametrize("root", [paths.LEGACY_DATA_ROOT, paths.LEGACY_DATA_ROOT / "composites",
                                  "/somewhere/landcover_usage/data"])
def test_refuses_the_old_data_locations(monkeypatch, tmp_path, root):
    monkeypatch.setenv(STORAGE_ENV, str(_write(tmp_path, root)))
    with pytest.raises(paths.ForbiddenStorage):
        paths.storage()


def test_allows_other_local_roots(monkeypatch, tmp_path):
    monkeypatch.setenv(STORAGE_ENV, str(_write(tmp_path, tmp_path / "mine")))
    assert paths.composite_path("36RUV", 2026, 1).local_path().is_relative_to(tmp_path / "mine")


def test_refuses_a_cache_inside_the_old_data_folder(monkeypatch, tmp_path):
    p = _write(tmp_path, tmp_path / "mine")
    cfg = yaml.safe_load(p.read_text())
    cfg["cache_root"] = str(paths.LEGACY_DATA_ROOT / ".cache")
    p.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv(STORAGE_ENV, str(p))
    with pytest.raises(paths.ForbiddenStorage, match="cache_root"):
        paths.storage()
