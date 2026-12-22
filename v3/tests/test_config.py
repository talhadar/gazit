from pathlib import Path

import pytest
import yaml

from landcover_v3.config import Config, load_config, parse_month

V3_YAML = Path(__file__).resolve().parents[1] / "configs" / "v3.yaml"
V1_YAML = Path(__file__).resolve().parents[2] / "configs" / "v1.yaml"


def cfg_dict(**over):
    d = yaml.safe_load(V3_YAML.read_text())
    d.update(over)
    return d


def test_shipped_config_covers_16_tiles_by_12_months_plus_gaza():
    cfg = load_config(V3_YAML)
    assert len(cfg.tiles.train) == 13 and len(cfg.tiles.holdout) == 3 and cfg.tiles.gaza == ["36RXV"]
    assert cfg.window.months()[0] == (2025, 12) and cfg.window.months()[-1] == (2026, 11)
    assert len(cfg.window.months()) == 12 and cfg.window.years() == [2025, 2026]
    assert len(cfg.tile_months()) == 17 * 12


def test_compositing_rules_equal_todays():
    """Same SCL classes and dilation as v1/v2 (read from the v1 config file, not imported)."""
    today = yaml.safe_load(V1_YAML.read_text())["compositing"]
    assert load_config(V3_YAML).compositing.model_dump() == today


def test_tile_months_selection_and_errors():
    cfg = load_config(V3_YAML)
    assert cfg.tile_months(["36RXV"], [(2026, 1), (2025, 12)]) == [("36RXV", 2025, 12), ("36RXV", 2026, 1)]
    with pytest.raises(ValueError, match="outside the window"):
        cfg.tile_months(None, [(2026, 12)])
    with pytest.raises(ValueError, match="not in the config"):
        cfg.tile_months(["36QVL", "30UXX"])


def test_rejects_unknown_tile_and_overlap():
    with pytest.raises(ValueError, match="tile grid"):
        Config.model_validate(cfg_dict(tiles={"train": ["30UXX"], "holdout": []}))
    with pytest.raises(ValueError, match="both train and holdout"):
        Config.model_validate(cfg_dict(tiles={"train": ["36RUV"], "holdout": ["36RUV"]}))


@pytest.mark.parametrize("removed", ["36SXD", "36SXC"])
def test_rejects_pruned_tile_but_allows_coastal_neighbor(removed):
    with pytest.raises(ValueError, match=f"{removed}.*not in the tile grid"):
        Config.model_validate(cfg_dict(tiles={"train": [removed], "holdout": []}))
    coastal = Config.model_validate(cfg_dict(tiles={"train": ["36SXB"], "holdout": []}))
    assert coastal.tiles.all == ["36SXB"]


def test_hash_changes_with_compositing():
    a = load_config(V3_YAML)
    d = cfg_dict()
    d["compositing"]["dilation_px_20m"] = 3
    assert Config.model_validate(d).hash() != a.hash() == load_config(V3_YAML).hash()


def test_parse_month():
    assert parse_month("2026-01") == (2026, 1)
    for bad in ("2026-13", "2026-1", "26-01"):
        with pytest.raises(ValueError):
            parse_month(bad)
