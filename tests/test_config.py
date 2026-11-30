from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from landcover.cli import build_parser, main
from landcover.config import Config, load_config

CFG = Path(__file__).parent.parent / "configs" / "v1.yaml"


def raw():
    return yaml.safe_load(CFG.read_text())


def test_loads_and_year_is_parameter():
    cfg = load_config(CFG)
    assert cfg.year == 2021 and len(cfg.tiles.train) == 13 and len(cfg.tiles.holdout) == 3


def test_hash_stable_and_order_independent():
    a = Config.model_validate(raw())
    r = raw()
    r = dict(reversed(list(r.items())))
    b = Config.model_validate(r)
    assert a.hash() == b.hash() == load_config(CFG).hash()


def test_hash_changes_with_content():
    r = raw()
    r["sampling"]["seed"] = 1
    assert Config.model_validate(r).hash() != load_config(CFG).hash()


@pytest.mark.parametrize("mutate", [
    lambda r: r["tiles"]["holdout"].append("36RUV"),
    lambda r: r["tiles"]["train"].append("bad"),
    lambda r: r["compositing"]["scl_valid"].append(3),
    lambda r: r["model"].update(backend="sklearn"),
    lambda r: r.update(unknown=1),
    lambda r: r["sampling"].update(per_class_per_tile=0),
])
def test_invalid_config_rejected(mutate):
    r = raw()
    mutate(r)
    with pytest.raises(ValidationError):
        Config.model_validate(r)


def test_cli_help_lists_subcommands(capsys):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--help"])
    out = capsys.readouterr().out
    for c in ["search", "composite", "labels", "sample", "train", "evaluate", "predict"]:
        assert c in out


def test_cli_accepts_tiles_year_config():
    assert main(["search", "-c", str(CFG), "-t", "40RCN", "-y", "2022"]) == 0


def test_cli_rejects_bad_config(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("year: 1\n")
    assert main(["train", "-c", str(bad)]) == 2


def test_cli_fails_fast_without_storage_config(monkeypatch, capsys, tmp_path):
    from landcover.cli import main
    monkeypatch.delenv("LANDCOVER_STORAGE", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    rc = main(["search", "-c", str(__import__("pathlib").Path(__file__).parent.parent / "configs" / "v1.yaml")])
    assert rc == 2 and "storage" in capsys.readouterr().err.lower()
