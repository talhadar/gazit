import pytest

from landcover.composite_check import assign_month_sets, check_composites, report, required_composites
from landcover.config import load_config
from landcover.paths import composite_path

from pathlib import Path

CFG = Path(__file__).resolve().parent.parent / "configs" / "v1.yaml"


@pytest.fixture
def cfg():
    return load_config(CFG)


def test_month_sets_balanced_and_deterministic(cfg):
    a = assign_month_sets(cfg.tiles.train, 42)
    assert a == assign_month_sets(cfg.tiles.train, 42)
    sizes = sorted(sum(1 for v in a.values() if v == s) for s in set(a.values()))
    assert sizes == [4, 4, 5]


def test_required_counts(cfg, storage_yaml):
    req = required_composites(cfg)
    assert len(req["phase"]) == 52 and len(req["holdout"]) == 36 and len(req["gaza"]) == 24


def test_check_reports_missing_then_ok(cfg, storage_yaml):
    res = check_composites(cfg)
    assert not res.ok and len(res.missing["phase"]) == 52
    assert "0/52" in report(res)
    for items in required_composites(cfg).values():
        for t, y, m in items:
            ref = composite_path(t, y, m)
            ref.write_text("x")
    assert check_composites(cfg).ok
