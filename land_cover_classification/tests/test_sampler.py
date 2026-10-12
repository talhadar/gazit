import numpy as np
import pytest

from landcover.config import SamplerConfig, SubregionSpec
from landcover.regions import country_of, near_country
from landcover.sampler import HELDOUT, assign_splits, build_plan, read_plan, write_plan

SUBREGIONS = (
    SubregionSpec("nile", (29.0, 22.0, 34.0, 31.8), 12),
    SubregionSpec("levant", (34.0, 29.2, 39.0, 36.6), 12),
    SubregionSpec("mesopotamia", (39.0, 29.0, 48.5, 37.2), 12),
    SubregionSpec("turkey", (26.0, 36.0, 45.0, 42.0), 12),
    SubregionSpec("iran", (44.0, 25.0, 63.0, 40.0), 12),
    SubregionSpec("arabia", (34.0, 12.0, 60.0, 32.5), 12),
    SubregionSpec("maghreb", (-18.0, 22.0, 25.0, 38.0), 12),
    SubregionSpec("sahel", (-18.0, 12.0, 38.0, 22.0), 12),
)


def sampler_config(**overrides) -> SamplerConfig:
    values = dict(
        extent=(-18.0, 12.0, 63.0, 42.0),
        plan_path="plan.json",
        subregions=SUBREGIONS,
        heldout_country="TN",
        heldout_chips=10,
        heldout_buffer_deg=0.25,
        block_deg=2.0,
        split_fractions=(0.70, 0.15, 0.15),
        candidate_oversample=12,
        min_separation_deg=0.05,
        min_land_fraction=0.9,
        weight_floor=0.05,
        weight_agricultural=2.0,
        weight_built_up=6.0,
        weight_water=3.0,
    )
    values.update(overrides)
    return SamplerConfig(**values)


def fake_fractions(lon, lat):
    """Mostly desert, some cropland / city / water; none over a patch of 'sea'."""
    if 36.0 < lon < 38.5 and 18.0 < lat < 25.0:
        return None
    u = np.random.default_rng(int(abs(lon) * 1e4) * 7919 + int(abs(lat) * 1e4)).uniform()
    if u < 0.70:
        return (1.0, 0.0, 0.0, 0.0)
    if u < 0.85:
        return (0.3, 0.6, 0.05, 0.05)
    if u < 0.95:
        return (0.6, 0.0, 0.4, 0.0)
    return (0.4, 0.0, 0.0, 0.6)


@pytest.fixture(scope="module")
def plan():
    return build_plan(sampler_config(), seed=7, fractions_fn=fake_fractions)


def test_same_seed_gives_identical_plan(plan):
    again = build_plan(sampler_config(), seed=7, fractions_fn=fake_fractions)
    assert again.chips == plan.chips
    assert again.summary == plan.summary


def test_different_seed_gives_different_plan(plan):
    other = build_plan(sampler_config(), seed=8, fractions_fn=fake_fractions)
    assert [(c.lon, c.lat) for c in other.chips] != [(c.lon, c.lat) for c in plan.chips]


def test_every_chip_is_on_land_inside_the_extent_with_metadata(plan):
    cfg = sampler_config()
    for c in plan.chips:
        assert cfg.extent[0] <= c.lon <= cfg.extent[2]
        assert cfg.extent[1] <= c.lat <= cfg.extent[3]
        assert fake_fractions(c.lon, c.lat) is not None
        assert country_of(c.lon, c.lat) == c.country
        assert c.subregion and c.country
        assert c.split in {"train", "val", "test", HELDOUT}
        assert c.block_id == f"{int(c.lon // 2)}_{int(c.lat // 2)}"
    assert len({c.id for c in plan.chips}) == len(plan.chips)


def test_tunisia_is_held_out_and_never_in_train_or_val(plan):
    tunisian = [c for c in plan.chips if c.country == "TN"]
    assert len(tunisian) == 10
    assert all(c.split == HELDOUT for c in tunisian)
    assert all(c.country == "TN" for c in plan.chips if c.split == HELDOUT)
    for c in plan.chips:
        if c.country != "TN":
            assert not near_country(c.lon, c.lat, "TN", 0.25)


def test_all_chips_of_a_block_share_a_split(plan):
    splits = {}
    for c in plan.chips:
        if c.split != HELDOUT:
            assert splits.setdefault(c.block_id, c.split) == c.split


def test_block_splits_follow_the_configured_ratio():
    split_of = assign_splits((-18.0, 12.0, 63.0, 42.0), 2.0, (0.7, 0.15, 0.15), seed=1)
    values = list(split_of.values())
    shares = {s: values.count(s) / len(values) for s in ("train", "val", "test")}
    assert shares == pytest.approx({"train": 0.7, "val": 0.15, "test": 0.15}, abs=0.01)


def test_counts_match_configured_strata(plan):
    for spec in SUBREGIONS:
        regular = [c for c in plan.chips if c.subregion == spec.name and c.country != "TN"]
        assert len(regular) == spec.chips
    assert plan.summary["strata"]["maghreb"] == {"target": 12, "planned": 12}
    assert len(plan.chips) == 8 * 12 + 10


def test_rare_classes_are_oversampled_versus_uniform(plan):
    fractions = plan.summary["class_fractions"]
    for rare in ("Agricultural", "Built-up", "Water"):
        assert fractions["planned"][rare] > 1.5 * fractions["uniform"][rare]
    assert fractions["planned"]["Other"] < fractions["uniform"]["Other"]


def test_chips_keep_their_distance(plan):
    xy = np.array([(c.lon, c.lat) for c in plan.chips])
    for i in range(len(xy)):
        near = np.abs(xy - xy[i]).max(axis=1) < 0.05
        assert near.sum() == 1


def test_plan_roundtrips_through_json(plan, tmp_path):
    write_plan(plan, tmp_path / "plan.json")
    again = read_plan(tmp_path / "plan.json")
    assert again.chips == plan.chips
    assert again.summary == plan.summary


def test_country_outlines_label_known_cities():
    cities = {
        "TN": [(10.18, 36.80), (10.10, 35.68), (10.0, 33.9)],  # Tunis, Kairouan, Gabes
        "DZ": [(3.06, 36.75), (6.6, 36.4), (5.4, 27.0)],
        "MA": [(-7.6, 33.6), (-8.0, 31.63), (-15.8, 23.7)],
        "LY": [(13.2, 32.9), (21.0, 29.0)],
        "EG": [(31.2, 30.0), (32.9, 24.1), (32.65, 25.7)],
        "SD": [(32.5, 15.6)],
        "TR": [(32.85, 39.9), (29.0, 41.0), (37.0, 37.0)],
        "SY": [(36.3, 33.5), (37.2, 36.2)],
        "LB": [(35.5, 33.9)],
        "IL": [(35.2, 31.8), (34.8, 32.1)],
        "JO": [(35.93, 31.95)],
        "IQ": [(44.4, 33.3), (47.8, 30.5)],
        "SA": [(46.7, 24.7), (39.2, 21.5)],
        "IR": [(51.4, 35.7), (52.5, 29.6)],
        "YE": [(44.2, 15.35)],
        "OM": [(58.4, 23.6)],
    }
    for code, points in cities.items():
        for lon, lat in points:
            assert country_of(lon, lat) == code, (code, lon, lat)
    assert country_of(5.0, 40.0) is None  # Mediterranean
