"""End-to-end core flow on (moto-mocked) S3, compared against the all-local result."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import boto3
import numpy as np
import pyarrow.parquet as pq
import pytest
import rasterio
import yaml
from moto import mock_aws
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform

from landcover import evaluate as EV
from landcover import predict as P
from landcover import sample as S
from landcover import train as TR
from landcover.aoi import load_aoi
from landcover.config import load_config
from landcover.labels import EsriSource, Grid, build_labels, read_aligned
from landcover.paths import composite_path, label_path, prediction_path, storage
from landcover.runs import allocate_run, read_manifest
from landcover.storage import KINDS, STORAGE_ENV
from tests.conftest import write_local_storage_yaml

BUCKET = "e2e-bucket"
TILES = ["36RUV", "36SXA", "36RYV"]
HOLD = "40RCN"
YEAR, H = 2021, 40
TF = from_origin(500000, 3500000, 10, 10)
CRS32 = CRS.from_epsg(32636)
BASE = load_config(Path(__file__).parent.parent / "configs" / "v1.yaml")
CFG = BASE.model_copy(update={
    "sampling": BASE.sampling.model_copy(update={"per_class_per_tile": 60}),
    "model": BASE.model.model_copy(update={"tuning": BASE.model.tuning.model_copy(update={"n_trials": 0})})})


def write_s3_yaml(root: Path, name: str, artifacts: dict | None = None, cache: str = "cache") -> Path:
    """An S3 storage.yaml (all kinds on one moto bucket unless ``artifacts`` overrides some)."""
    cfg = {"backends": {"s3": {"type": "s3", "bucket": BUCKET, "prefix": "pfx"},
                        "local": {"type": "local", "root": "local"}},
           "artifacts": {**{k: "s3" for k in KINDS}, **(artifacts or {})},
           "cache_root": cache}
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def s3(tmp_path, monkeypatch):
    monkeypatch.setenv("LANDCOVER_S3_ACCESS_KEY", "test")
    monkeypatch.setenv("LANDCOVER_S3_SECRET_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def use(monkeypatch, path: Path) -> None:
    monkeypatch.setenv(STORAGE_ENV, str(path))


class Seq:  # in-process stand-in for the worker pool (moto does not reach subprocesses)
    def __init__(self, n, initializer, initargs): initializer(*initargs)
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def map(self, fn, it): return map(fn, it)


@pytest.fixture(autouse=True)
def in_process(monkeypatch):
    monkeypatch.setattr(P, "ProcessPoolExecutor", Seq)
    monkeypatch.setattr(EV, "build_labels", lambda *a, **k: None)


def _quadrants():
    cls = np.zeros((H, H), np.uint8)
    cls[:H // 2, H // 2:], cls[H // 2:, :H // 2], cls[H // 2:, H // 2:] = 1, 2, 3
    return cls


class Fake:
    def __init__(self, name, arr):
        self.name, self.arr = name, arr

    def read(self, tile, year, grid):
        return self.arr


def put_composites(tile: str) -> None:
    rng = np.random.default_rng(sum(map(ord, tile)))
    cls = _quadrants()
    for m in range(1, 13):
        stack = (rng.integers(100, 400, (7, H, H)) + cls.astype(int) * 700).astype(np.int16)
        stack[6] = 0
        with composite_path(tile, YEAR, m).write() as p, rasterio.open(
                p, "w", driver="GTiff", dtype="int16", count=7, height=H, width=H, crs=CRS32, transform=TF) as d:
            d.write(stack)


def label_sources():
    cls = _quadrants()
    wc = np.array([80, 40, 50, 60], np.uint8)[cls]
    es = np.array([1, 5, 7, 8], np.uint8)[cls]
    return [Fake("worldcover", wc), Fake("esri", es)]


def core_flow() -> dict:
    """composites -> labels -> sample -> train -> predict -> evaluate on the active storage."""
    for t in TILES + [HOLD]:
        put_composites(t)
    for t in TILES + [HOLD]:
        build_labels(t, YEAR, CFG, label_sources())
    cfg = CFG.model_copy(update={"tiles": CFG.tiles.model_copy(update={"train": TILES})})
    table = S.build_sample_table(TILES, YEAR, cfg)
    with table.read() as p:
        sample = pq.read_table(p).sort_by([("tile", "ascending"), ("row", "ascending"), ("col", "ascending")])
    run = TR.train_model(YEAR, cfg)
    P.predict_tile(HOLD, YEAR, cfg, run, block=32)
    with prediction_path(run, HOLD, YEAR).read() as p, rasterio.open(p) as d:
        pred = d.read(1)
    report = EV.evaluate([HOLD], YEAR, cfg, run).with_suffix(".json").read_json()
    man = read_manifest(run)
    with label_path(TILES[0], YEAR).read() as p, rasterio.open(p) as d:
        label = d.read(1)
    return {"sample": sample.to_pydict(), "pred": pred, "label": label,
            "weak": report["aggregate"]["weak_labels"]["accuracy"],
            "cv": man.get("cv_accuracy", man.get("cv", None)), "run": run, "report": report}


def test_core_flow_on_s3_matches_local(tmp_path, monkeypatch, s3):
    use(monkeypatch, write_local_storage_yaml(tmp_path / "loc"))
    local_res = core_flow()
    use(monkeypatch, write_s3_yaml(tmp_path / "s3cfg", "storage.yaml"))
    s3_res = core_flow()
    assert s3_res["run"].backend.__class__.__name__ == "S3Backend"
    keys = [o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET)["Contents"]]
    assert any(k.startswith("pfx/runs/") for k in keys) and any(k.startswith("pfx/composites/") for k in keys)
    assert (s3_res["label"] == local_res["label"]).all()
    assert s3_res["sample"] == local_res["sample"]
    assert (s3_res["pred"] == local_res["pred"]).all()
    assert s3_res["weak"] == local_res["weak"] > 0.9
    assert s3_res["report"]["aggregate"] == local_res["report"]["aggregate"]


def test_resume_after_crash_redoes_only_missing_outputs(tmp_path, monkeypatch, s3):
    use(monkeypatch, write_s3_yaml(tmp_path, "storage.yaml"))
    puts = []
    real_commit = type(composite_path("A", 1, 1).backend).commit_write

    def spy(self, staged, key):
        puts.append(key)
        return real_commit(self, staged, key)
    monkeypatch.setattr(type(composite_path("A", 1, 1).backend), "commit_write", spy)

    for t in TILES:
        put_composites(t)
        build_labels(t, YEAR, CFG, label_sources())
    cfg = CFG.model_copy(update={"tiles": CFG.tiles.model_copy(update={"train": TILES})})
    # crash while sampling the 2nd tile: the first part survives, the table is missing
    real_sample = S.sample_tile
    calls = []

    def crashing(tile, year, c):
        if len(calls) == 1:
            raise RuntimeError("killed")
        calls.append(tile)
        return real_sample(tile, year, c)
    monkeypatch.setattr(S, "sample_tile", crashing)
    with pytest.raises(RuntimeError):
        S.build_sample_table(TILES, YEAR, cfg)
    monkeypatch.setattr(S, "sample_tile", real_sample)
    puts.clear()
    S.build_sample_table(TILES, YEAR, cfg)
    parts = [k for k in puts if "/parts/" in k]
    assert len(parts) == 2 and not any(TILES[0] in k for k in parts)  # only the missing parts were redone
    assert sum(k.endswith(".parquet") and "/parts/" not in k for k in puts) == 1


def test_force_on_another_machine_invalidates_stale_cache(tmp_path, monkeypatch, s3):
    a = write_s3_yaml(tmp_path / "a", "storage.yaml", cache="cache_a")
    b = write_s3_yaml(tmp_path / "b", "storage.yaml", cache="cache_b")
    use(monkeypatch, a)
    put_composites(TILES[0])
    build_labels(TILES[0], YEAR, CFG, label_sources())
    with label_path(TILES[0], YEAR).read() as p, rasterio.open(p) as d:
        before = d.read(1)  # machine A now holds the label in its cache
    flipped = [Fake("worldcover", np.full((H, H), 80, np.uint8)), Fake("esri", np.full((H, H), 1, np.uint8))]
    use(monkeypatch, b)  # machine B rebuilds with --force
    build_labels(TILES[0], YEAR, CFG, flipped, force=True)
    use(monkeypatch, a)
    with label_path(TILES[0], YEAR).read() as p, rasterio.open(p) as d:
        after = d.read(1)
    assert (before != after).any() and (after == 0).all()


def test_concurrent_run_allocations_never_share_an_id(tmp_path, monkeypatch, s3):
    a = write_s3_yaml(tmp_path / "a", "storage.yaml", cache="cache_a")
    b = write_s3_yaml(tmp_path / "b", "storage.yaml", cache="cache_b")
    barrier = threading.Barrier(16)

    def claim(i):
        use(monkeypatch, a if i % 2 else b)  # two "machines" on the same bucket
        barrier.wait()
        return allocate_run("v2_x").name
    with ThreadPoolExecutor(16) as ex:
        ids = list(ex.map(claim, range(16)))
    assert len(set(ids)) == 16


def test_per_kind_placement_mix(tmp_path, monkeypatch, s3):
    use(monkeypatch, write_s3_yaml(tmp_path, "storage.yaml", {"predictions": "local"}))
    for t in TILES + [HOLD]:
        put_composites(t)
        build_labels(t, YEAR, CFG, label_sources())
    cfg = CFG.model_copy(update={"tiles": CFG.tiles.model_copy(update={"train": TILES})})
    S.build_sample_table(TILES, YEAR, cfg)
    run = TR.train_model(YEAR, cfg)
    out = P.predict_tile(HOLD, YEAR, cfg, run, block=32)
    assert run.backend.__class__.__name__ == "S3Backend"
    assert out.local_path() is not None and out.local_path().exists()  # predictions are a local file
    assert storage().ref("runs").local_path() is None
    assert not any(o["Key"].startswith("pfx/predictions/") for o in s3.list_objects_v2(Bucket=BUCKET)["Contents"])


def _wgs(x, y):
    lon, lat = transform(CRS32, "EPSG:4326", [x], [y])
    return lon[0], lat[0]


def test_s3_path_inputs(tmp_path, monkeypatch, s3):
    use(monkeypatch, write_s3_yaml(tmp_path, "storage.yaml"))
    # AOI
    aoi = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
        [32.5, 30.5], [32.6, 30.5], [32.6, 30.6], [32.5, 30.6], [32.5, 30.5]]]}}
    s3.put_object(Bucket=BUCKET, Key="inputs/aoi.geojson", Body=json.dumps(aoi).encode())
    assert load_aoi(f"s3://{BUCKET}/inputs/aoi.geojson").geometry.bounds == pytest.approx((32.5, 30.5, 32.6, 30.6))
    # hand labels (override weak labels) and the cache-invalidating hash
    (x0, y0), (x1, y1) = _wgs(500050, 3499950), _wgs(500150, 3499850)
    hand = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"id": 1, "kind": "orchard"},
            "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}]}
    s3.put_object(Bucket=BUCKET, Key="inputs/hand.geojson", Body=json.dumps(hand).encode())
    cfg = CFG.model_copy(update={"hand_labels": CFG.hand_labels.model_copy(
        update={"path": f"s3://{BUCKET}/inputs/hand.geojson"})})
    put_composites(TILES[0])
    build_labels(TILES[0], YEAR, cfg, label_sources())
    with label_path(TILES[0], YEAR).read() as p, rasterio.open(p) as d:
        lab = d.read(1)
    assert (lab[5:15, 5:15] == 1).all() and lab[0, 0] == 0  # hand polygon forced class agricultural
    # test set: must differ from the hand-label file, also when given as s3:// URIs
    raw = cfg.model_dump(mode="json")
    raw["evaluation"]["test_set"] = f"s3://{BUCKET}/inputs/hand.geojson"
    with pytest.raises(ValueError, match="differ"):
        type(cfg).model_validate(raw)
    # Esri URL override as an s3:// template
    arr = np.full((H, H), 5, np.uint8)
    with rasterio.MemoryFile() as mf:
        with mf.open(driver="GTiff", dtype="uint8", count=1, height=H, width=H, crs=CRS32, transform=TF) as d:
            d.write(arr, 1)
        s3.put_object(Bucket=BUCKET, Key="inputs/esri_36R_2021.tif", Body=mf.read())
    monkeypatch.setenv("LANDCOVER_ESRI_URL", f"s3://{BUCKET}/inputs/esri_{{zone_band}}_{{year}}.tif")
    got = EsriSource().read("36RUV", YEAR, Grid(TF, CRS32, (H, H)))
    assert (got == 5).all()


def test_test_set_read_from_s3(tmp_path, monkeypatch, s3):
    use(monkeypatch, write_s3_yaml(tmp_path, "storage.yaml"))
    ts = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"id": 3, "class": "water"},
          "geometry": {"type": "Point", "coordinates": [30, 31]}}]}
    s3.put_object(Bucket=BUCKET, Key="inputs/test.geojson", Body=json.dumps(ts).encode())
    assert EV.load_test_polygons(f"s3://{BUCKET}/inputs/test.geojson", CFG)[0][1:] == (3, 0)


def test_class_map_store_on_s3(tmp_path, monkeypatch, s3):
    """Publish a classified month to the S3 store, then reuse it from a second results folder."""
    from shapely.geometry import Polygon
    from landcover import classify_month as cm
    from landcover import classmap_store as store
    use(monkeypatch, write_s3_yaml(tmp_path, "storage.yaml"))
    aoi = Polygon([(33.50, 31.50), (33.53, 31.50), (33.50, 31.53)])
    entry = store.entry_ref(aoi, "r1", "r2", cm.CLASSMAP_VERSION)
    made = tmp_path / "made"
    made.mkdir()
    files = [made / "a_202403_class.tif", made / "a_202403_quality.tif", made / "a_202403.stats.json"]
    for f, data in zip(files, (b"class", b"quality", b'{"pct_clean": 99.0}')):
        f.write_bytes(data)
    store.publish(entry, aoi, 2024, 3, files)
    keys = {o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET)["Contents"]}
    gid = entry.key.split("/")[0]
    assert f"pfx/classmaps/{gid}/aoi.geojson" in keys
    assert f"pfx/classmaps/{gid}/v{cm.CLASSMAP_VERSION}/r1__r2/202403.stats.json" in keys
    assert store.is_complete(entry, 2024, 3) and not store.is_complete(entry, 2024, 4)
    out = tmp_path / "job"
    store.copy_entry(entry, 2024, 3, out, "b")
    assert (out / "b_202403_class.tif").read_bytes() == b"class"
    assert (out / "b_202403.stats.json").read_bytes() == b'{"pct_clean": 99.0}'
