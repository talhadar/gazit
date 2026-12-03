"""v3 may use shared infrastructure only; v2 and the v1 model modules are off limits."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "landcover_v3"
# shared infrastructure of the base package (storage, compositing, search/fetch, grid/AOI, paths, logging, runs)
ALLOWED = {"storage", "paths", "logging_setup", "aoi", "search", "s3fetch", "credentials", "composite_core",
           "composite_io", "composite_run", "runs", "lags"}


def violations(source: str) -> list[str]:
    bad = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods = [(a.name, ()) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods = [(node.module, tuple(a.name for a in node.names))]
        else:
            continue
        for mod, names in mods:
            top, *rest = mod.split(".")
            if top == "landcover_v2":
                bad.append(mod)
            elif top == "landcover":
                subs = [rest[0]] if rest else list(names)  # `from landcover import labels`
                bad += [f"landcover.{s}" for s in subs if s not in ALLOWED]
    return bad


def test_v3_sources_respect_the_boundary():
    files = list(SRC.rglob("*.py"))
    assert files
    found = {str(f.relative_to(SRC)): violations(f.read_text()) for f in files}
    assert {k: v for k, v in found.items() if v} == {}


def test_checker_flags_forbidden_imports():
    assert violations("import landcover_v2.train") == ["landcover_v2.train"]
    assert violations("from landcover_v2 import seasonal") == ["landcover_v2"]
    assert violations("from landcover.labels import Grid") == ["landcover.labels"]
    assert violations("from landcover import features") == ["landcover.features"]
    assert violations("import landcover.train as t") == ["landcover.train"]


def test_checker_allows_infrastructure():
    assert violations("from landcover.paths import artifact\nfrom landcover.storage import Ref\n"
                      "from landcover.storage.config import KINDS\nfrom landcover import paths") == []
