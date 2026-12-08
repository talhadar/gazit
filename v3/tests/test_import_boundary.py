"""v3 must not import the old packages (v1 ``landcover``, ``landcover_v2``, ``landcover_ui``), so they can be
deleted by removing folders. Checked on every module of the v3 package and of the v3 UI package."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PACKAGES = ("landcover_v3", "landcover_v3_ui")
FORBIDDEN = {"landcover", "landcover_v2", "landcover_ui"}


def violations(source: str) -> list[str]:
    bad = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods = [node.module]
        else:
            continue
        bad += [m for m in mods if m.split(".")[0] in FORBIDDEN]
    return bad


def test_v3_sources_import_nothing_old():
    files = [f for pkg in PACKAGES for f in (SRC / pkg).rglob("*.py")]
    assert any("landcover_v3_ui" in f.parts for f in files)
    found = {str(f.relative_to(SRC)): violations(f.read_text()) for f in files}
    assert {k: v for k, v in found.items() if v} == {}


def test_checker_flags_old_packages():
    assert violations("import landcover.train") == ["landcover.train"]
    assert violations("from landcover import paths") == ["landcover"]
    assert violations("from landcover.storage import Ref") == ["landcover.storage"]
    assert violations("import landcover_v2") == ["landcover_v2"]
    assert violations("from landcover_ui.app import app") == ["landcover_ui.app"]


def test_checker_allows_v3_and_third_party():
    assert violations("import landcover_v3\nfrom landcover_v3.paths import artifact\nimport numpy\n"
                      "from . import paths") == []
