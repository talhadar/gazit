from dataclasses import replace
from pathlib import Path

import pytest

from landcover import cli, composite_run, credentials, s3fetch, search
from landcover.composite_run import month_report, run_composites
from landcover.paths import composite_path
from tests.test_composite_io import CFG, DirFetcher, data, make_scene  # noqa: F401


@pytest.mark.parametrize(("extra", "expected"), [
    ([], (4, 4)),
    (["--download-workers", "1", "--cog-threads", "2"], (1, 2)),
])
def test_composite_cli_uses_parallel_defaults_and_accepts_overrides(data, monkeypatch, extra, expected):
    src = data / "src"
    scene = make_scene(src, "A", 3, 4, 3000)
    monkeypatch.setattr(cli, "setup_logging", lambda _: None)
    monkeypatch.setattr(credentials, "load_credentials", lambda _: None)
    monkeypatch.setattr(s3fetch, "S3Fetcher", lambda _: DirFetcher(src))
    monkeypatch.setattr(search, "get_scene_table", lambda *_: [scene])
    build_month = composite_run.build_month
    calls = []

    def capture(*args, **kwargs):
        calls.append((kwargs["download_workers"], kwargs["cog_threads"]))
        return build_month(*args, **kwargs)

    monkeypatch.setattr(composite_run, "build_month", capture)
    config = Path(__file__).resolve().parents[1] / "configs" / "v1.yaml"
    assert cli.main(["composite", "-c", str(config), "-t", "36RUV", "-m", "3", *extra]) == 0
    assert calls == [expected]
    assert composite_path("36RUV", 2021, 3).exists()


def test_multi_tile_run_isolates_failures(data):
    src = data / "src"
    a = make_scene(src, "A", 3, 4, 3000)
    b = replace(make_scene(src, "B", 5, 4, 3000), datetime="2021-04-05T08:00:00Z")

    class Flaky(DirFetcher):
        def fetch(self, pid, band, href):
            if pid == "B":
                raise IOError("connection dropped")
            return super().fetch(pid, band, href)

    s = run_composites(["36RUV", "36SXA"], 2021, lambda t: [a, b], Flaky(src), CFG, months=[3, 4, 5])
    assert s.built == 2 and len(s.failed) == 2 and len(s.missing) == 2  # May: no scenes
    assert composite_path("36RUV", 2021, 3).exists() and composite_path("36SXA", 2021, 3).exists()
    assert not composite_path("36RUV", 2021, 4).exists()  # failed month left for resume
    s2 = run_composites(["36RUV"], 2021, lambda t: [a], DirFetcher(src), CFG, months=[3])
    assert s2.skipped == 1 and s2.built == 0


def test_attention_flag_for_cloudy_month(data):
    src = data / "src"
    cloudy = make_scene(src, "C", 3, 9, 3000)  # all cloud -> fallback everywhere
    s = run_composites(["36RUV"], 2021, lambda t: [cloudy], DirFetcher(src), CFG, months=[3])
    assert len(s.attention) == 1 and month_report("36RUV", 2021, 3)["needs_attention"]
