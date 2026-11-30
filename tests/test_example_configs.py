from pathlib import Path

import pytest

from landcover.storage import KINDS, load_storage

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


@pytest.mark.parametrize("name", ["storage.local.example.yaml", "storage.s3.example.yaml"])
def test_example_storage_config_validates(name):
    cfg = load_storage(CONFIGS / name)
    for kind in KINDS:
        assert cfg.ref(kind, "x").uri


def test_env_example_lists_both_credential_sets():
    text = (CONFIGS.parent / ".env.example").read_text()
    for var in ("CDSE_S3_ACCESS_KEY", "CDSE_S3_SECRET_KEY", "LANDCOVER_S3_ACCESS_KEY",
                "LANDCOVER_S3_SECRET_KEY", "LANDCOVER_STORAGE"):
        assert var in text
