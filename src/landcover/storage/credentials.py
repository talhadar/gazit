"""Artifact-bucket S3 credentials, kept separate from the CDSE source credentials.

Resolution order: ``LANDCOVER_S3_ACCESS_KEY``/``LANDCOVER_S3_SECRET_KEY`` env vars (also read
from ``.env``; real env vars win) -> the backend's named profile -> the default boto3 chain.
Optional ``LANDCOVER_S3_ENDPOINT_URL`` / ``LANDCOVER_S3_REGION`` apply when the storage config
leaves them unset. Secrets are never read from, or stored in, the storage config.
"""
from __future__ import annotations

import os
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from dotenv import find_dotenv, load_dotenv

ACCESS_KEY_ENV = "LANDCOVER_S3_ACCESS_KEY"
SECRET_KEY_ENV = "LANDCOVER_S3_SECRET_KEY"
ENDPOINT_ENV = "LANDCOVER_S3_ENDPOINT_URL"
REGION_ENV = "LANDCOVER_S3_REGION"


def make_s3_client(*, profile: str | None = None, endpoint_url: str | None = None,
                   region: str | None = None, env: dict[str, str] | None = None) -> Any:
    if env is None:
        load_dotenv(find_dotenv(usecwd=True), override=False)
        env = os.environ  # type: ignore[assignment]
    endpoint_url = endpoint_url or env.get(ENDPOINT_ENV) or None
    region = region or env.get(REGION_ENV) or None
    ak, sk = env.get(ACCESS_KEY_ENV), env.get(SECRET_KEY_ENV)
    kw: dict[str, Any] = {"endpoint_url": endpoint_url, "region_name": region,
                          "config": BotoConfig(retries={"max_attempts": 5, "mode": "standard"})}
    if ak and sk:
        return boto3.client("s3", aws_access_key_id=ak, aws_secret_access_key=sk, **kw)
    if profile:
        return boto3.Session(profile_name=profile).client("s3", **kw)
    return boto3.client("s3", **kw)
