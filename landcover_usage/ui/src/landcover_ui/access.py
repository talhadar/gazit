"""Credential profiles and the pre-flight credential check.

Only section *names* of the credentials file ever leave this module; keys are read by the pipeline's own
loader (``landcover.credentials``) and are never returned, logged or put in an error message.
"""
from __future__ import annotations

import configparser
import os
import threading
import time
from pathlib import Path
from typing import Callable

from landcover.credentials import CredentialsError, load_credentials

BUCKET = "eodata"            # public-by-key CDSE bucket; one listing of one key is the cheapest real request
CHECK_TTL_S = 300

Checker = Callable[[str | None], dict]


def credentials_file() -> Path:
    return Path(os.environ.get("CDSE_CREDENTIALS_FILE") or Path.home() / ".aws" / "credentials")


def list_profiles() -> dict:
    """Profile names only. ``env`` says whether env-var credentials are available as the no-profile option."""
    names: list[str] = []
    parser = configparser.ConfigParser()
    try:
        if parser.read(credentials_file(), encoding="utf-8"):
            names = [s for s in parser.sections() if "aws_access_key_id" in parser[s]]
    except (configparser.Error, OSError):
        names = []
    env = bool(os.environ.get("CDSE_S3_ACCESS_KEY") and os.environ.get("CDSE_S3_SECRET_KEY"))
    return {"profiles": names, "env_credentials": env, "default": os.environ.get("CDSE_PROFILE") or None}


def check_credentials(profile: str | None) -> dict:
    """Load the credentials and make one cheap storage request. Returns ``{ok, message}``; never raises."""
    try:
        creds = load_credentials(profile or None)
    except CredentialsError as e:
        return {"ok": False, "message": str(e)}
    try:
        import boto3
        client = boto3.client("s3", endpoint_url=creds.endpoint_url, aws_access_key_id=creds.access_key,
                              aws_secret_access_key=creds.secret_key)
        client.list_objects_v2(Bucket=BUCKET, MaxKeys=1)
    except ImportError:
        return {"ok": False, "message": "boto3 is not installed"}
    except Exception as e:    # network, 403, bad endpoint: report the class, never the request (keys)
        code = getattr(e, "response", {}).get("Error", {}).get("Code") if hasattr(e, "response") else None
        return {"ok": False, "message": f"storage request failed: {code or type(e).__name__}"}
    who = f"profile '{profile}'" if profile else "environment variables"
    return {"ok": True, "message": f"OK: {who} can reach the data source"}


class CredentialCheck:
    """Runs the check off the request thread and remembers the latest answer per profile."""

    def __init__(self, checker: Checker = check_credentials):
        self._checker = checker
        self._cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def check(self, profile: str | None, *, fresh: bool = False) -> dict:
        key = profile or ""
        with self._lock:
            hit = self._cache.get(key)
            if hit and not fresh and time.monotonic() - hit[0] < CHECK_TTL_S:
                return hit[1]
        res = self._checker(profile or None)
        res = {"ok": bool(res.get("ok")), "message": str(res.get("message", "")), "profile": profile or None}
        with self._lock:
            self._cache[key] = (time.monotonic(), res)
        return res
