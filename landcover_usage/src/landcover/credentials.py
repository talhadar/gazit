"""CDSE S3 credentials. Read only from env vars or a named profile; never from config/code.

Env vars:  CDSE_S3_ACCESS_KEY, CDSE_S3_SECRET_KEY (also read from a .env file; real env vars win)
Profile:   an INI section in ~/.aws/credentials (override file with CDSE_CREDENTIALS_FILE),
           selected by the `profile` argument or CDSE_PROFILE.
"""
from __future__ import annotations

import configparser
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

ENDPOINT_URL = "https://eodata.dataspace.copernicus.eu"


class CredentialsError(RuntimeError):
    pass


@dataclass(frozen=True)
class S3Credentials:
    access_key: str
    secret_key: str = field(repr=False)
    endpoint_url: str = ENDPOINT_URL


def load_credentials(profile: str | None = None, env: dict[str, str] | None = None) -> S3Credentials:
    if env is None:
        # Pick up a .env from the working directory or a parent; real env vars take precedence.
        load_dotenv(find_dotenv(usecwd=True), override=False)
        env = os.environ
    profile = profile or env.get("CDSE_PROFILE")
    if not profile:
        ak, sk = env.get("CDSE_S3_ACCESS_KEY"), env.get("CDSE_S3_SECRET_KEY")
        if ak and sk:
            return S3Credentials(ak, sk)
    if profile:
        path = Path(env.get("CDSE_CREDENTIALS_FILE") or Path.home() / ".aws" / "credentials")
        parser = configparser.ConfigParser()
        if not parser.read(path) or profile not in parser:
            raise CredentialsError(f"profile {profile!r} not found in {path}")
        sect = parser[profile]
        try:
            return S3Credentials(sect["aws_access_key_id"], sect["aws_secret_access_key"],
                                 sect.get("endpoint_url", ENDPOINT_URL))
        except KeyError as e:
            raise CredentialsError(f"profile {profile!r} missing {e.args[0]}") from None
    raise CredentialsError("no credentials: set CDSE_S3_ACCESS_KEY and CDSE_S3_SECRET_KEY, "
                           "or CDSE_PROFILE / --profile")
