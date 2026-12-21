"""Read part of an S3 object in place with GDAL (``/vsis3/``) instead of downloading all of it.

Composites are tiled COGs of a whole MGRS tile (about 1.2 GB); a small area needs a few MB of them. GDAL fetches
only the internal tiles a window touches, in parallel over HTTP/2. Up-to-date copies already in the local cache
are still read locally.
"""
from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse

import rasterio
from rasterio.session import AWSSession

from .backends import S3Backend
from .ref import Ref, as_ref

CA_BUNDLE_ENV = ("AWS_CA_BUNDLE", "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE")
GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_VERSION": "2",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_NUM_THREADS": "ALL_CPUS",      # with multiplexing: the tiles of a window are fetched in parallel
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "1",
}


def vsi_path(ref: Ref) -> str:
    be = ref.backend
    return f"/vsis3/{be.bucket}/{be._k(ref._full)}"


def gdal_env(backend: S3Backend) -> rasterio.Env:
    """GDAL settings to read ``backend``'s bucket with the credentials, region and endpoint its client resolved,
    trusting the same CA bundle as boto3 (GDAL does not read ``AWS_CA_BUNDLE`` itself)."""
    creds = backend.client._request_signer._credentials    # botocore's resolved env / profile / chain credentials
    if creds is None:
        raise ValueError("no S3 credentials to read composites in place")
    frozen = creds.get_frozen_credentials()
    url = urlparse(backend.client.meta.endpoint_url)
    custom = not url.netloc.endswith("amazonaws.com")
    session = AWSSession(aws_access_key_id=frozen.access_key, aws_secret_access_key=frozen.secret_key,
                         aws_session_token=frozen.token, region_name=backend.client.meta.region_name,
                         endpoint_url=url.netloc if custom else None)
    opts: dict[str, Any] = dict(GDAL_OPTIONS)
    if custom:
        opts.update(AWS_HTTPS="YES" if url.scheme == "https" else "NO", AWS_VIRTUAL_HOSTING="FALSE")
    ca = next((os.environ[k] for k in CA_BUNDLE_ENV if os.environ.get(k)), None)
    if ca:
        opts["GDAL_CURL_CA_BUNDLE"] = ca
    return rasterio.Env(session=session, **opts)


@contextmanager
def window_sources(refs: "list[Ref | str | Path]", in_place: bool) -> Iterator[list[Path | str]]:
    """What rasterio should open for each ref, in order, while the block runs.

    With ``in_place``, S3 objects without an up-to-date cached copy come back as ``/vsis3/`` paths, read in place
    under ``gdal_env``; everything else (and everything without ``in_place``) is a local path, downloaded first
    if needed and pinned in the cache, as ``read_all`` does.
    """
    with ExitStack() as stack:
        out: list[Path | str] = []
        remote: S3Backend | None = None
        for r in map(as_ref, refs):
            be = r.backend
            cache = getattr(be, "cache", None)
            if in_place and isinstance(be, S3Backend) and not (cache is not None and cache.has_fresh(be, r._full)):
                out.append(vsi_path(r))
                remote = remote or be
            else:
                out.append(stack.enter_context(r.read()))
        if remote is not None:
            stack.enter_context(gdal_env(remote))
        yield out
