# Migrating to the storage layer

The storage layer is a **hard cut**: there is no compatibility mode and no sync command. Data and runs
created before it are moved by hand using the steps below (or recreated by re-running the stages).

## 1. Choose a storage config

Copy `configs/storage.local.example.yaml` (everything on local disk) or `configs/storage.s3.example.yaml`
(artifacts on S3), edit it, and select it with `--storage PATH` or `LANDCOVER_STORAGE` (put the latter in
`.env`). Without either, every command fails fast. Local backend roots are resolved relative to the
config file. Two kinds may not resolve to the same or overlapping location.

If the target is S3, the store must support **conditional writes** (`If-None-Match: *`): run ids are
claimed with them, and allocation fails loudly otherwise. AWS S3, MinIO and Cloudflare R2 do.

## 2. Removed environment variables

| Removed | Replaced by |
|---|---|
| `LANDCOVER_DATA` | the `scenes`, `composites`, `labels`, `samples`, `jobs` kinds in `storage.yaml` |
| `LANDCOVER_RUNS` | the `runs` (and `predictions`) kinds |
| `LANDCOVER_V2_SAMPLES` | the `v2_samples` kind |
| `LANDCOVER_PLACES_CACHE` | the local cache area (`cache_root`) |
| `LANDCOVER_LAND_MASK` | the `land` kind |

Still supported: `LANDCOVER_CONFIG`, `LANDCOVER_MODEL_CONFIG`, `LANDCOVER_BUILTUP_CONFIG`,
`LANDCOVER_BASEMAPS`, `LANDCOVER_GEOCODER_URL`, `LANDCOVER_CLIP_SEA`, `LANDCOVER_ESRI_URL` (may now be an
`s3://` template). New: `LANDCOVER_STORAGE`, and the artifact-bucket credentials
`LANDCOVER_S3_ACCESS_KEY`, `LANDCOVER_S3_SECRET_KEY`, optional `LANDCOVER_S3_ENDPOINT_URL` /
`LANDCOVER_S3_REGION` (see `.env.example`). Remove the old variables from your shell and `.env`.

## 3. Rotate the CDSE keys

`.env` used to be tracked in git, so the old `CDSE_S3_ACCESS_KEY` / `CDSE_S3_SECRET_KEY` must be treated as
exposed. Create new S3 keys in your Copernicus Data Space account, put them in `.env`, and revoke the old
ones **before** adding the artifact-bucket keys. `.env` is now git-ignored; confirm with
`git ls-files .env` (it must print nothing).

## 4. Move the data

Each kind has a folder (local backend) or key prefix (S3) named after the kind, under the backend root
(plus the optional `path:` for that kind). Old location → new location:

| Old | New (`<kind>` location) |
|---|---|
| `data/scenes/<tile>_<year>.json` | `scenes/<tile>_<year>.json` |
| `data/composites/<tile>/…` | `composites/<tile>/…` (with the `.stats.json` files) |
| `data/labels/<tile>/…` (incl. v2 builtup rasters) | `labels/<tile>/…` |
| `data/samples/…` | `samples/…` |
| v2 samples (old `LANDCOVER_V2_SAMPLES`) | `v2_samples/…` |
| `data/overture/<release>/<tile>/…` | `overture/<release>/<tile>/…` |
| land mask (`land.parquet` + `land.json`) | `land/land.parquet`, `land/land.json` |
| `data/jobs/<name>/` | `jobs/<name>/` |

With the all-local example (`root: ./data`) the data folders mostly stay where they are; only
`runs`, `predictions` and (if you used to keep them elsewhere) `v2_samples` need moving. For S3, upload
with any S3 tool (e.g. `aws s3 sync data/composites s3://BUCKET/PREFIX/composites`).

### Jobs

Move each old job folder to `jobs/<name>/`. A job's `job.json` keeps working when its `output_dir` is an
absolute local path. For results that live on another machine or in S3, edit `output_dir` to the new
location (a local path or an `s3://` URI). Jobs whose `output_dir` is missing use their own folder.

## 5. Move the runs

The two committed runs (`runs/v2_20261110T071335_14aeb84c`, `runs/v2b_20261110T192116_ba6c89b5`) and any
other old run:

1. Move the run folder to the `runs` location (`runs/<run_id>/`), for example
   `mv runs data/runs` with the local example config, or `aws s3 sync` to `s3://BUCKET/PREFIX/runs/`.
2. Rewrite `manifest.json`: add `"manifest_version": 2`; make `parent_run` (stage 2) and `baseline`, if
   present, the **run id** instead of a path. For the committed stage-2 run:

   ```diff
   +  "manifest_version": 2,
   -  "parent_run": "runs/v2_20261110T071335_14aeb84c",
   +  "parent_run": "v2_20261110T071335_14aeb84c",
   ```

   (`parent_run_name` and the other fields stay as they are; tables are referred to by file name only.)
   Upload or move `manifest.json` last when copying to S3, so a run is only visible once complete.
3. Move predictions out of the run folder: `runs/<id>/predictions*/…` → `predictions/<id>/…` (v1 annual /
   monthly maps), v2 single-image predictions → `predictions/<id>/single/…`, refined predictions →
   `predictions/<refine_id>/refined/…`.

Runs are then referred to by id (`--run v2_20261110T071335_14aeb84c`), or by a full URI for a run stored
somewhere unusual. A manifest that still has paths or no `manifest_version` is rejected with an error
pointing here. Retraining is the alternative to rewriting.

Old runs have no `.claim` marker; that is fine, ids are only claimed when new runs are created.

## 6. Verify

```bash
export LANDCOVER_STORAGE=path/to/storage.yaml
uv run pytest -q
uv run landcover predict -c configs/v1.yaml --run <run_id> ...   # resolves the run and reads its manifest
```
