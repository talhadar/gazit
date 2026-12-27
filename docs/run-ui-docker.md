# Run the UI in Docker

The container uses Linux, so the UI can run on Windows without requiring Windows support for the pipeline's file locks.

From the repository root, create a local storage config if you have not already:

```powershell
Copy-Item .\configs\storage.local.example.yaml .\storage.local.yaml
```

Keep `.env` in the repository root with your CDSE keys; Compose passes them into the container. Start the UI with:

```powershell
docker compose up --build
```

Open [http://localhost:8765](http://localhost:8765). The container binds only to the local machine. Stop it with
Ctrl+C. Data and cache files are persisted in the host `data/` and `.cache/landcover/` folders; `storage.local.yaml`
is mounted read-only. For S3 artifact storage, configure your bucket in `storage.local.yaml` and provide your
S3 credentials in `.env`; Compose always points `LANDCOVER_STORAGE` to the mounted config.

For yearly v1 models, see [Yearly v1 model in the UI](running-the-pipeline.md#yearly-v1-model-in-the-ui).
Yearly prediction runs one process per CPU available to the container (about 200 MB of RAM each) and logs
`predicted block i/n` as it goes. A yearly job also keeps each month's area mosaic in a `.mosaics` folder next
to its log while it runs, so consecutive months read only the composite they do not share.
After changing the code or Docker configuration, rebuild the image with `docker compose up --build`.
