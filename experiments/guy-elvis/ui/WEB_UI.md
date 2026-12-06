# ijulu UI

This browser interface is served by its FastAPI backend. It supports four-modality MRI upload, axial slice navigation, modality selection, 2D/2.5D comparison, raw/filtered overlays and predicted volume statistics.

## Run locally

Use Python 3.12 or newer. From the repository root:

```console
python -m pip install -r experiments/guy-elvis/ui/requirements.txt
python experiments/guy-elvis/ui/install_ui_models.py --archive /path/to/brain_tumor_ui_models.zip
python experiments/guy-elvis/ui/segment.py --model 2d --check
python experiments/guy-elvis/ui/segment.py --model 2.5d --check
python experiments/guy-elvis/ui/serve.py
```

Open `http://127.0.0.1:8000`. Use `--port 8765` with `serve.py` for an alternative port.

The installer checks the existing [two-model bundle](https://drive.google.com/file/d/1xK_zbtIj_PzuC95EQpziOfMspq-3Lc8t/view?usp=drive_link) against `ui_model_bundle.json` and installs only its model files into `experiments/guy-elvis/models/`. A different file already present at an installation target is preserved and causes an explicit error. The older four-model baseline archive is a different release.

Upload four aligned BraTS-style `.nii` or `.nii.gz` volumes using the browser, or put permitted sample cases in `experiments/guy-elvis/ui/sample_cases/<case-id>/`. Inputs must have canonical shape 240 × 240 × 155 and 1 mm spacing. Each uploaded file is limited to 128 MiB. The existing model handoff README records the research validation context and metrics.

MRI scans, prediction files, archives, credentials and trained model weights remain outside Git. Empty case lists in a fresh checkout are expected until data is supplied.

## Docker hosting

The prediction API requires a Python/PyTorch server. Build from the repository root:

```console
docker build -f experiments/guy-elvis/ui/Dockerfile -t ijulu-ui .
```

Configure these variables in the host's environment/secrets settings:

| Variable | Purpose |
| --- | --- |
| `DEMO_USERNAME` | Shared demonstration sign-in name |
| `DEMO_PASSWORD` | Demonstration password; configure as a secret |
| `MODEL_BUNDLE_URL` | Direct HTTPS download of the recorded two-model ZIP |
| `PORT` | HTTP port; Docker defaults to 7860 and hosts may override it |

The model bundle is downloaded and verified when models are absent. A Google Drive browser-view URL is not a direct file download. The configured address must return the actual ZIP matching the recorded checksum; URLs containing credentials belong in secret settings.

For local Docker testing, export the deployment variables in your shell and pass only their names:

```console
docker run --rm -p 7860:7860 --env DEMO_USERNAME --env DEMO_PASSWORD --env MODEL_BUNDLE_URL ijulu-ui
```

The server uses one worker and loads both models once. Network exposure through `serve.py` requires demo credentials. `/api/health` is available for host health checks; configured authentication protects pages, assets and case APIs. Case records are shared within this demonstration instance, so restrict access to the intended team. Use HTTPS on the hosting platform.

On Render, select the existing repository and Docker runtime. Keep the repository root as the build context, and set the Dockerfile path to `experiments/guy-elvis/ui/Dockerfile`. Set the variables above and `/api/health` as the health-check path. Full-volume inference and filtering need substantially more memory than loading the model weights, so measure actual memory requirements before choosing resources. These files do not select or purchase a paid hosting plan.

Memory: in a local measurement on a synthetic full-size case, one prediction peaked at about 400 MB of process memory. The previous code peaked at about 660 MB, with outputs identical. Preprocessing keeps one float16 copy of the four volumes, the model runs one slice at a time (`PREDICT_BATCH_SIZE`, default 1), the filter works inside the tumour's bounding box, and only the most recently viewed cases stay cached (`MAX_CACHED_CASES`, default 2). One prediction runs at a time. A 512 MB instance such as Render Free is still tight, so `render.yaml` sets `MAX_CACHED_CASES=1` for extra headroom.

Container builds and cloud deployment still require a Docker-capable host and an accessible model bundle. Successful local API checks alone are not proof of cloud deployment.

## Smoke checks

```console
python experiments/guy-elvis/ui/smoke_test.py
```

This starts an isolated local server with temporary sign-in credentials, checks model startup, page/API authentication, assets, invalid case IDs and invalid-upload cleanup, then stops its server. It does not run a full patient-volume prediction or assess clinical performance.

Reference: [Render FastAPI deployment documentation](https://render.com/docs/deploy-fastapi).

## Upload and overlay regression checks

From the repository root, after installing the UI requirements:

```console
python -m unittest discover -s experiments/guy-elvis/ui/tests -v
```

These HTTP checks use synthetic MRI volumes and deterministic fake inference, without model weights or patient data. They cover malformed and truncated files, nonfinite voxels, canonical shape, spacing and alignment for each modality, cleanup of rejected uploads, and publication only after all four volumes pass validation. Equivalent grids with different stored orientations remain supported.

The upload/predict/slice/force/slice check warms both raw and filtered overlay caches, forces changed predictions, and verifies that both displayed masks and statistics refresh. This is a regression check for request handling and caching; it does not run Docker or real model inference.
