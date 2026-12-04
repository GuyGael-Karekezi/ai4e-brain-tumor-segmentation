"""Install only the two UI models from the checksum-verified shared bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = Path(__file__).with_name("ui_model_bundle.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install(archive_path: Path) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    archive_path = Path(archive_path)
    if archive_path.stat().st_size != manifest["bytes"] or sha256(archive_path) != manifest["sha256"]:
        raise ValueError("Model bundle checksum differs from the recorded UI release.")
    expected = {item["path"]: item for item in manifest["files"]}
    model_root = (ROOT / "models").resolve()
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.infolist()) != len(expected) or set(archive.namelist()) != set(expected):
            raise ValueError("Unexpected model bundle contents.")
        selected = [item for item in archive.infolist() if item.filename.startswith("models/")]
        for item in selected:
            relative = PurePosixPath(item.filename)
            target = (ROOT / item.filename).resolve()
            if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(model_root):
                raise ValueError("Unsafe model path.")
            if item.file_size != expected[item.filename]["bytes"]:
                raise ValueError("Unexpected model file size.")
            if target.exists() and sha256(target) != expected[item.filename]["sha256"]:
                raise FileExistsError("A different local model file exists: " + str(target))
        needed = [item for item in selected if not (ROOT / item.filename).exists()]
        if shutil.disk_usage(ROOT).free < sum(item.file_size for item in needed):
            raise RuntimeError("Insufficient disk space for the UI models.")
        with tempfile.TemporaryDirectory(prefix="ui_model_install_", dir=ROOT) as temporary:
            staging = Path(temporary)
            for item in needed:
                staged = staging / item.filename
                staged.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as source, staged.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                if sha256(staged) != expected[item.filename]["sha256"]:
                    raise ValueError("Model file checksum failed.")
            for item in needed:
                target = ROOT / item.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                (staging / item.filename).replace(target)
    print("UI models installed and verified.")


def install_from_url(url: str) -> None:
    if not url.startswith("https://"):
        raise ValueError("MODEL_BUNDLE_URL must be a direct HTTPS download URL.")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    limit = manifest["bytes"]
    with tempfile.TemporaryDirectory(prefix="ui_model_download_") as temporary:
        path = Path(temporary) / "ui-models.zip"
        request = urllib.request.Request(url, headers={"User-Agent": "NeuroSeg-UI/1.0"})
        with urllib.request.urlopen(request, timeout=60) as source, path.open("wb") as destination:
            if not source.geturl().startswith("https://"):
                raise ValueError("Model download must remain on HTTPS.")
            total = 0
            while chunk := source.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise ValueError("Model download exceeds the recorded bundle size.")
                destination.write(chunk)
        install(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Downloaded brain_tumor_ui_models.zip")
    args = parser.parse_args()
    if args.archive:
        install(args.archive)
    elif url := os.environ.get("MODEL_BUNDLE_URL"):
        install_from_url(url)
    else:
        parser.error("Use --archive with the shared ZIP, or set MODEL_BUNDLE_URL.")


if __name__ == "__main__":
    main()
