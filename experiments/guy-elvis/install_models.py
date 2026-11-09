"""Install the versioned shared models with hash and extraction-path checks."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import shutil
import stat
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def install(archive_path):
    manifest = json.loads((ROOT / "model_bundle_manifest.json").read_text())
    archive_path = Path(archive_path)
    if sha256(archive_path) != manifest["sha256"]:
        raise ValueError("Archive checksum differs from the recorded model version. Use the original shared ZIP.")
    expected = {item["path"]: item for item in manifest["files"]}
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.infolist()) != len(expected) or set(archive.namelist()) != set(expected):
            raise ValueError("Unexpected files in model archive")
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            target = (ROOT / info.filename).resolve()
            if path.is_absolute() or ".." in path.parts or path.parts[0] != "models":
                raise ValueError("Unsafe model path")
            if not target.is_relative_to((ROOT / "models").resolve()):
                raise ValueError("Model path escapes its intended directory")
            if stat.S_ISLNK(info.external_attr >> 16) or info.file_size != expected[info.filename]["bytes"]:
                raise ValueError("Unexpected file type or size")
            if target.exists() and sha256(target) != expected[info.filename]["sha256"]:
                raise FileExistsError(f"A different local model exists: {target}. Move it aside before installing.")
        missing = [name for name in expected if not (ROOT / name).exists()]
        if shutil.disk_usage(ROOT).free < sum(expected[name]["bytes"] for name in missing):
            raise RuntimeError("Not enough disk space for the selected model checkpoints")
        for name in missing:
            target = ROOT / name
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".part")
            with archive.open(name) as source, open(temporary, "wb") as destination:
                shutil.copyfileobj(source, destination)
            if sha256(temporary) != expected[name]["sha256"]:
                raise ValueError(f"Checksum failed: {name}")
            temporary.replace(target)
    print("Installed and verified four models in:", ROOT / "models")
    print("Next: python predict.py --check-model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--archive", type=Path, help="Downloaded brain_tumor_baseline_models_v1.zip")
    group.add_argument("--url", help="Direct HTTPS download URL; private assets should be downloaded in a browser first.")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "model_bundle_manifest.json").read_text())
    if args.archive:
        install(args.archive)
        return
    url = args.url or manifest.get("download_url")
    if not url:
        parser.error("Download the shared model ZIP, then use --archive /path/to/brain_tumor_baseline_models_v1.zip")
    if not url.startswith("https://"):
        parser.error("Use an HTTPS download URL")
    with tempfile.TemporaryDirectory(prefix="brats_model_download_") as directory:
        path = Path(directory) / manifest["filename"]
        urllib.request.urlretrieve(url, path)
        install(path)


if __name__ == "__main__":
    main()
