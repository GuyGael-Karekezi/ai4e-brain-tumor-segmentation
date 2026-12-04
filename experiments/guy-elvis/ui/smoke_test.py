"""Check model startup and HTTP behaviour without using patient data."""

from __future__ import annotations

import base64
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    password = secrets.token_urlsafe(24)
    env = dict(os.environ, DEMO_USERNAME="smoke-test", DEMO_PASSWORD=password)
    authorization = "Basic " + base64.b64encode(("smoke-test:" + password).encode()).decode()
    origin = f"http://127.0.0.1:{port}"
    checks = []

    def request(path, *, authenticated=True, data=None, content_type=None):
        headers = {"Authorization": authorization} if authenticated else {}
        if content_type:
            headers["Content-Type"] = content_type
        message = urllib.request.Request(origin + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(message, timeout=10) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as response:
            return response.code, response.read()

    with tempfile.TemporaryFile(mode="w+b") as log:
        process = subprocess.Popen([sys.executable, str(ROOT / "serve.py"), "--port", str(port)],
                                   cwd=ROOT, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 50
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Temporary UI server exited during startup.")
                try:
                    status, payload = request("/api/health", authenticated=False)
                    if status == 200:
                        break
                except (OSError, urllib.error.URLError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("UI server startup timed out.")
                time.sleep(0.2)
            health = json.loads(payload)
            assert set(health["models"]) == {"2d", "2.5d"}
            checks.append("both checksum-verified models loaded")
            assert request("/", authenticated=False)[0] == 401
            assert request("/api/cases", authenticated=False)[0] == 401
            assert request("/static/app.js", authenticated=False)[0] == 401
            checks.append("pages, assets and case API require configured sign-in")
            assert b"NeuroSeg" in request("/")[1]
            for asset in ("app.js", "styles.css"):
                assert request("/static/" + asset)[0] == 200
            assert request("/api/cases")[0] == 200
            checks.append("authenticated page, assets and case listing work")
            for case_id in ("../outside", "/absolute", "..\\outside"):
                status, _ = request("/api/predict", data=json.dumps({"case_id": case_id}).encode(),
                                    content_type="application/json")
                assert status == 400
            checks.append("unsafe case identifiers rejected")
            boundary = "neuroseg-smoke-boundary"
            parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="case_name"\r\n\r\nsmoke\r\n']
            for modality in ("t1n", "t1c", "t2w", "t2f"):
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{modality}"; filename="{modality}.nii.gz"\r\nContent-Type: application/octet-stream\r\n\r\nnot-a-nifti\r\n')
            parts.append(f"--{boundary}--\r\n")
            uploads = ROOT / "uploads"
            before = set(uploads.iterdir()) if uploads.exists() else set()
            status, _ = request("/api/upload", data="".join(parts).encode(),
                                content_type="multipart/form-data; boundary=" + boundary)
            assert status == 400
            after = set(uploads.iterdir()) if uploads.exists() else set()
            assert after == before
            checks.append("invalid MRI uploads rejected and cleaned up")
            print(json.dumps({"passed": checks, "patient_data_used": False}))
        except Exception:
            process.terminate()
            process.wait(timeout=10)
            log.seek(0)
            print(log.read().decode("utf-8", errors="replace"), file=sys.stderr)
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


if __name__ == "__main__":
    main()
