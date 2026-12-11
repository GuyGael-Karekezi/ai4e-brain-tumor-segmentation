"""HTTP regressions with synthetic MRI volumes and deterministic fake inference."""

from __future__ import annotations

import base64
import io
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import uvicorn
from PIL import Image

UI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UI_ROOT))
import app as ui

SHAPE = (240, 240, 155)
MODALITIES = ("t1n", "t1c", "t2w", "t2f")


def volume_bytes(data, affine=None, compressed=True):
    with tempfile.TemporaryDirectory(prefix="ijulu-volume-") as directory:
        path = Path(directory) / ("volume.nii.gz" if compressed else "volume.nii")
        nib.save(nib.Nifti1Image(data, np.eye(4) if affine is None else affine), path)
        return path.read_bytes()


class UploadPredictionRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = np.zeros(SHAPE, dtype=np.float32)
        data[118:122, 118:122, 75:79] = np.arange(1, 65, dtype=np.float32).reshape(4, 4, 4)
        cls.valid = volume_bytes(data)
        cls.valid_plain = volume_bytes(data, compressed=False)
        cls.wrong_shape = volume_bytes(np.zeros((240, 240, 154), dtype=np.float32))
        cls.wrong_spacing = volume_bytes(data, np.diag([2.0, 1.0, 1.0, 1.0]))
        shifted = np.eye(4)
        shifted[0, 3] = 10
        cls.wrong_affine = volume_bytes(data, shifted)
        nonfinite = data.copy()
        nonfinite[0, 0, 0] = np.nan
        cls.nonfinite = volume_bytes(nonfinite)
        flipped_affine = np.diag([-1.0, 1.0, 1.0, 1.0])
        flipped_affine[0, 3] = 239
        cls.flipped = volume_bytes(np.flip(data, axis=0), flipped_affine)
        cls.auth = patch.multiple(ui, DEMO_USERNAME="", DEMO_PASSWORD="")
        cls.auth.start()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            cls.port = listener.getsockname()[1]
        cls.server = uvicorn.Server(uvicorn.Config(ui.app, host="127.0.0.1", port=cls.port,
                                                 log_level="critical", lifespan="off"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.monotonic() + 10
        while not cls.server.started:
            if time.monotonic() >= deadline:
                raise RuntimeError("Regression HTTP server did not start.")
            time.sleep(0.05)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        cls.auth.stop()

    def setUp(self):
        self.stack = ExitStack()
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="ijulu-api-")))
        self.stack.enter_context(patch.multiple(
            ui,
            SAMPLE_CASES_DIR=self.directory / "samples",
            UPLOADS_DIR=self.directory / "uploads",
            PREDICTIONS_DIR=self.directory / "predictions",
            VOLUME_CACHE={}, STATS_CACHE={}, RECENT_CASES=OrderedDict(),
            MODEL_CACHE={"2d": object(), "2.5d": object()},
            MODEL_INFO={"2d": {"selected_epoch": 0}, "2.5d": {"selected_epoch": 0}},
        ))

    def tearDown(self):
        ui.VOLUME_CACHE.clear()
        ui.STATS_CACHE.clear()
        self.stack.close()

    def request(self, route, payload=None, content_type="application/json"):
        data = json.dumps(payload).encode() if isinstance(payload, dict) else payload
        headers = {"Content-Type": content_type} if data is not None else {}
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}" + route, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as response:
            with response:
                return response.code, json.load(response)

    def upload(self, replacements=None, plain=False):
        replacements = replacements or {}
        boundary = "ijulu-regression-boundary"
        chunks = [f'--{boundary}\r\nContent-Disposition: form-data; name="case_name"\r\n\r\nregression\r\n'.encode()]
        for modality in MODALITIES:
            content, suffix = replacements.get(modality, (self.valid_plain, ".nii") if plain else (self.valid, ".nii.gz"))
            chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{modality}"; filename="{modality}{suffix}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode())
            chunks.extend([content, b"\r\n"])
        chunks.append(f"--{boundary}--\r\n".encode())
        return self.request("/api/upload", b"".join(chunks), "multipart/form-data; boundary=" + boundary)

    def assert_not_published(self):
        self.assertEqual(self.request("/api/cases")[1]["cases"], [])
        self.assertFalse(any(ui.UPLOADS_DIR.iterdir()) if ui.UPLOADS_DIR.exists() else False)
        self.assertEqual(list(self.directory.glob(".ijulu-upload-*")), [])
        self.assertFalse(ui.VOLUME_CACHE, "Rejected uploads must not populate the volume cache.")

    def test_malformed_file_rejected_in_each_modality(self):
        for modality in MODALITIES:
            with self.subTest(modality=modality):
                status, result = self.upload({modality: (b"invalid-nifti", ".nii.gz")})
                self.assertEqual(status, 400)
                self.assertIn(modality, result["detail"])
                self.assert_not_published()

    def test_wrong_geometry_rejected_in_each_modality(self):
        for reason, content in (("shape", self.wrong_shape), ("spacing", self.wrong_spacing),
                                ("affine", self.wrong_affine)):
            for modality in MODALITIES:
                with self.subTest(reason=reason, modality=modality):
                    status, result = self.upload({modality: (content, ".nii.gz")})
                    self.assertEqual(status, 400)
                    self.assertIn(modality, result["detail"])
                    self.assert_not_published()

    def test_truncated_or_nonfinite_data_rejected_in_each_modality(self):
        for reason, content, suffix in (("truncated", self.valid_plain[:512], ".nii"),
                                        ("nonfinite", self.nonfinite, ".nii.gz")):
            for modality in MODALITIES:
                with self.subTest(reason=reason, modality=modality):
                    status, result = self.upload({modality: (content, suffix)})
                    self.assertEqual(status, 400)
                    self.assertIn(modality, result["detail"])
                    self.assert_not_published()

    def test_equivalent_grid_with_noncanonical_orientation_is_accepted(self):
        status, result = self.upload({"t1n": (self.flipped, ".nii.gz")})
        self.assertEqual(status, 200)
        self.assertTrue((ui.UPLOADS_DIR / result["case_id"]).is_dir())

    def test_valid_case_is_published_only_after_all_volumes_are_validated(self):
        validate = ui._validate_case_volumes
        staged_modalities = []

        def inspect_staging(files):
            self.assertEqual(ui._discover_cases(), [])
            self.assertTrue(all(not path.resolve().is_relative_to(ui.UPLOADS_DIR.resolve())
                                for path in files.values()))
            staged_modalities.extend(files)
            return validate(files)

        with patch.object(ui, "_validate_case_volumes", side_effect=inspect_staging):
            status, result = self.upload(plain=True)
        self.assertEqual(status, 200)
        self.assertEqual(tuple(staged_modalities), MODALITIES)
        self.assertEqual(len(list((ui.UPLOADS_DIR / result["case_id"]).glob("*.nii"))), 4)
        self.assertEqual(len(self.request("/api/cases")[1]["cases"]), 1)
        self.assertEqual(ui.VOLUME_CACHE, {})
        self.assertEqual(list(self.directory.glob(".ijulu-upload-*")), [])

    def test_upload_predict_slice_force_slice_refreshes_both_cached_overlays(self):
        generation = 0

        def fake_predict(model, files, output_dir, batch_size=4):
            nonlocal generation
            generation += 1
            output_dir.mkdir(parents=True, exist_ok=True)
            paths = {}
            for mode, label in (("raw", 1 if generation == 1 else 2),
                                ("filtered", 1 if generation == 1 else 3)):
                mask = np.zeros(SHAPE, dtype=np.uint8)
                mask[120:122, 120:122, 77:79] = label
                path = output_dir / f"prediction_{mode}.nii.gz"
                nib.save(nib.Nifti1Image(mask, np.eye(4)), path)
                paths[mode] = path
            return paths

        def slice_labels(case_id, mode):
            status, result = self.request(f"/api/slice/{case_id}?z=77&model=2.5d&mask_mode={mode}")
            self.assertEqual(status, 200)
            pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(result["mask_png"]))))
            return set(np.unique(pixels).tolist())

        with patch.object(ui, "predict_case", side_effect=fake_predict):
            status, uploaded = self.upload()
            self.assertEqual(status, 200)
            case_id = uploaded["case_id"]
            payload = {"case_id": case_id, "model": "2.5d"}
            status, first = self.request("/api/predict", payload)
            self.assertEqual(status, 200)
            self.assertFalse(first["cached"])
            for mode in ("raw", "filtered"):
                self.assertEqual(slice_labels(case_id, mode), {0, 1})
            status, cached = self.request("/api/predict", payload)
            self.assertEqual(status, 200)
            self.assertTrue(cached["cached"])
            self.assertEqual(generation, 1)
            status, forced = self.request("/api/predict", {**payload, "force": True})
            self.assertEqual(status, 200)
            self.assertFalse(forced["cached"])
            self.assertEqual(generation, 2)
            self.assertEqual(forced["stats"]["raw"]["oedema_mm3"], 8.0)
            self.assertEqual(forced["stats"]["filtered"]["enhancing_mm3"], 8.0)
            for mode in ("raw", "filtered"):
                self.assertFalse(f"mask:{case_id}:2.5d:{mode}" in ui.VOLUME_CACHE,
                                 f"The {mode} overlay cache was not invalidated.")
            self.assertEqual(slice_labels(case_id, "raw"), {0, 2})
            self.assertEqual(slice_labels(case_id, "filtered"), {0, 3})

    def test_empty_or_oversized_upload_is_rejected_and_cleaned_up(self):
        status, _ = self.upload({"t1n": (b"", ".nii.gz")})
        self.assertEqual(status, 400)
        self.assert_not_published()
        with patch.object(ui, "MAX_UPLOAD_BYTES", 32):
            status, _ = self.upload()
        self.assertEqual(status, 413)
        self.assert_not_published()

    def test_volume_cache_keeps_only_recent_cases(self):
        with patch.object(ui, "MAX_CACHED_CASES", 2):
            for case_id in ("a", "b", "c"):
                ui._touch_case(case_id)
                ui.VOLUME_CACHE[f"{case_id}:t2f"] = {}
                ui.VOLUME_CACHE[f"mask:{case_id}:2.5d:raw"] = np.zeros(1)
            self.assertEqual(sorted(ui.VOLUME_CACHE),
                             ["b:t2f", "c:t2f", "mask:b:2.5d:raw", "mask:c:2.5d:raw"])
            ui._touch_case("b")
            ui._touch_case("d")
            self.assertEqual(sorted(ui.VOLUME_CACHE), ["b:t2f", "mask:b:2.5d:raw"])


if __name__ == "__main__":
    unittest.main()
