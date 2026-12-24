"""Measure real patch training throughput and memory, without evaluating the model."""

import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


archive_path = SOURCE_ARCHIVE
if not archive_path.is_file():
    raise FileNotFoundError(f"Set SOURCE_ARCHIVE to the mounted BraTS-GLI ZIP: {archive_path}")
source_manifest = snapshot / "data/processed/manifests/brats_gli_source_splits.csv"
source_train = pd.read_csv(source_manifest).query("split == 'train'")


def block(in_channels, out_channels):
    return nn.Sequential(nn.Conv3d(in_channels, out_channels, 3, padding=1),
                         nn.InstanceNorm3d(out_channels), nn.LeakyReLU(.01),
                         nn.Conv3d(out_channels, out_channels, 3, padding=1),
                         nn.InstanceNorm3d(out_channels), nn.LeakyReLU(.01))


class PatchUNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (16, 32, 64, 128)
        self.encoders = nn.ModuleList(block(a, b) for a, b in zip((4, *widths), widths))
        self.ups = nn.ModuleList(nn.ConvTranspose3d(a, b, 2, stride=2)
                                 for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.decoders = nn.ModuleList(block(2 * w, w) for w in widths[-2::-1])
        self.head = nn.Conv3d(widths[0], 4, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            if skips:
                x = F.max_pool3d(x, 2)
            x = encoder(x)
            skips.append(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips[:-1])):
            x = decoder(torch.cat((up(x), skip), dim=1))
        return self.head(x)


torch.manual_seed(42)
patch_size = 64
suffixes = ("t1n", "t1c", "t2w", "t2f", "seg")
samples = []
load_start = time.perf_counter()
with zipfile.ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir="/content") as temp:
    members = {Path(name).name: name for name in archive.namelist()}
    for pid in source_train.patient_id.sort_values().head(3):
        volumes = []
        for suffix in suffixes:
            filename = f"{pid}-{suffix}.nii.gz"
            path = Path(temp) / filename
            with archive.open(members[filename]) as source, path.open("wb") as target_stream:
                shutil.copyfileobj(source, target_stream)
            volumes.append(nib.as_closest_canonical(nib.load(path)).get_fdata(dtype=np.float32))
        labels = volumes[-1].astype(np.int64)
        if not np.isin(labels, [0, 1, 2, 3]).all():
            raise ValueError(f"Unexpected label coding in {pid}")
        fg = np.argwhere(labels > 0)
        center = np.median(fg, axis=0).astype(int)
        lo = np.clip(center - patch_size // 2, 0, np.array(labels.shape) - patch_size)
        crop = tuple(slice(int(x), int(x) + patch_size) for x in lo)
        normalized = []
        for volume in volumes[:-1]:
            nonzero = volume != 0
            values = volume[nonzero]
            volume[nonzero] = (values - values.mean()) / max(float(values.std()), 1e-6)
            normalized.append(volume[crop])
        samples.append((torch.from_numpy(np.stack(normalized)[None]), torch.from_numpy(labels[crop].copy()[None])))
load_seconds = time.perf_counter() - load_start

model = PatchUNet().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda")
seconds = []
for step in range(25):
    x, y = samples[step % len(samples)]
    torch.cuda.synchronize()
    if step == 5:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    x, y = x.cuda(), y.cuda()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda"):
        loss = F.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite probe loss")
    if step >= 5:
        seconds.append(time.perf_counter() - start)

probe = dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
             patch=[patch_size] * 3, batch_size=1, parameters=sum(p.numel() for p in model.parameters()),
             archive_load_seconds=load_seconds, source_cases_loaded=len(samples),
             timed_steps=len(seconds), median_step_seconds=float(np.median(seconds)),
             peak_allocated_gpu_mib=torch.cuda.max_memory_allocated() / 1024**2)
probe_path = out / "3d_probe.json"
probe_path.parent.mkdir(parents=True, exist_ok=True)
probe_path.write_text(json.dumps(probe, indent=2))
print(json.dumps(probe, indent=2))
print("Share:", probe_path)
