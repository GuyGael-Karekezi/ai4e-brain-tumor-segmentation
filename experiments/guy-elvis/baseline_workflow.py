"""Short notebook actions that reload settings and saved artifacts on every call.

The notebook needs no variables left over from previous cells. Required inputs
are files: settings, data caches, slice index, and trained checkpoints.
"""
from pathlib import Path
import inspect
import json
import os
import platform
import shutil
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import pandas as pd
import torch
import baseline as b
from baseline_inference import load_baseline

class Project:
    """Load everything needed for one notebook action from disk."""

    @classmethod
    def open(cls, project_root=None):
        if project_root is None:
            start = Path.cwd().resolve()
            candidates = [start, *start.parents]
            project_root = next((p for p in candidates if (p / 'baseline_settings.json').exists()), None)
        if project_root is None:
            raise FileNotFoundError('Open the notebook from the project folder containing baseline_settings.json')
        return cls(project_root)

    def __init__(self, project_root):
        self.root = Path(project_root).resolve()
        self.settings_path = self.root / 'baseline_settings.json'
        self.settings = json.loads(self.settings_path.read_text(encoding='utf-8'))
        self._validate_settings()
        self.cache = self._path(self.settings['cache_root'])
        self.source_cache = self.cache / 'processed_2d/source'
        self.target_cache = self.cache / 'processed_2d/target'
        self.run = self._path(self.settings['output_root']) / self.settings['run_name']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.data_project_root = self._path(self.settings.get('data_project_root', '../..'))
        self.source, self.target, self.budgets = b.read_cohorts(self.data_project_root)
        self.source_train = self.source.loc[self.source.split == 'train'].reset_index(drop=True)
        self.source_validation = self.source.loc[self.source.split == 'validation'].reset_index(drop=True)
        self.target_dev = self.target.loc[self.target.split != 'test'].reset_index(drop=True)
        self.target_validation = self.target.loc[self.target.split == 'validation'].reset_index(drop=True)

    def _path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def _validate_settings(self):
        for key in ('base_channels', 'batch_size', 'inference_batch_size', 'source_epochs', 'source_samples_per_epoch', 'adaptation_epochs', 'adaptation_samples_per_epoch'):
            if not isinstance(self.settings[key], int) or self.settings[key] < 1:
                raise ValueError(f'{key} must be a positive integer')
        name = self.settings['run_name']
        if not isinstance(name, str) or not name or Path(name).name != name or (name in ('.', '..')):
            raise ValueError('run_name must be a single folder name')
        if not 0 < self.settings['small_min_coverage'] <= 1 or self.settings['small_max_mm3'] <= 0:
            raise ValueError('Invalid small-component thresholds')

    def save_settings(self):
        """Persist edits; the next cell automatically reloads these settings."""
        self._validate_settings()
        b.atomic_json(self.settings_path, self.settings)
        print('Saved settings:', self.settings_path)

    def _require_cache(self, frame, cache_root):
        status = b.cache_status(frame, cache_root)
        if status['ready'] != len(frame):
            raise FileNotFoundError(f'Prepare the missing data cache first: {cache_root}\n{status}')

    def status(self):
        """Read-only inventory; safe to run after any kernel restart."""
        print('Project:', self.root)
        print('Device:', self.device)
        if self.device.type == 'cuda':
            print('GPU:', torch.cuda.get_device_name(0))
        print('Source cache:', b.cache_status(self.source, self.source_cache))
        print('Target development cache:', b.cache_status(self.target_dev, self.target_cache))
        print('Source best checkpoint:', (self.run / 'source/best.pt').exists() or (self.root / 'models/source/best.pt').exists())
        print('Portable baseline export:', (self.run / 'exports/source/model_info.json').exists() or (self.root / 'models/source/model_info.json').exists())
        parent = self.cache
        while not parent.exists():
            parent = parent.parent
        print('Free cache disk GiB:', round(shutil.disk_usage(parent).free / 1024 ** 3, 1))
        return self.settings

    def _index_signature(self):
        import hashlib
        records = []
        for pid in self.source_train.patient_id:
            for name in ('images.npy', 'mask.npy', 'metadata.json'):
                path = self.source_cache / pid / name
                stat = path.stat()
                records.append((pid, name, stat.st_size, stat.st_mtime_ns))
        payload = json.dumps([b.PREPROCESS_VERSION, records]).encode()
        return hashlib.sha256(payload).hexdigest()

    def index_source(self):
        """Save the expensive source scan to disk so it survives a kernel restart."""
        self._require_cache(self.source_train, self.source_cache)
        index_path = self.cache / 'indexes/source_train.csv'
        signature_path = self.cache / 'indexes/source_train.json'
        signature = self._index_signature()
        if index_path.exists() and signature_path.exists():
            saved = json.loads(signature_path.read_text())
            if saved.get('cache_signature') == signature and saved.get('csv_sha256') == b.file_sha256(index_path):
                index = pd.read_csv(index_path)
                print('Loaded saved slice index:', index_path)
                return index
        index = b.slice_index(self.source_train, self.source_cache)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = index_path.with_suffix('.csv.tmp')
        index.to_csv(temporary, index=False)
        os.replace(temporary, index_path)
        b.atomic_json(signature_path, {'cache_signature': signature, 'csv_sha256': b.file_sha256(index_path)})
        print('Saved slice index:', index_path, 'Slices:', len(index))
        return index

    def _model(self):
        b.seed_everything(self.settings['seed'])
        return b.UNet2D(self.settings['base_channels']).to(self.device)

    def _config(self, stage, train, validation, source_checkpoint=None):
        s = self.settings
        prefix = 'source' if stage == 'source' else 'adaptation'
        manifests = self.data_project_root / 'data/processed/manifests'
        config = {'seed': s['seed'], 'base_channels': s['base_channels'], 'batch_size': s['batch_size'], 'inference_batch_size': s['inference_batch_size'], 'epochs': s[f'{prefix}_epochs'], 'samples_per_epoch': s[f'{prefix}_samples_per_epoch'], 'learning_rate': s[f'{prefix}_learning_rate'], 'weight_decay': s['weight_decay'], 'stage': stage, 'train_ids': sorted(train.patient_id), 'validation_ids': sorted(validation.patient_id), 'manifest_sha256': {p.name: b.file_sha256(p) for p in sorted(manifests.glob('*.csv'))}, 'environment': {'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__, 'device': str(self.device)}, 'preprocessing': b.PREPROCESS_VERSION, 'modalities': list(b.MODALITIES), 'sampling': '50% positive and 50% negative slices, with replacement', 'loss': 'foreground soft Dice + four-class cross-entropy', 'augmentation': 'paired flips/90-degree rotations; MRI scale/shift', 'checkpoint_metric': 'patient mean WT/TC/ET Dice; both-empty=1'}
        if source_checkpoint:
            config['initial_source_sha256'] = b.file_sha256(source_checkpoint)
        return config

    def inspect_batch(self):
        """Load a batch and check alignment and model output shapes."""
        import matplotlib.pyplot as plt
        index = self.index_source()
        positive = index.loc[index.tumor_pixels > 0].head(1)
        dataset = b.SliceDataset(positive, self.source_cache)
        x, y = dataset[0]
        model = self._model()
        with torch.no_grad():
            logits, features = model(x[None].to(self.device), return_features=True)
        print('MRI:', x.shape, 'Mask:', y.shape, 'Logits:', logits.shape, 'Features:', features.shape)
        figure, axes = plt.subplots(1, 5, figsize=(15, 3))
        for i, name in enumerate(b.MODALITIES):
            axes[i].imshow(np.rot90(x[i].numpy()), cmap='gray')
            axes[i].set_title(name)
        axes[4].imshow(np.rot90(y.numpy()), vmin=0, vmax=3, cmap='tab10')
        axes[4].set_title('Reference mask')
        for axis in axes:
            axis.axis('off')
        plt.show()
        dataset.open_arrays.clear()

    def overfit_check(self, steps=150):
        """Train a disposable model on a few slices; never save it as the baseline."""
        import matplotlib.pyplot as plt
        index = self.index_source()
        index = index.loc[index.tumor_pixels > 0].head(min(4, self.settings['batch_size']))
        dataset = b.SliceDataset(index, self.source_cache)
        x = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(self.device)
        y = torch.stack([dataset[i][1] for i in range(len(dataset))]).to(self.device)
        model = self._model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        losses = []
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = b.dice_ce_loss(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if (step + 1) % 25 == 0:
                print('Tiny-subset step:', step + 1, 'Loss:', losses[-1])
        with torch.no_grad():
            prediction = model(x).argmax(1).cpu().numpy()
        print('Tiny-subset foreground Dice:', b.binary_dice(prediction > 0, y.cpu().numpy() > 0))
        figure, axes = plt.subplots(1, 3, figsize=(11, 3))
        axes[0].plot(losses)
        axes[0].set_title('Loss')
        axes[1].imshow(y[0].cpu(), vmin=0, vmax=3, cmap='tab10')
        axes[1].set_title('Reference')
        axes[2].imshow(prediction[0], vmin=0, vmax=3, cmap='tab10')
        axes[2].set_title('Prediction')
        plt.show()
        dataset.open_arrays.clear()

    def benchmark(self, steps=10):
        """Measure this machine with disposable weights, then save the result."""
        index = self.index_source()
        self._require_cache(self.source_validation, self.source_cache)
        loader = b.make_loader(index, self.source_cache, self.settings['batch_size'], self.settings['source_samples_per_epoch'], self.settings['seed'])
        model = self._model()
        result = b.resource_benchmark(model, loader, self.device, steps)
        started = time.perf_counter()
        b.evaluate(model, self.source_validation.head(1), self.source_cache, self.device, self.settings['inference_batch_size'])
        result['estimated_full_source_validation_seconds'] = (time.perf_counter() - started) * len(self.source_validation)
        b.atomic_json(self.run / 'benchmark.json', result)
        print(json.dumps(result, indent=2))
        loader.dataset.open_arrays.clear()
        return result

    def train_source(self):
        """Start or resume from disk, then automatically export the best baseline."""
        index = self.index_source()
        self._require_cache(self.source_validation, self.source_cache)
        run_dir = self.run / 'source'
        loader = b.make_loader(index, self.source_cache, self.settings['batch_size'], self.settings['source_samples_per_epoch'], self.settings['seed'])
        model = self._model()
        try:
            history = b.fit(model, loader, self.source_validation, self.source_cache, self.device, run_dir, self._config('source', self.source_train, self.source_validation), resume=(run_dir / 'last.pt').exists())
        finally:
            loader.dataset.open_arrays.clear()
        self.export_model('source')
        return history

    def train_adaptation(self, budget):
        """Run one budget independently; automatically resume an existing run."""
        if budget not in (5, 10, 20):
            raise ValueError('Choose budget 5, 10, or 20')
        checkpoint = self._checkpoint('source')
        if not checkpoint.exists():
            raise FileNotFoundError('A trained source/best.pt is required before fine-tuning')
        frame = self.budgets[budget]
        self._require_cache(frame, self.target_cache)
        self._require_cache(self.target_validation, self.target_cache)
        index = b.slice_index(frame, self.target_cache)
        loader = b.make_loader(index, self.target_cache, self.settings['batch_size'], self.settings['adaptation_samples_per_epoch'], self.settings['seed'])
        method = f'standard_ft_{budget}'
        run_dir = self.run / method
        model = self._model()
        try:
            history = b.fit(model, loader, self.target_validation, self.target_cache, self.device, run_dir, self._config(method, frame, self.target_validation, checkpoint), initial_checkpoint=checkpoint, resume=(run_dir / 'last.pt').exists())
        finally:
            loader.dataset.open_arrays.clear()
        self.export_model(method)
        return history

    def learning_curves(self):
        """Read the CSV saved by training; no live training variables are needed."""
        import matplotlib.pyplot as plt
        path = self.run / 'source/history.csv'
        if not path.exists():
            raise FileNotFoundError('Train the source model before plotting its saved history')
        history = pd.read_csv(path)
        figure, axes = plt.subplots(1, 2, figsize=(10, 3))
        axes[0].plot(history.epoch, history.loss)
        axes[0].set_title('Source loss')
        axes[1].plot(history.epoch, history.validation_macro_dice)
        axes[1].set_title('3D validation Dice')
        plt.show()
        return history.tail()

    def report(self, method='source', split='source_validation', save_predictions=False):
        """Load a saved checkpoint and evaluate development data only."""
        if method not in ('source', 'standard_ft_5', 'standard_ft_10', 'standard_ft_20'):
            raise ValueError('Unknown method')
        if split == 'source_validation':
            frame, cache = (self.source_validation, self.source_cache)
        elif split == 'target_validation':
            frame, cache = (self.target_validation, self.target_cache)
        else:
            raise ValueError('Use final_test() for the held-out test set')
        checkpoint = self._checkpoint(method)
        if not checkpoint.exists():
            raise FileNotFoundError(f'Train this method first: {checkpoint}')
        self._require_cache(frame, cache)
        model = self._model()
        b.load_weights(model, checkpoint)
        name = 'source_only' if method == 'source' and split == 'target_validation' else method
        per_patient, summary = b.evaluate(model, frame, cache, self.device, self.settings['inference_batch_size'], detailed=True, output_dir=self.run / name / split, save_predictions=save_predictions, small_max_mm3=self.settings['small_max_mm3'], small_coverage=self.settings['small_min_coverage'])
        print(json.dumps(summary, indent=2))
        return per_patient

    def comparison(self):
        rows = []
        for method in ('source_only', 'standard_ft_5', 'standard_ft_10', 'standard_ft_20'):
            path = self.run / method / 'target_validation/summary.json'
            if path.exists():
                rows.append({'method': method, **json.loads(path.read_text())})
        if not rows:
            print('No saved target validation reports yet. Run the desired report cells after training.')
            return pd.DataFrame()
        frame = pd.DataFrame(rows)
        frame.to_csv(self.run / 'validation_comparison.csv', index=False)
        columns = ['method', 'macro_dice', 'dice_WT_mean', 'dice_TC_mean', 'dice_ET_mean']
        print(frame[columns].to_string(index=False))
        return frame

    def inspect_prediction(self, method='source', split='source_validation'):
        """Plot the first validation patient using saved weights after any restart."""
        import matplotlib.pyplot as plt
        if method not in ('source', 'standard_ft_5', 'standard_ft_10', 'standard_ft_20'):
            raise ValueError('Unknown method')
        if split == 'source_validation':
            frame, cache = (self.source_validation, self.source_cache)
        elif split == 'target_validation':
            frame, cache = (self.target_validation, self.target_cache)
        else:
            raise ValueError('Choose source_validation or target_validation')
        checkpoint = self._checkpoint(method)
        if not checkpoint.exists():
            raise FileNotFoundError('Train the method before inspecting predictions')
        patient = frame.iloc[0].patient_id
        self._require_cache(frame.head(1), cache)
        model = self._model()
        b.load_weights(model, checkpoint)
        b.plot_patient(model, cache / patient, self.device, self.settings['inference_batch_size'])
        plt.show()

    def export_model(self, method="source"):
        """Save weights, architecture, preprocessing contract, loader, and a ZIP."""
        if method not in ("source", "standard_ft_5", "standard_ft_10", "standard_ft_20",
                          "size_weighted_ft_5", "size_weighted_ft_10", "size_weighted_ft_20",
                          "context_25d_ft_20", "context_25d_oversampled_ft_20"):
            raise ValueError("Unknown method")
        checkpoint_path = self.run / method / "best.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError("No trained checkpoint exists yet; train the method before exporting")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        folder = self.run / "exports" / method
        folder.mkdir(parents=True, exist_ok=True)
        b.save_checkpoint(folder / "weights.pt", checkpoint["model"])
        architecture = "from torch import nn\nimport torch\nimport numpy as np\n\n" + "\n\n".join(
            inspect.getsource(item) for item in (b.slice_batch, b.ConvBlock, b.UNet2D)
        )
        (folder / "model.py").write_text(architecture, encoding="utf-8")
        shutil.copyfile(Path(__file__).with_name("baseline_inference.py"), folder / "inference.py")
        info = {"method": method, "architecture": "UNet2D", "base_channels": checkpoint["config"]["base_channels"],
                "input_channels": list(b.MODALITIES), "labels": {"0": "background", "1": "necrotic/non-enhancing core",
                "2": "edema/infiltrated tissue", "3": "enhancing tumor"},
                "preprocessing": b.PREPROCESS_VERSION, "orientation": "RAS", "spacing_mm": [1, 1, 1],
                "input_volume_shape": [240, 240, 155], "normalization": "nonzero z-score per patient and modality; zero background",
                "input_precision": "float16 cache rounding, converted to float32 for inference",
                "selected_epoch": int(checkpoint["epoch"]) + 1, "validation_macro_dice": float(checkpoint["best"]),
                "checkpoint_sha256": b.file_sha256(checkpoint_path), "weights_sha256": b.file_sha256(folder / "weights.pt"),
                "architecture_sha256": b.file_sha256(folder / "model.py"), "training_config": {k: v for k, v in checkpoint["config"].items()
                    if k not in ("train_ids", "validation_ids")}}
        if checkpoint["config"].get("context_radius"):
            info["context_radius"] = checkpoint["config"]["context_radius"]
            info["input_slice_order"] = ["previous", "center", "next"]
        b.atomic_json(folder / "model_info.json", info)
        (folder / "requirements.txt").write_text("torch>=2.5.1\nnumpy>=1.26\nnibabel>=5.2\n", encoding="utf-8")
        (folder / "README.md").write_text(
            "# Saved brain tumor segmentation baseline\n\n"
            "Run from this folder, after installing requirements.txt:\n\n"
            "```python\nfrom inference import load_baseline, predict_nifti\n"
            "model, info = load_baseline('.', device='cpu')\n"
            "files = {'t1n': 'patient-t1n.nii.gz', 't1c': 'patient-t1c.nii.gz',\n"
            "         't2w': 'patient-t2w.nii.gz', 't2f': 'patient-t2f.nii.gz'}\n"
            "prediction = predict_nifti(model, files, 'prediction-RAS.nii.gz')\n```\n\n"
            "Use aligned, skull-stripped released BraTS images. No segmentation mask is needed.\n"
            "Prediction has shape X,Y,Z and labels 0/1/2/3. Its saved coordinates are RAS.\n"
            "For refinement: logits, decoder_features = model(batch, return_features=True).\n",
            encoding="utf-8")
        # Verify the exported architecture and weights can be reloaded immediately.
        load_baseline(folder)
        archive = shutil.make_archive(str(folder), "zip", root_dir=folder)
        print("Saved reusable model:", folder)
        print("Shareable ZIP:", archive)
        return folder

    def load_saved_baseline(self, method='source'):
        """Reload the portable model without training or loading any image data."""
        if method not in ('source', 'standard_ft_5', 'standard_ft_10', 'standard_ft_20'):
            raise ValueError('Unknown method')
        folder = self.run / 'exports' / method
        if not (folder / 'model_info.json').exists():
            folder = self.root / 'models' / method
        if not (folder / 'model_info.json').exists():
            raise FileNotFoundError('Export the trained baseline first; no saved export exists yet')
        return load_baseline(folder, device=self.device)

    def final_test(self):
        """Explicit final action with immutable checkpoint/metric fingerprints."""
        methods = {'source_only': self._checkpoint('source')}
        methods.update({f'standard_ft_{n}': self._checkpoint(f'standard_ft_{n}') for n in (5, 10, 20)})
        if not all((path.exists() for path in methods.values())):
            raise FileNotFoundError('Complete source and all three adaptation baselines before final testing')
        protocol = {'checkpoints': {name: b.file_sha256(path) for name, path in methods.items()}, 'test_ids': sorted(self.target.loc[self.target.split == 'test', 'patient_id']), 'small_max_mm3': self.settings['small_max_mm3'], 'small_min_coverage': self.settings['small_min_coverage'], 'dice_both_empty': 1, 'hd95_one_empty': 'infinity', 'hd95_both_empty': 'undefined', 'small_connectivity': 26, 'small_matching': 'reference-component coverage', 'postprocessing': 'none'}
        path = self.run / 'final_protocol.json'
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError('Checkpoint or metric settings differ from the frozen test protocol')
        b.atomic_json(path, protocol)
        frame = self.target.loc[self.target.split == 'test'].reset_index(drop=True)
        self._require_cache(frame, self.target_cache)
        rows = []
        for method, checkpoint in methods.items():
            model = self._model()
            b.load_weights(model, checkpoint)
            per_patient, summary = b.evaluate(model, frame, self.target_cache, self.device, self.settings['inference_batch_size'], detailed=True, output_dir=self.run / method / 'target_test', save_predictions=True, small_max_mm3=self.settings['small_max_mm3'], small_coverage=self.settings['small_min_coverage'])
            per_patient = per_patient.merge(frame[['patient_id', 'center']], on='patient_id', validate='one_to_one')
            per_patient.to_csv(self.run / method / 'target_test/per_patient.csv', index=False)
            rows.append({'method': method, **summary})
        result = pd.DataFrame(rows)
        result.to_csv(self.run / 'test_comparison.csv', index=False)
        return result

    def _checkpoint(self, method):
        """Prefer a new training run, otherwise use the installed original model."""
        generated = self.run / method / "best.pt"
        installed = self.root / "models" / method / "best.pt"
        if generated.exists():
            return generated
        if installed.exists():
            return installed
        raise FileNotFoundError(
            "No saved checkpoint. Run install_models.py with the shared model archive, "
            "or train the selected method first."
        )
