"""Check independent cells, disk settings, and reusable model exports."""
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import torch
import baseline as b
from baseline_workflow import Project
from baseline_inference import load_baseline
ROOT = Path(__file__).resolve().parents[1]

class IndependentNotebookTests(unittest.TestCase):

    def test_every_default_cell_runs_with_a_fresh_namespace(self):
        notebook = json.loads((ROOT / 'baseline.ipynb').read_text(encoding='utf-8'))
        for number, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                with self.subTest(cell=number):
                    ast.parse(source)
                    project = MagicMock(spec=Project)
                    project.settings = {}
                    project.load_saved_baseline.return_value = (MagicMock(), {'architecture': 'UNet2D', 'selected_epoch': 1, 'input_channels': list(b.MODALITIES)})
                    with patch.object(Project, 'open', return_value=project):
                        exec(compile(source, f'notebook cell {number}', 'exec'), {})

    def test_no_execution_switches_remain(self):
        notebook = json.loads((ROOT / 'baseline.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                tree = ast.parse(''.join(cell['source']))
                switches = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
                self.assertTrue(switches.isdisjoint({'RUN', 'SAVE_CHANGES'}))

    def test_action_cells_dispatch_without_earlier_cells(self):
        notebook = json.loads((ROOT / 'baseline.ipynb').read_text(encoding='utf-8'))
        methods = {'status': 'status', 'index_source': 'index_source', 'inspect_batch': 'inspect_batch', 'overfit_check': 'overfit_check', 'benchmark': 'benchmark', 'train_source': 'train_source', 'learning_curves': 'learning_curves', 'source_report': 'report', 'inspect_prediction': 'inspect_prediction', 'export_source': 'export_model', 'load_saved_baseline': 'load_saved_baseline', 'transfer_report': 'report', 'final_test': 'final_test', **{f'adapt_{n}': 'train_adaptation' for n in (5, 10, 20)}, **{f'report_{n}': 'report' for n in (5, 10, 20)}}
        for cell in notebook['cells']:
            action = cell.get('metadata', {}).get('baseline_action')
            if not action:
                continue
            with self.subTest(action=action):
                project = MagicMock(spec=Project)
                project.load_saved_baseline.return_value = (MagicMock(), {'architecture': 'UNet2D', 'selected_epoch': 1, 'input_channels': list(b.MODALITIES)})
                source = ''.join(cell['source'])
                with patch.object(Project, 'open', return_value=project):
                    exec(compile(source, 'independent action', 'exec'), {})
                getattr(project, methods[action]).assert_called_once()

class ModelPersistenceTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        configuration = json.loads((ROOT / 'baseline_settings.json').read_text())
        configuration.update(cache_root='data/cache', data_project_root='.')
        (self.root / 'baseline_settings.json').write_text(json.dumps(configuration))
        manifests = self.root / 'data/processed/manifests'
        manifests.mkdir(parents=True)
        for path in (ROOT.parent.parent / 'data/processed/manifests').glob('*.csv'):
            shutil.copyfile(path, manifests / path.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_settings_survive_new_project_instance(self):
        first = Project.open(self.root)
        first.settings['batch_size'] = 2
        first.save_settings()
        del first
        second = Project.open(self.root)
        self.assertEqual(second.settings['batch_size'], 2)

    def test_export_requires_an_actual_checkpoint(self):
        project = Project.open(self.root)
        with self.assertRaisesRegex(FileNotFoundError, 'No trained checkpoint'):
            project.export_model()

    def test_source_action_saves_exports_and_resumes_in_a_new_project(self):
        import pandas as pd
        project = Project.open(self.root)
        project.device = torch.device('cpu')
        project.settings.update({'base_channels': 2, 'batch_size': 2, 'inference_batch_size': 2, 'source_epochs': 1, 'source_samples_per_epoch': 4})
        project.save_settings()
        for pid in ('training-patient', 'validation-patient'):
            directory = project.source_cache / pid
            directory.mkdir(parents=True)
            x = np.random.default_rng(1).normal(size=(4, 4, 32, 32)).astype(np.float16)
            y = np.zeros((4, 32, 32), dtype=np.uint8)
            y[:2, 10:18, 10:18] = 3
            np.save(directory / 'images.npy', x)
            np.save(directory / 'mask.npy', y)
            b.atomic_json(directory / 'metadata.json', {'preprocessing': b.PREPROCESS_VERSION, 'modalities': list(b.MODALITIES), 'ras_affine': np.eye(4).tolist(), 'spacing_mm': [1, 1, 1]})
        project.source_train = pd.DataFrame({'patient_id': ['training-patient']})
        project.source_validation = pd.DataFrame({'patient_id': ['validation-patient']})
        with patch.object(b, 'IMAGE_SHAPE', (4, 4, 32, 32)), patch.object(b, 'MASK_SHAPE', (4, 32, 32)):
            project.train_source()
            last = project.run / 'source/last.pt'
            self.assertTrue(last.exists())
            self.assertTrue((project.run / 'exports/source.zip').exists())
            saved_time = last.stat().st_mtime_ns
            del project
            fresh = Project.open(self.root)
            fresh.device = torch.device('cpu')
            fresh.source_train = pd.DataFrame({'patient_id': ['training-patient']})
            fresh.source_validation = pd.DataFrame({'patient_id': ['validation-patient']})
            with patch.object(b, 'slice_index', side_effect=AssertionError('reuse saved index')):
                history = fresh.train_source()
            self.assertEqual(len(history), 1)
            self.assertEqual(last.stat().st_mtime_ns, saved_time)
            model, info = fresh.load_saved_baseline()
            self.assertEqual(info['selected_epoch'], 1)
            self.assertEqual(model.feature_channels, 2)

    def test_exported_model_matches_checkpoint_without_training_context(self):
        b.seed_everything(10)
        project = Project.open(self.root)
        model = b.UNet2D(2).eval()
        b.save_checkpoint(project.run / 'source/best.pt', {'model': model.state_dict(), 'epoch': 2, 'best': 0.25, 'config': {'base_channels': 2}})
        folder = project.export_model()
        self.assertTrue(folder.with_suffix('.zip').exists())
        project.settings['base_channels'] = 16
        loaded, info = project.load_saved_baseline()
        loaded = loaded.cpu()
        self.assertEqual(info['base_channels'], 2)
        self.assertEqual(info['selected_epoch'], 3)
        x = torch.randn(2, 4, 32, 32)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x), model(x), rtol=0, atol=0)
        self.assertNotIn('import baseline', (folder / 'model.py').read_text())
        self.assertNotIn('import baseline', (folder / 'inference.py').read_text())
        with open(folder / 'weights.pt', 'ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'weights do not match'):
            load_baseline(folder)

    @unittest.skipUnless(importlib.util.find_spec('nibabel'), 'NiBabel not installed')
    def test_inference_needs_no_mask_and_preserves_axes(self):
        import nibabel as nib
        import baseline_inference as inference
        model = b.UNet2D(2).eval()
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.zero_()
            model.classifier.bias[3] = 10
        images = np.ones((4, 32, 32, 3), dtype=np.float32)
        affine = np.diag([1, 1, 1, 1]).astype(float)
        paths = {m: f'test-{m}.nii.gz' for m in b.MODALITIES}
        with patch.object(inference, 'preprocess_mri', return_value=(images, affine)):
            output = self.root / 'prediction.nii.gz'
            prediction = inference.predict_nifti(model, paths, output, batch_size=2)
        self.assertEqual(prediction.shape, (32, 32, 3))
        self.assertTrue((prediction == 3).all())
        saved = nib.load(output)
        np.testing.assert_array_equal(np.asarray(saved.dataobj), prediction)
        np.testing.assert_allclose(saved.affine, affine)
if __name__ == '__main__':
    unittest.main()
