"""Tests for device placement, epoch checkpointing, and deterministic CPU resume."""
import importlib.util
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import synthetic_workspace as ws  # noqa: E402

HAS_MODELS = all(importlib.util.find_spec(m) for m in ('torch', 'torch_geometric', 'scipy'))


@unittest.skipUnless(HAS_MODELS, 'Model environment with PyG required')
class DeviceAndResumeTests(unittest.TestCase):
    def test_move_model_moves_sparse_and_nested_container_tensors(self):
        import torch
        import torch.nn as nn
        from foodyrec.models.factory import move_model

        class Dummy(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(2, 2))
                self.adj = torch.eye(3).to_sparse()
                self.bag = {'v': torch.zeros(2), 'list': [torch.ones(1), ('nested', torch.eye(2).to_sparse())]}
                self.device = 'cpu'

        seen_devices = []
        orig_to = torch.Tensor.to

        def spy_to(tensor, *args, **kwargs):
            if args and isinstance(args[0], (str, torch.device)):
                seen_devices.append((tensor.is_sparse, str(args[0])))
            return orig_to(tensor, 'cpu')

        m = Dummy()
        with patch.object(torch.Tensor, 'to', spy_to):
            move_model(m, 'cpu')
        # On CPU->CPU, spy_to is invoked for parameter, direct sparse tensor, dict/list/tuple tensors
        self.assertGreaterEqual(len(seen_devices), 5)
        self.assertIn((True, 'cpu'), seen_devices)
        self.assertEqual(m.device, 'cpu')

    def test_resolve_device_fails_when_cuda_requested_without_gpu(self):
        import torch
        from foodyrec.models.factory import resolve_device
        with patch.object(torch.cuda, 'is_available', return_value=False):
            self.assertEqual(resolve_device('cpu').type, 'cpu')
            self.assertEqual(resolve_device('auto').type, 'cpu')
            with self.assertRaises(RuntimeError):
                resolve_device('cuda')

    def test_checkpoint_save_preserve_tmp_prune_and_stable_config(self):
        import torch
        from foodyrec.models.checkpoint import (
            epoch_checkpoints, latest_checkpoint, load_checkpoint, prune_checkpoints, save_epoch, stable_config,
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ckpt_dir = folder / 'checkpoints'
            ckpt_dir.mkdir(parents=True)
            # Simulate an interrupted prior temp write; save_epoch must preserve it and succeed.
            (ckpt_dir / 'epoch_000001.pt.tmp').write_bytes(b'interrupted')
            p1 = save_epoch(folder, 1, {'epoch': 1, 'v': torch.tensor([1.0])})
            p2 = save_epoch(folder, 2, {'epoch': 2, 'v': torch.tensor([2.0])})
            p3 = save_epoch(folder, 3, {'epoch': 3, 'v': torch.tensor([3.0])})
            self.assertTrue((ckpt_dir / 'epoch_000001.pt.tmp').is_file())
            self.assertEqual(latest_checkpoint(folder), p3)
            self.assertEqual(load_checkpoint(p1)['epoch'], 1)
            prune_checkpoints(folder, 2)
            self.assertEqual(epoch_checkpoints(folder), [p2, p3])
            self.assertFalse(p1.exists())

        cfg_a = {'model': 'tmlp', 'seed': 999, 'threads': 4, 'tmlp_config': {'data_path': '/a', 'device': 'cpu', 'alpha1': 1.2}}
        cfg_b = {'model': 'tmlp', 'seed': 999, 'threads': 8, 'tmlp_config': {'data_path': '/b', 'device': 'cuda', 'alpha1': 1.2}}
        self.assertEqual(stable_config(cfg_a), stable_config(cfg_b))
        cfg_c = {'model': 'tmlp', 'seed': 1999, 'threads': 4, 'tmlp_config': {'data_path': '/a', 'device': 'cpu', 'alpha1': 1.2}}
        self.assertNotEqual(stable_config(cfg_a), stable_config(cfg_c))

    def test_tmlp_stop_and_resume_matches_uninterrupted_run(self):
        import torch
        tmp_a = tempfile.mkdtemp(prefix='foodyrec_full_')
        tmp_b = tempfile.mkdtemp(prefix='foodyrec_resume_')
        try:
            for root_dir in (tmp_a, tmp_b):
                r = ws.build(root_dir)
                ws.cli(r, 'prepare', '--district-ids', '12,13')
                multi = ws.pointer(r, 'reports/scopes/multi-12-13')
                ws.write_features(r, multi, 5)
            ra, rb = Path(tmp_a), Path(tmp_b)
            common = [
                'train', '--model', 'tmlp', '--district-ids', '12,13', '--images-per-item', '5',
                '--seed', '42', '--epochs', '4', '--disable-early-stopping', '--paper-selection',
                '--threads', '2', '--batch-size', '64',
            ]
            ws.cli(ra, *common)
            paused = ws.cli(rb, *common, '--stop-after-epoch', '2')
            self.assertIn('paused_for_resume', paused.stdout)
            resumed = ws.cli(rb, *common, '--resume')
            self.assertIn('Resumed tmlp[full]', resumed.stdout)
            self.assertIn('next_epoch=3', resumed.stdout)

            run_a = json.loads(next((ra / 'artifacts').glob('trained_tmlp_*/run.json')).read_text(encoding='utf-8'))
            run_b = json.loads(next((rb / 'artifacts').glob('trained_tmlp_*/run.json')).read_text(encoding='utf-8'))
            self.assertEqual(run_a['best_epoch'], run_b['best_epoch'])
            self.assertEqual(run_a['metrics'], run_b['metrics'])
            self.assertEqual(len(run_b['history']), 4)
            for ha, hb in zip(run_a['history'], run_b['history']):
                self.assertEqual(ha['epoch'], hb['epoch'])
                self.assertAlmostEqual(ha['train_loss'], hb['train_loss'], places=6)
                self.assertEqual(ha['validation'], hb['validation'])

            pt_a = torch.load(next((ra / 'artifacts').glob('trained_tmlp_*/model.pt')), map_location='cpu', weights_only=True)
            pt_b = torch.load(next((rb / 'artifacts').glob('trained_tmlp_*/model.pt')), map_location='cpu', weights_only=True)
            for k in pt_a['state_dict']:
                self.assertTrue(torch.allclose(pt_a['state_dict'][k], pt_b['state_dict'][k], atol=1e-6), msg=f'Mismatch on {k}')
        finally:
            shutil.rmtree(tmp_a, ignore_errors=True)
            shutil.rmtree(tmp_b, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
