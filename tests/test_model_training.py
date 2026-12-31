"""Toy optimization fixtures stay in temporary directories, never in research DB."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from foodyrec.data.features import save


class CheckpointRetry(unittest.TestCase):
    def test_windows_transient_checkpoint_lock_retries(self):
        original = Path.replace
        calls = []
        def briefly_locked(path, target):
            calls.append(1)
            if len(calls)==1: raise PermissionError('temporary fixture lock')
            return original(path,target)
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'manifest.json'
            with patch.object(Path,'replace',briefly_locked),patch('foodyrec.data.features.time.sleep'):
                save(target,{'real_records_preserved':True})
            self.assertTrue(json.loads(target.read_text())['real_records_preserved'])
            self.assertEqual(len(calls),2)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Run with .venv-models for model tests')
class FullBM3(unittest.TestCase):
    def test_upstream_both_modalities_have_finite_gradients_and_train_graph(self):
        import numpy as np
        import torch
        from foodyrec.models.bm3_adapter import create_bm3
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            rng=np.random.default_rng(42)
            np.save(folder/'image.npy',rng.normal(size=(3,8)).astype('float32'))
            np.save(folder/'text.npy',rng.normal(size=(3,6)).astype('float32'))
            train=[{'user_id':0,'item_id':0},{'user_id':0,'item_id':2},{'user_id':1,'item_id':1}]
            model,_,_=create_bm3(train,2,3,folder,dim=4)
            loss=model.calculate_loss((torch.tensor([0,1]),torch.tensor([0,1]))).mean()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for p in [model.user_embedding.weight,model.item_id_embedding.weight,model.image_trs.weight,model.text_trs.weight]:
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(float(p.grad.norm()),0)
            self.assertEqual(tuple(model.full_sort_predict((torch.arange(2),)).shape),(2,3))
            edges=set(map(tuple,model.norm_adj.indices().T.tolist()))
            self.assertEqual(len(edges),6)
            self.assertNotIn((1,2+2),edges) # Held-out user1-item2 absent.


if __name__=='__main__':unittest.main()
