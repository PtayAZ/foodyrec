"""Temporary synthetic fixtures only; never add interactions to the research dataset."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_MODELS = all(importlib.util.find_spec(x) is not None for x in ['torch', 'torch_geometric', 'scipy'])


@unittest.skipUnless(HAS_MODELS, 'Model environment with PyG required')
class TMLPTests(unittest.TestCase):
    def test_pruning_only_removes_relations_and_normalizes(self):
        import numpy as np
        from foodyrec.models.tmlp_adapter import upstream, normalized_knn, prune_topology
        _, tools, _ = upstream()
        rng = np.random.default_rng(7)
        initial = .1*normalized_knn(rng.normal(size=(12, 6)), 5)+.9*normalized_knn(rng.normal(size=(12, 8)), 5)
        kept, output = prune_topology(initial, tools, 3)
        self.assertLessEqual(kept.nnz, initial.nnz)
        self.assertTrue(np.allclose(output.sum(axis=1), 1))
        self.assertEqual((kept.sign()-kept.sign().multiply(initial.sign())).nnz, 0)
        self.assertTrue(np.all(np.diff(kept.indptr) <= 3))
        with self.assertRaises(ValueError):
            prune_topology(initial, tools, 1)

    def test_mutual_information_compatibility_matches_explicit_formula(self):
        import numpy as np
        import scipy.sparse as sp
        from foodyrec.models.tmlp_adapter import upstream
        _, tools, _ = upstream()
        a = np.array([[.5, .5, 0, 0], [.25, .5, .25, 0], [0, .5, .5, 0], [0, 0, .5, .5]])
        actual = tools.get_mutual_information(sp.csr_matrix(a)).toarray()
        expected = np.zeros_like(a)
        p = a.sum(axis=1)/len(a)
        for i, j in zip(*a.nonzero()):
            if i == j:
                continue
            for left in [False, True]:
                for right in [False, True]:
                    joint = np.mean(((a[i] > 0) == left) & ((a[j] > 0) == right))
                    margin = (p[i] if left else 1-p[i])*(p[j] if right else 1-p[j])
                    expected[i, j] += joint*np.log(joint/(margin+1e-10)+1e-10)
        self.assertTrue(np.allclose(actual, expected))

    def test_missing_image_is_excluded_from_image_knn_and_image_mlp(self):
        import numpy as np
        import scipy.sparse as sp
        import torch
        from foodyrec.models.tmlp_adapter import create_tmlp, prepare_topology
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            features = root / 'features'
            features.mkdir()
            rng = np.random.default_rng(7)
            image = rng.normal(size=(12, 12)).astype('float32')
            image[0] = 0
            mask = np.arange(len(image)) != 0
            np.save(features / 'image.npy', image)
            np.save(features / 'text.npy', rng.normal(size=image.shape).astype('float32'))
            np.save(features / 'image_mask.npy', mask)
            pruned, _ = prepare_topology(features, 'test', image_weight=1, prune=False, root=root)
            initial = sp.load_npz(pruned.with_name('initial.npz'))
            self.assertEqual(initial[0, :].nnz + initial[:, 0].nnz, 0)
            self.assertEqual(initial[1:, 1:].nnz, 110)
            edges = [{'user_id': i % 3, 'item_id': i} for i in range(12)]
            model, _, _ = create_tmlp(edges, 3, 12, features, pruned, 3)
            outputs = model.vgmlp(torch.ones((12, 64)))
            self.assertEqual(torch.count_nonzero(outputs[0]).item(), 0)
            self.assertGreater(torch.count_nonzero(outputs[1:]).item(), 0)
            self.assertTrue(torch.isfinite(model.full_sort_predict((torch.arange(3),))).all())

    def test_original_forward_loss_and_scoring(self):
        import numpy as np
        import torch
        import torch.nn.functional as F
        from foodyrec.models.tmlp_adapter import create_tmlp
        torch.set_num_threads(2)
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            features = Path(tmp)/'features'; features.mkdir()
            rng = np.random.default_rng(7)
            np.save(features/'image.npy', rng.normal(size=(12, 80)).astype('float32'))
            np.save(features/'text.npy', rng.normal(size=(12, 70)).astype('float32'))
            adj = features/'adj.pt'
            torch.save(torch.eye(12).to_sparse(), adj)
            edges = [{'user_id': u, 'item_id': i} for u in range(3) for i in range(u*4, u*4+4)]
            model, _, _ = create_tmlp(edges, 3, 12, features, adj, 3)
            model.eval()
            ue, ie = model.forward()
            scores = model.full_sort_predict((torch.arange(3),))
            self.assertTrue(torch.allclose(scores, ue@ie.T))
            # Explicit normalized propagation verifies graph/ID offsets and two CF hops.
            vf = model.vgmlp(model.MLP_v1(F.leaky_relu(model.MLP_v(model.v_feat))))
            tf = model.tgmlp(model.MLP_t1(F.leaky_relu(model.MLP_t(model.t_feat))))
            x = F.normalize(torch.cat((model.gcn.preference, torch.cat((vf, tf, model.item_id_embedding.weight), 1)), 0))
            src, dst = model.edge_index
            degree = torch.bincount(src, minlength=15).float()
            weights = degree[src].rsqrt()*degree[dst].rsqrt()
            a = torch.sparse_coo_tensor(torch.stack([dst, src]), weights, (15, 15)).coalesce()
            first = torch.sparse.mm(a, x)
            expected = x+first+torch.sparse.mm(a, first)
            self.assertTrue(torch.allclose(torch.cat((ue, ie)), expected, atol=1e-6))
            batch = (torch.tensor([0, 1, 2]), torch.tensor([0, 4, 8]), torch.tensor([5, 9, 1]))
            loss = model.calculate_loss(batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for param in [model.gcn.preference, model.item_id_embedding.weight, model.MLP_v.weight, model.MLP_t.weight]:
                self.assertGreater(float(param.grad.norm()), 0)
            # Topology is additional supervision, not message passing in forward/scoring.
            model.adj_tensor = torch.ones((12, 12)).to_sparse()
            self.assertTrue(torch.allclose(model.full_sort_predict((torch.arange(3),)), scores))
            self.assertNotAlmostEqual(float(model.calculate_loss(batch).detach()), float(loss.detach()), places=5)


if __name__ == '__main__':
    unittest.main()
