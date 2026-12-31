"""Pinned TMLP with original forward/loss/scoring and feature-only TPS preprocessing.

Ablation variants (all keep the upstream loss, BPR sampling and scoring):
  full               released preset: image+text MLP branches, TPS-pruned topology (image weight 0.1)
  no_tps             same model, topology = initial normalized kNN graph without TPS pruning
  no_topology_loss   alpha1 = 0, i.e. the topology-aware neighbourhood loss is switched off
  text_only          only the text MLP branch (+ item ID); topology from text features only
  image_only         only the image MLP branch (+ item ID); topology from image features only
"""
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import scipy.sparse as sp
import torch

from foodyrec.paths import CODE_ROOT, ROOT
from foodyrec.data.prepare import digest

VENDOR = CODE_ROOT/'third_party/TMLP'
VARIANTS = ('full', 'no_tps', 'no_topology_loss', 'text_only', 'image_only')
# Number of `<expr>.A` reads per pinned file. The files are SHA-pinned; the count is a second guard.
DENSE_ATTRIBUTE_READS = {'src/utils/tools.py': 2}
IMPORT_REWRITES = {'src/models/TMLP.py': [('from utils.graphmlp import GMLP', 'from _foody_tmlp_graphmlp import GMLP')]}


def dense_attribute_compat(source, relative_path):
    """Rewrite `x.A` (removed for SciPy sparse arrays) to `x.__array__()` at AST-located positions only.

    For np.matrix/ndarray results both expressions return the same ndarray, so released
    behaviour is unchanged. Comments, strings and other identifiers containing '.A' are untouched.
    """
    expected = DENSE_ATTRIBUTE_READS.get(relative_path, 0)
    tree = ast.parse(source)
    spans = sorted(((n.end_lineno, n.end_col_offset) for n in ast.walk(tree)
                    if isinstance(n, ast.Attribute) and n.attr == 'A' and isinstance(n.ctx, ast.Load)), reverse=True)
    if len(spans) != expected:
        raise ValueError(f'{relative_path}: expected {expected} `.A` reads, found {len(spans)}; upstream changed')
    lines = source.splitlines(keepends=True)
    for lineno, end in spans:
        line = lines[lineno - 1]
        if not line.isascii() or line[end - 2:end] != '.A':
            raise ValueError(f'{relative_path}:{lineno}: unexpected `.A` layout')
        lines[lineno - 1] = line[:end - 2] + '.__array__()' + line[end:]
    return ''.join(lines)


def rewrite_imports(source, relative_path):
    for old, new in IMPORT_REWRITES.get(relative_path, []):
        if source.count(old) != 1:
            raise ValueError(f'{relative_path}: import `{old}` not found exactly once; upstream changed')
        source = source.replace(old, new)
    return source


def upstream():
    record = json.loads((VENDOR/'UPSTREAM.json').read_text(encoding='utf-8'))
    for name, sha in record['files_sha256'].items():
        if digest(VENDOR/name) != sha:
            raise ValueError('Pinned TMLP source changed: '+name)
    # Reuse only the generic loader interface already vendored with BM3.
    from foodyrec.models.bm3_adapter import upstream as load_common
    load_common()
    for name, path in [('_foody_tmlp_graphmlp', 'src/utils/graphmlp.py'),
                       ('_foody_tmlp_tools', 'src/utils/tools.py'),
                       ('_foody_tmlp_upstream', 'src/models/TMLP.py')]:
        if name not in sys.modules:
            source_path = VENDOR/path
            spec = importlib.util.spec_from_file_location(name, source_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            source = rewrite_imports(dense_attribute_compat(source_path.read_text(encoding='utf-8'), path), path)
            exec(compile(source, str(source_path), 'exec'), module.__dict__)
    return sys.modules['_foody_tmlp_upstream'].TMLP, sys.modules['_foody_tmlp_tools'], record


def normalized_knn(features, k):
    x = torch.tensor(features, dtype=torch.float32)
    if not torch.isfinite(x).all() or (x.norm(dim=1) <= 0).any():
        raise ValueError('Nonfinite/zero feature row')
    x = torch.nn.functional.normalize(x, dim=1)
    neighbors = torch.topk(x@x.T, k, dim=1).indices.numpy()
    n = len(x)
    binary = sp.coo_matrix((np.ones(n*k), (np.repeat(np.arange(n), k), neighbors.ravel())),
                           shape=(n, n)).tocsr()
    inv = np.power(np.asarray(binary.sum(axis=1)).ravel()+1e-7, -.5)
    return (sp.diags(inv)@binary@sp.diags(inv)).tocsr()


def prune_topology(initial, tools, sampling_k):
    """Match upstream tps.py K>1, including weighted marginals in tools.py."""
    if sampling_k < 2:
        raise ValueError('Use K>=2; upstream K=1 exports indices instead of an adjacency')
    info = tools.get_mutual_information(initial).tocoo()
    info.data = np.exp(info.data)
    totals = np.asarray(info.sum(axis=1)).ravel()
    if (totals <= 0).any():
        raise ValueError('No candidate topological similarity in a row')
    info = info.multiply((1/totals)[:, None]).tocsr()
    selected = tools.get_mutli_sim(info, ratio=1, K=sampling_k)
    rows, cols = [], []
    for i, ns in enumerate(selected):
        rows.extend([i]*len(ns)); cols.extend(ns)
    mask = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=initial.shape).tocsr()
    kept = initial.multiply(mask).tocsr()
    result = tools.get_L_DA(kept).tocsr()
    return kept, result


def variant_topology(variant):
    """(image_weight, prune) for each variant's item-item topology."""
    return {'text_only': (0.0, True), 'image_only': (1.0, True), 'no_tps': (.1, False)}.get(variant, (.1, True))


def topology_folder(feature_hash, knn_k, sampling_k, image_weight=.1, prune=True, root=None):
    name = f'tmlp_topology_{feature_hash[:12]}_knn{knn_k}_sample{sampling_k}'
    if image_weight != .1:
        name += f'_img{image_weight:g}'
    if not prune:
        name += '_noprune'
    return (Path(root) if root else ROOT/'artifacts')/name


def prepare_topology(features, feature_hash, knn_k=10, sampling_k=10, image_weight=.1, prune=True, root=None):
    _, tools, record = upstream()
    folder = topology_folder(feature_hash, knn_k, sampling_k, image_weight, prune, root)
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder/'manifest.json'
    if manifest_path.exists():
        meta = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (meta['feature_manifest_sha256'] != feature_hash or meta['upstream_commit'] != record['commit']
                or meta.get('image_weight', .1) != image_weight or meta.get('pruned', True) != prune):
            raise ValueError('Topology provenance mismatch')
        for name, sha in meta['artifact_sha256'].items():
            if digest(folder/name) != sha:
                raise ValueError('Topology checksum mismatch: '+name)
        return folder/'pruned.pt', meta
    image = np.load(features/'image.npy', allow_pickle=False)
    text = np.load(features/'text.npy', allow_pickle=False)
    if not 1 < knn_k < len(image):
        raise ValueError('knn_k must be between 2 and item count-1')
    parts = []
    if image_weight > 0:
        if not np.isfinite(image).all():
            raise ValueError('Nonfinite image feature row')
        available = np.flatnonzero(np.linalg.norm(image, axis=1) > 0)
        if len(available) == len(image):
            image_adj = normalized_knn(image, knn_k)
        else:
            if len(available) < knn_k:
                raise ValueError('Too few available images for image kNN')
            neighbors = normalized_knn(image[available], knn_k).tocoo()
            image_adj = sp.csr_matrix((neighbors.data, (available[neighbors.row], available[neighbors.col])),
                                      shape=(len(image), len(image)))
        parts.append(image_weight*image_adj)
    if image_weight < 1:
        parts.append((1-image_weight)*normalized_knn(text, knn_k))
    initial = sum(parts[1:], parts[0]).tocsr()
    if prune:
        kept, result = prune_topology(initial, tools, sampling_k)
    else:
        kept, result = initial, tools.get_L_DA(initial).tocsr()
    if not np.isfinite(result.data).all() or not np.allclose(np.asarray(result.sum(axis=1)).ravel(), 1):
        raise ValueError('Invalid TPS output')
    support = kept.sign()
    if (support-support.multiply(initial.sign())).nnz:
        raise ValueError('Pruning introduced a new item relation')
    coo = result.tocoo()
    tensor = torch.sparse_coo_tensor(torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long),
                                    torch.tensor(coo.data, dtype=torch.float32), result.shape,
                                    check_invariants=True).coalesce()
    torch.save(tensor, folder/'pruned.pt')
    sp.save_npz(folder/'initial.npz', initial)
    sp.save_npz(folder/'kept.npz', kept)
    meta = {'feature_manifest_sha256': feature_hash, 'upstream_commit': record['commit'],
            'knn_k': knn_k, 'sampling_k': sampling_k, 'image_weight': image_weight, 'pruned': prune,
            'missing_image_items': int((np.linalg.norm(image, axis=1) == 0).sum()),
            'items': len(image), 'initial_entries': initial.nnz, 'kept_entries': kept.nnz,
            'final_entries_with_self_loops': result.nnz,
            'source': 'verified train-review image features and metadata only; no interaction labels used',
            'implementation': ('upstream TPS K>1; SciPy .A compatibility only. Initial graph uses upstream normalized kNN fusion.'
                               if prune else 'Ablation without TPS: initial normalized kNN fusion, upstream get_L_DA normalization, no pruning.'),
            'caveat': 'tools.py uses weighted adjacency row sums for marginals and binary supports for joint counts; retained to match released code, not replaced by a different paper-formula implementation.',
            'artifact_sha256': {name: digest(folder/name) for name in ['pruned.pt', 'initial.npz', 'kept.npz']}}
    manifest_path.write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
    return folder/'pruned.pt', meta


def modality_subset(original, modalities):
    """TMLP with a subset of modality branches; everything else is the released code path."""
    import torch.nn as nn
    import torch.nn.functional as F

    class SubsetTMLP(original):
        def __init__(self, config, dataset):
            super().__init__(config, dataset)
            self.used_modalities = tuple(modalities)
            width = 64 * (len(self.used_modalities) + 1)  # released GCN hard-codes latent 64 per block
            self.gcn.preference = nn.Parameter(nn.init.xavier_normal_(
                torch.tensor(np.random.randn(self.num_user, width), dtype=torch.float32), gain=1))

        def forward(self):
            blocks = []
            if 'image' in self.used_modalities:
                blocks.append(self.vgmlp(self.MLP_v1(F.leaky_relu(self.MLP_v(self.v_feat)))))
            if 'text' in self.used_modalities:
                blocks.append(self.tgmlp(self.MLP_t1(F.leaky_relu(self.MLP_t(self.t_feat)))))
            blocks.append(self.item_id_embedding.weight)
            all_rep, self.preference = self.gcn(self.edge_index, self.edge_index, torch.cat(blocks, dim=1))
            return all_rep[:self.num_user], all_rep[self.num_user:]

    SubsetTMLP.__name__ = 'TMLP_' + '_'.join(modalities)
    return SubsetTMLP


def create_tmlp(train, n_users, n_items, features, topology, batch_size=256, dim=64, variant='full', scratch=None):
    if dim != 64:
        raise ValueError('Released TMLP GCN hardcodes latent64; use dim64')
    if variant not in VARIANTS:
        raise ValueError('Unknown TMLP variant: ' + str(variant))
    original, _, record = upstream()
    from foodyrec.models.bm3_adapter import DatasetAdapter
    config = {'USER_ID_FIELD': 'user_id', 'ITEM_ID_FIELD': 'item_id', 'NEG_PREFIX': 'neg_',
              'train_batch_size': batch_size, 'device': 'cpu', 'end2end': False,
              'is_multimodal_model': True, 'data_path': str(features.parent)+'/', 'dataset': features.name,
              'vision_feature_file': 'image.npy', 'text_feature_file': 'text.npy',
              'embedding_size': dim, 'feat_embed_dim': dim, 'knn_k': 10, 'n_ui_layers': 2,
              'reg_weight': 0., 'mm_image_weight': .1, 'dropout': .8, 'hidden_dim': 512,
              'v_dropout': 0., 't_dropout': 0., 'num_fc_layers': 4, 'act_fn': 'tanh',
              'tau1': 1., 'alpha1': 1.2, 'aggr_mode': 'add', 'adj_tensor_path': str(topology)}
    if variant == 'no_topology_loss':
        config['alpha1'] = 0.
    cls = original
    if variant == 'text_only':
        cls = modality_subset(original, ('text',))
    elif variant == 'image_only':
        cls = modality_subset(original, ('image',))
    mask_file = features / 'image_mask.npy'
    image_mask = np.load(mask_file, allow_pickle=False) if mask_file.is_file() else np.ones(n_items, dtype=bool)
    if not image_mask.all():
        class MaskedTMLP(cls):
            def get_knn_adj_mat(self, embeddings):
                # The released model caches this graph but uses the separately built TPS graph in its loss.
                return super().get_knn_adj_mat(torch.where(embeddings.norm(dim=1, keepdim=True) > 0,
                                                          embeddings, torch.finfo(embeddings.dtype).eps))

        cls = MaskedTMLP
    # Upstream caches an unused kNN graph next to the features; keep locked feature folders clean.
    cache_file = Path(features)/'mm_adj_freedomdsp_{}_{}.pt'.format(config['knn_k'], int(10*config['mm_image_weight']))
    existed = cache_file.exists()
    model = cls(config, DatasetAdapter(train, n_users, n_items))
    if not image_mask.all():
        mask = torch.from_numpy(image_mask).unsqueeze(1)
        model.vgmlp.register_forward_hook(lambda module, inputs, output: output * mask.to(output.device))
    if not existed and cache_file.exists():
        # Sibling of the feature folder (artifacts/tmlp_upstream_cache/<features>), never outside it.
        target = Path(scratch) if scratch else Path(features).resolve().parent/'tmlp_upstream_cache'/Path(features).name
        target.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cache_file), str(target/cache_file.name))
    return model, config, record


def watched_parameters(model, variant='full'):
    watched = {'user': model.gcn.preference, 'item_id': model.item_id_embedding.weight}
    if variant != 'text_only':
        watched.update(image_projection=model.MLP_v.weight, image_mlp=model.vgmlp.fc_layers[0].weight)
    if variant != 'image_only':
        watched.update(text_projection=model.MLP_t.weight, text_mlp=model.tgmlp.fc_layers[0].weight)
    return watched
