"""Single place that builds models and turns a checkpoint back into a score matrix.

train.py, checkpoint verification, final test and the demo all use these
functions, so a checkpoint is always scored exactly as it was validated.
Note: BM3 ranks with predictor(u) . predictor(i); the saved user/item embedding
arrays are pre-predictor and must not be used as BM3 scores.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from foodyrec.artifacts import artifacts_root, feature_dir
from foodyrec.data.prepare import digest

FULL_MODALITY_MODELS = ('bm3', 'tmlp')


class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items, dim)
        nn.init.xavier_uniform_(self.user.weight)
        nn.init.xavier_uniform_(self.item.weight)

    def forward(self):
        return self.user.weight @ self.item.weight.T


def load_features(folder, dataset_folder, manifest_hash, n_items, require_complete=True):
    folder = Path(folder)
    manifest_path = folder / 'feature_manifest.json'
    feature_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if feature_manifest['dataset_manifest_sha256'] != manifest_hash or feature_manifest['item_order_sha256'] != digest(Path(dataset_folder) / 'id_maps.json'):
        raise ValueError('Features use a different split/item order')
    for name, sha in feature_manifest['artifact_sha256'].items():
        if digest(folder / name) != sha:
            raise ValueError('Feature checksum mismatch: ' + name)
    image = np.load(folder / 'image.npy', allow_pickle=False)
    text = np.load(folder / 'text.npy', allow_pickle=False)
    mask = np.load(folder / 'image_mask.npy', allow_pickle=False) if (folder / 'image_mask.npy').is_file() else np.ones(n_items, bool)
    if image.shape[0] != n_items or text.shape[0] != n_items or mask.shape[0] != n_items:
        raise ValueError('Feature rows do not match the item catalog')
    if bool(feature_manifest.get('missing_image_items')) != (not mask.all()):
        raise ValueError('image_mask.npy disagrees with missing_image_items in the feature manifest')
    if not mask.all() and (np.any(image[~mask] != 0) or np.any(np.linalg.norm(image[mask], axis=1) == 0)):
        raise ValueError('Masked image features must be zero exactly where the image mask is false')
    if require_complete and not mask.all():
        raise ValueError(f'{int((~mask).sum())} items have no valid image; this model requires both modalities for every item. '
                         'Use the embedding baseline, or collect images; do not impute.')
    return text, image, mask, feature_manifest, digest(manifest_path)


def find_features(dataset_folder, feature_hash, images_per_item=None, root=None):
    """Feature folder whose manifest hash equals the one recorded in a run."""
    if images_per_item:
        candidate = feature_dir(dataset_folder, images_per_item, root=root)
        if (candidate / 'feature_manifest.json').is_file() and digest(candidate / 'feature_manifest.json') == feature_hash:
            return candidate
    for manifest in sorted(artifacts_root(root).glob('features_*/feature_manifest.json')):
        if digest(manifest) == feature_hash:
            return manifest.parent
    raise FileNotFoundError('No feature folder with manifest sha256 ' + feature_hash)


def resolve_device(requested='cpu'):
    name = str(requested or 'cpu').strip()
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dev = torch.device(name)
    if dev.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError(f'Requested device {name!r}, but CUDA is not available')
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise RuntimeError(f'Requested device {name!r}, but only {torch.cuda.device_count()} CUDA device(s) available')
    elif dev.type != 'cpu':
        raise ValueError(f'Unsupported device {name!r}; expected cpu, cuda, cuda:<index>, or auto')
    return dev


def _move_tensors(value, device):
    if isinstance(value, torch.Tensor):
        moved = value.to(device)
        return moved, moved is not value
    if isinstance(value, dict):
        changed = False
        out = {}
        for k, v in value.items():
            mv, c = _move_tensors(v, device)
            out[k] = mv
            changed = changed or c
        return (out, True) if changed else (value, False)
    if isinstance(value, list):
        changed = False
        out = []
        for v in value:
            mv, c = _move_tensors(v, device)
            out.append(mv)
            changed = changed or c
        return (out, True) if changed else (value, False)
    if type(value) is tuple:
        changed = False
        out = []
        for v in value:
            mv, c = _move_tensors(v, device)
            out.append(mv)
            changed = changed or c
        return (tuple(out), True) if changed else (value, False)
    return value, False


def move_model(model, device):
    """Move parameters and upstream's unregistered feature/graph tensors together."""
    device = torch.device(device)
    model.to(device)
    for module in model.modules():
        for name, value in list(vars(module).items()):
            if name.startswith('_') or isinstance(value, nn.Module):
                continue
            moved, changed = _move_tensors(value, device)
            if changed:
                setattr(module, name, moved)
        if hasattr(module, 'device'):
            module.device = str(device)
    return model


def build(model_name, train, n_users, n_items, *, features=None, topology=None, batch_size=256, dim=64, variant='full', device='cpu',
          image_mask=None):
    """Returns (model, model_config_or_None, upstream_provenance_or_None).

    image_mask (BM3 only): opt-in masked handling of items without an image; None keeps the full-modality default.
    """
    if model_name == 'bpr':
        return move_model(BPRMF(n_users, n_items, dim), device), None, None
    if model_name == 'bm3':
        from foodyrec.models.bm3_adapter import create_bm3
        model, config, provenance = create_bm3(train, n_users, n_items, Path(features), batch_size, dim, image_mask=image_mask)
        if str(device) != 'cpu': config['device'] = str(device)
        return move_model(model, device), config, provenance
    if model_name == 'tmlp':
        from foodyrec.models.tmlp_adapter import create_tmlp
        model, config, provenance = create_tmlp(train, n_users, n_items, Path(features), topology, batch_size, dim, variant)
        if str(device) != 'cpu': config['device'] = str(device)
        return move_model(model, device), config, provenance
    raise ValueError('No trainable model named ' + str(model_name))


def predict(model_name, model, n_users):
    model.eval()
    with torch.inference_mode():
        device = next(model.parameters()).device
        scores = model() if model_name == 'bpr' else model.full_sort_predict((torch.arange(n_users, device=device),))
    return scores.detach().cpu().numpy()


def embedding_scores(text, image, mask, train, n_users):
    """Content cosine baseline; items without an image use their text block only (mask, no imputation)."""
    image = image * mask[:, None]
    feature = np.concatenate([text, image], axis=1)
    feature = feature / np.linalg.norm(feature, axis=1, keepdims=True).clip(1e-12)
    profile = np.zeros((n_users, feature.shape[1]), dtype=np.float32)
    for row in train:
        profile[row['user_id']] += feature[row['item_id']]
    profile /= np.linalg.norm(profile, axis=1, keepdims=True).clip(1e-12)
    return profile @ feature.T, profile


def restore_scores(run, dataset_folder, manifest_hash, train, n_users, n_items, artifacts=None):
    """Rebuild a trained run from its artifact and return the full score matrix.

    artifacts: artifacts root (default ROOT/artifacts); run['artifact'] is relative to the project root.
    """
    from foodyrec.paths import ROOT
    artifact = Path(run['_artifact_dir']) if run.get('_artifact_dir') else ROOT / run['artifact'].replace(chr(92), '/')
    model_name = run['model']
    config = run['config']
    if model_name == 'embedding':
        features = find_features(dataset_folder, config['feature_manifest_sha256'], (run.get('features') or {}).get('images_per_item_requested'), artifacts)
        text, image, mask, _, _ = load_features(features, dataset_folder, manifest_hash, n_items, require_complete=False)
        scores, profile = embedding_scores(text, image, mask, train, n_users)
        stored = artifact / 'user_profile.npy'
        if stored.is_file() and not np.allclose(np.load(stored, allow_pickle=False), profile, atol=1e-6):
            raise ValueError('Stored embedding profile differs from recomputation')
        return scores
    checkpoint = torch.load(artifact / 'model.pt', map_location='cpu', weights_only=True)
    if checkpoint.get('config') != config:
        raise ValueError('model.pt config differs from run.json config: ' + str(artifact))
    if checkpoint.get('best_epoch') != run['best_epoch']:
        raise ValueError('model.pt best_epoch differs from run.json: ' + str(artifact))
    features = topology = image_mask = None
    variant = (run.get('experiment') or {}).get('identity', {}).get('variant') or config.get('tmlp_variant') or 'full'
    if model_name in FULL_MODALITY_MODELS:
        features = find_features(dataset_folder, config['feature_manifest_sha256'], (run.get('features') or {}).get('images_per_item_requested'), artifacts)
        _, _, mask, _, _ = load_features(features, dataset_folder, manifest_hash, n_items,
                                         require_complete=not (model_name in ('tmlp', 'bm3') and config.get('missing_image_handling')))
        if model_name == 'bm3' and config.get('missing_image_handling'):
            image_mask = mask
    if model_name == 'tmlp':
        from foodyrec.models.tmlp_adapter import prepare_topology, variant_topology
        meta = run.get('topology') or {}
        image_weight, prune = variant_topology(variant)
        topology, _ = prepare_topology(features, config['feature_manifest_sha256'], meta.get('knn_k', 10),
                                       meta.get('sampling_k', 10), meta.get('image_weight', image_weight), meta.get('pruned', prune))
    model, _, _ = build(model_name, train, n_users, n_items, features=features, topology=topology,
                        batch_size=config['batch_size'], dim=config['embedding_dim'], variant=variant, image_mask=image_mask)
    state = checkpoint['state_dict']
    if model_name == 'tmlp' and 'preference' in state and 'preference' not in dict(model.named_parameters(remove_duplicate=False)):
        # Released TMLP.forward registers `self.preference` as an alias of gcn.preference on first call;
        # checkpoints saved after training contain that alias. Materialize it, then load (checkpoint untouched).
        model.eval()
        with torch.no_grad():
            model.forward()
    model.load_state_dict(state)
    return predict(model_name, model, n_users)
