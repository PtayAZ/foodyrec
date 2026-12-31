"""Experiment identity: one stable ID per (dataset, scope, model, variant, features, seed, training, selection).

The same function applies to new runs and to historical run.json files, so old
checkpoints get comparable IDs without being rewritten.
"""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import platform
import sys

from foodyrec.paths import CODE_ROOT

CHECKPOINT_SELECTION = 'best validation nDCG@10, evaluated at epoch 1 and every 5 epochs, earliest tie'
DETERMINISTIC_SELECTION = 'deterministic model; single validation evaluation'
TRACKED_PACKAGES = ('numpy', 'scipy', 'torch', 'torch_geometric', 'transformers', 'huggingface_hub', 'pillow', 'safetensors')
EXCLUDED_TRAINING_KEYS = {'seed', 'dataset_manifest_sha256', 'feature_manifest_sha256', 'model'}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def short_hash(value, length=16):
    return hashlib.sha256(canonical(value).encode()).hexdigest()[:length]


def dependency_versions():
    versions = {'python': sys.version.split()[0], 'platform': platform.platform()}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name.replace('_', '-'))
        except importlib.metadata.PackageNotFoundError:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
    return versions


def code_fingerprint():
    """SHA256 of the model/evaluation code that can change results (recorded, not part of the ID)."""
    files = sorted((CODE_ROOT / 'foodyrec').glob('models/*.py')) + [CODE_ROOT / 'foodyrec/evaluation/metrics.py']
    h = hashlib.sha256()
    for path in files:
        h.update(path.relative_to(CODE_ROOT).as_posix().encode())
        h.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:16]


def scope_of(manifest, dataset_folder=None):
    scope = manifest.get('scope')
    if scope:
        return {'scope_key': scope.get('scope_key'), 'district_ids': scope.get('district_ids')}
    # Historical single-district manifests did not store the scope; the folder layout does.
    parent = dataset_folder.parent.name if dataset_folder is not None else None
    if parent and parent.isdigit():
        return {'scope_key': parent, 'district_ids': [int(parent)]}
    return {'scope_key': None, 'district_ids': None}


def dataset_id(manifest, dataset_folder):
    return manifest.get('dataset_id') or f"{scope_of(manifest, dataset_folder)['scope_key']}/{dataset_folder.name}"


def feature_identity(feature_manifest, feature_hash):
    if not feature_manifest:
        return None
    return {'feature_manifest_sha256': feature_hash,
            'images_per_item': feature_manifest.get('images_per_item_requested'),
            'text_model': feature_manifest.get('text_model'), 'image_model': feature_manifest.get('image_model'),
            'text_prefix': feature_manifest.get('text_prefix'),
            'missing_image_policy': feature_manifest.get('missing_image_policy', 'fail')}


def experiment_identity(*, manifest, dataset_folder, manifest_hash, model, protocol, config, feature_manifest,
                        variant='full'):
    deterministic = model in ('embedding', 'popularity', 'graph')
    early = config.get('early_stopping_enabled', True) and not deterministic
    training = {k: v for k, v in config.items() if k not in EXCLUDED_TRAINING_KEYS}
    selection = CHECKPOINT_SELECTION
    if config.get('selection_metric') == 'recall@20':
        selection = 'best validation Recall@20, evaluated every epoch, earliest tie'
    identity = {'dataset_id': dataset_id(manifest, dataset_folder), 'dataset_manifest_sha256': manifest_hash,
                'scope': scope_of(manifest, dataset_folder), 'model': model, 'variant': variant or 'full',
                'protocol': protocol, 'features': feature_identity(feature_manifest, config.get('feature_manifest_sha256')),
                'seed': None if model == 'embedding' else config.get('seed'),
                'training': training,
                'checkpoint_selection': DETERMINISTIC_SELECTION if deterministic else
                selection + ('; early stopping patience 20 epochs' if early else '; fixed epoch budget')}
    return identity, short_hash(identity)


def experiment_block(identity, experiment_id, run_hash):
    return {'experiment_id': experiment_id, 'identity': identity, 'config_hash': run_hash,
            'code_fingerprint': code_fingerprint(), 'dependencies': dependency_versions(),
            'recorded_at': datetime.now(timezone.utc).isoformat()}
