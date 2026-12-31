"""Read only the required tables from an immutable prepared dataset.

Test labels are guarded: only the final-test command and, after a completed final
test, the descriptive posthoc-groups command may request test.jsonl (allow_test=True). Every other caller gets TestAccessDenied, so validation,
tuning and model selection cannot read test labels by accident.
"""
import json
from pathlib import Path

from foodyrec.paths import ROOT
from foodyrec.data.prepare import digest
from foodyrec.scope import as_scope

TEST_TABLES = ('test.jsonl',)


class TestAccessDenied(PermissionError):
    pass


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_dataset(scope, protocol, dataset=None):
    if dataset:
        return Path(dataset).resolve()
    return as_scope(scope).dataset_folder(protocol, ROOT)


def load_locked(scope, protocol, required, dataset=None, allow_test=False):
    """scope: Scope, district ID or list of IDs (backward compatible with the old int argument)."""
    blocked = [name for name in required if name in TEST_TABLES]
    if blocked and not allow_test:
        raise TestAccessDenied('Test labels are readable only by `final-test` (and `posthoc-groups` after it) for a model-selection lock: ' + ', '.join(blocked))
    folder = resolve_dataset(scope, protocol, dataset)
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    result = {}
    for name in required:
        expected = manifest['artifact_sha256'].get(name)
        if expected is None or digest(folder / name) != expected:
            raise ValueError('Immutable input missing/changed: ' + name)
        result[name] = read_jsonl(folder / name) if name.endswith('.jsonl') else json.loads((folder / name).read_text(encoding='utf-8'))
    return folder, manifest, digest(manifest_path), result


def item_district_ids(folder, manifest):
    """Per-item district list. Single-district datasets imply their own district."""
    path = folder / 'item_districts.json'
    if path.is_file():
        expected = manifest['artifact_sha256'].get('item_districts.json')
        if expected and digest(path) != expected:
            raise ValueError('item_districts.json changed')
        return json.loads(path.read_text(encoding='utf-8'))['item_district_ids']
    ids = (manifest.get('scope') or {}).get('district_ids')
    if not ids:
        # Historical single-district datasets: folder is data/processed/<district_id>/<version>.
        ids = [int(folder.parent.name)] if folder.parent.name.isdigit() else []
    items = json.loads((folder / 'id_maps.json').read_text(encoding='utf-8'))['items']
    return [list(ids) for _ in items]
