"""Run index built from artifacts/trained_*/run.json, the source of truth for results.

Aggregate reports select runs by explicit attributes (model, variant, image budget,
epochs, stopping policy, seeds) instead of by report filename, so a later run can
never silently replace the run a report was built from.
"""
import json
from pathlib import Path

from foodyrec.artifacts import artifacts_root
from foodyrec.experiments.identity import experiment_identity


def summarize_run(run, path):
    config = run.get('config') or {}
    features = run.get('features') or {}
    experiment = run.get('experiment') or {}
    return {'path': str(path), 'artifact_dir': str(Path(path).parent), 'model': run.get('model'),
            'variant': experiment.get('identity', {}).get('variant') or config.get('tmlp_variant') or 'full',
            'seed': config.get('seed'), 'epochs': config.get('epochs'),
            'early_stopping': config.get('early_stopping_enabled', True) if run.get('model') != 'embedding' else None,
            'images_per_item': features.get('images_per_item_requested'),
            'feature_manifest_sha256': config.get('feature_manifest_sha256'),
            'dataset_manifest_sha256': run.get('dataset_manifest_sha256'),
            'experiment_id': experiment.get('experiment_id'), 'best_epoch': run.get('best_epoch'),
            'last_epoch': (run.get('history') or [{}])[-1].get('epoch') if run.get('history') else None,
            'metrics': run.get('metrics'), 'created_at': run.get('created_at'),
            'test_metrics_computed': run.get('test_metrics_computed'), 'run': run}


def scan_runs(manifest_hash=None, root=None):
    rows = []
    for path in sorted(artifacts_root(root).glob('trained_*/run.json')):
        run = json.loads(path.read_text(encoding='utf-8'))
        if manifest_hash and run.get('dataset_manifest_sha256') != manifest_hash:
            continue
        rows.append(summarize_run(run, path))
    return rows


def legacy_identity(row, manifest, dataset_folder, manifest_hash):
    """Experiment ID for runs created before experiment blocks existed."""
    run = row['run']
    if row['experiment_id']:
        return row['experiment_id']
    _, experiment_id = experiment_identity(manifest=manifest, dataset_folder=dataset_folder, manifest_hash=manifest_hash,
                                           model=run['model'], protocol=run.get('protocol'), config=run['config'],
                                           feature_manifest=run.get('features'), variant=row['variant'])
    return experiment_id


def matches(row, model, variant='full', images_per_item=None, epochs=None, early_stopping=None):
    if row['model'] != model or row['variant'] != (variant or 'full'):
        return False
    if images_per_item is not None and row['images_per_item'] != images_per_item:
        return False
    if model == 'embedding':
        return True
    if epochs is not None and row['epochs'] != epochs:
        return False
    if early_stopping is not None and bool(row['early_stopping']) != bool(early_stopping):
        return False
    if early_stopping is False and row['last_epoch'] != row['epochs']:
        return False  # fixed budget not completed
    return True


def resolve_entry(rows, entry):
    """Runs for a report/lock entry: explicit 'artifacts' list when given, else attribute selection."""
    if entry.get('artifacts'):
        by_name = {Path(r['artifact_dir']).name: r for r in rows}
        chosen = []
        for name in entry['artifacts']:
            row = by_name.get(Path(str(name).replace('\\', '/')).name)
            if row is None:
                raise LookupError(f'Artifact {name} not found for this dataset')
            if row['model'] != entry['model']:
                raise LookupError(f'Artifact {name} is a {row["model"]} run, entry expects {entry["model"]}')
            chosen.append(row)
        if entry.get('seeds') and sorted(r['seed'] for r in chosen) != sorted(entry['seeds']):
            raise LookupError(f'Explicit artifacts have seeds {[r["seed"] for r in chosen]}, entry lists {entry["seeds"]}')
        return chosen
    return select_runs(rows, entry['model'], entry.get('seeds'), entry.get('variant', 'full'), entry.get('images_per_item'),
                       entry.get('epochs'), entry.get('early_stopping'))


def select_runs(rows, model, seeds=None, variant='full', images_per_item=None, epochs=None, early_stopping=None):
    """Exactly one run per seed, else an error naming the ambiguity. Never picks the best score."""
    candidates = [r for r in rows if matches(r, model, variant, images_per_item, epochs, early_stopping)]
    if model == 'embedding':
        if not candidates:
            raise LookupError(f'No embedding run with images_per_item={images_per_item}')
        metrics = {json.dumps(r['metrics'], sort_keys=True) for r in candidates}
        if len(metrics) > 1:
            raise LookupError('Several embedding runs with different metrics; pass an explicit artifact')
        return [sorted(candidates, key=lambda r: r['created_at'])[0]]
    selected = []
    for seed in seeds:
        group = [r for r in candidates if r['seed'] == seed]
        if not group:
            raise LookupError(f'Missing run: model={model} variant={variant} seed={seed} images={images_per_item} '
                              f'epochs={epochs} early_stopping={early_stopping}')
        if len(group) > 1:
            configs = {json.dumps({k: v for k, v in r['run']['config'].items() if k != 'threads'}, sort_keys=True) for r in group}
            raise LookupError(f'{len(group)} runs match model={model} seed={seed} with {len(configs)} configurations; '
                              'select explicit artifacts instead of choosing one by score: ' + ', '.join(r['artifact_dir'] for r in group))
        selected.append(group[0])
    return selected
