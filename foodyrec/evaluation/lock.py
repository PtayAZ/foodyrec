"""Freeze the model selection before any test evaluation.

  run.cmd lock-selection --spec configs/comparisons/validation_i5_3seeds.json --name final_v1

Reads validation information only. Records, for every entry of the spec, the exact
runs (artifact, seed, SHA256 of run.json and checkpoint, feature manifest, experiment ID)
and their validation metrics. The lock file is content-addressed and created once
(reports/<scope>/locks/<name>_<lock_id>.json); final-test accepts only such a lock.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from foodyrec.artifacts import relative
from foodyrec.data.locked import load_locked
from foodyrec.data.prepare import digest
from foodyrec.experiments.runs import legacy_identity, resolve_entry, scan_runs
from foodyrec.paths import ROOT
from foodyrec.scope import add_scope_arguments, scope_from_args

LOCK_VERSION = 1


def checkpoint_file(artifact, model):
    return Path(artifact) / ('user_profile.npy' if model == 'embedding' else 'model.pt')


def lock_content_hash(lock):
    body = {k: v for k, v in lock.items() if k not in ('lock_id', 'created_at', 'note')}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def build_lock(spec, scope, protocol, dataset=None, name=None):
    seen_splits = spec.get('test_seen_splits', ['train', 'validation'])
    if seen_splits not in (['train'], ['train', 'validation']):
        raise ValueError('test_seen_splits must be [train] or [train, validation]')
    required = ['id_maps.json', 'eval_users.json']
    folder, manifest, identity, tables = load_locked(scope, protocol, required, dataset)
    rows = scan_runs(identity)
    entries = []
    for entry in spec['entries']:
        if entry.get('kind') in ('popularity', 'graph'):
            entries.append({'label': entry['label'], 'kind': entry['kind'], 'runs': [],
                            'definition': 'deterministic, fitted on train edges only'})
            continue
        selected = resolve_entry(rows, entry)
        runs = []
        for r in selected:
            artifact = Path(r['artifact_dir'])
            runs.append({'artifact': relative(artifact), 'seed': r['seed'], 'model': r['model'], 'variant': r['variant'],
                         'experiment_id': legacy_identity(r, manifest, folder, identity),
                         'run_json_sha256': digest(artifact / 'run.json'),
                         'checkpoint_file': checkpoint_file(artifact, r['model']).name,
                         'checkpoint_sha256': digest(checkpoint_file(artifact, r['model'])),
                         'feature_manifest_sha256': r['feature_manifest_sha256'], 'best_epoch': r['best_epoch'],
                         'validation_metrics': r['metrics']})
        entries.append({'label': entry['label'], 'kind': entry['model'], 'variant': entry.get('variant', 'full'), 'runs': runs})
    lock = {'lock_version': LOCK_VERSION, 'name': name or spec['name'], 'scope': scope.describe(), 'protocol': protocol,
            'dataset': relative(folder), 'dataset_manifest_sha256': identity,
            'test_users': len(tables['eval_users.json']['test']), 'catalog_items': len(tables['id_maps.json']['items']),
            'spec': spec, 'entries': entries, 'selection_basis': 'validation metrics only; no test labels read',
            'test_labels_read_before_lock': False,
            'rules': ['After this lock, do not tune, retrain or drop seeds based on test results.',
                      'final-test evaluates this lock once; a second evaluation is refused.',
                      f'Test candidate set: full warm catalog minus {" and ".join(seen_splits)} history of each user.']}
    lock['lock_id'] = lock_content_hash(lock)
    lock['created_at'] = datetime.now(timezone.utc).isoformat()
    return lock


def run(args):
    spec = json.loads(Path(args.spec).read_text(encoding='utf-8'))
    scope = scope_from_args(args)
    lock = build_lock(spec, scope, spec.get('protocol', 'static'), args.dataset, args.name)
    if args.note:
        lock['note'] = args.note
    out = scope.report_dir(ROOT) / 'locks'
    path = out / f"{lock['name']}_{lock['lock_id']}.json"
    if path.exists():
        print(f'Identical selection already locked: {relative(path)}')
        return path
    if args.dry_run:
        print(json.dumps({k: v for k, v in lock.items() if k != 'spec'}, ensure_ascii=False, indent=2))
        print('Dry run: no lock written.')
        return None
    out.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(json.dumps(lock, ensure_ascii=False, indent=2) + '\n')
    print(f"Locked {sum(len(e['runs']) for e in lock['entries'])} runs in {len(lock['entries'])} entries: {relative(path)}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--name')
    parser.add_argument('--note')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Show the lock without writing it.')
    run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
