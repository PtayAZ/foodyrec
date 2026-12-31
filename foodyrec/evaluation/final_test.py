"""One-time test evaluation of a locked model selection.

  run.cmd final-test --lock reports/districts/12/locks/<name>_<id>.json --confirm-final

Order of checks, all before any test label is read:
  1. the lock file is intact (content hash = lock_id) and refers to the current dataset;
  2. the ledger has no completed or started evaluation of this lock;
  3. every locked run.json and checkpoint still has the locked SHA256;
  4. every checkpoint, rebuilt from model.pt, reproduces its locked validation metrics.
Only then test.jsonl is loaded (besides the later descriptive posthoc-groups step,
the only module allowed to). Models are used as
trained on train edges; the candidate set excludes each user's train and validation
history. Results and a ledger entry are written once; reruns are refused.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from math import isclose
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout

from foodyrec.analysis.stats import compare_paired, interpret, seed_averaged, seed_summary
from foodyrec.artifacts import relative
from foodyrec.data.locked import load_locked
from foodyrec.data.prepare import digest
from foodyrec.evaluation.lock import checkpoint_file, lock_content_hash
from foodyrec.evaluation.metrics import user_metrics
from foodyrec.paths import ROOT
from foodyrec.scope import Scope, add_scope_arguments, scope_from_args

KS = (5, 10, 20)
TOL = 1e-9


class AlreadyEvaluated(RuntimeError):
    pass


def ledger_entries(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def append_ledger(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')


def rank_metrics(scores_for_user, targets, seen, n_items):
    order = sorted((i for i in range(n_items) if i not in seen), key=lambda i: (-scores_for_user[i], i))
    if not targets <= set(order):
        raise ValueError('Test target outside the candidate set')
    return {k: user_metrics(order, targets, k) for k in KS}


def macro(per_user):
    return {f'{m}@{k}': sum(v[k][m] for v in per_user.values()) / len(per_user) for k in KS for m in ('recall', 'ndcg')}


def flatten(per_user):
    return {u: {f'{m}@{k}': v[k][m] for k in KS for m in ('recall', 'ndcg')} for u, v in per_user.items()}


def entry_scores(entry, run, folder, manifest_hash, tables, users):
    """Score matrix rows (dict user -> list) for one locked run or deterministic baseline."""
    maps, train = tables['id_maps.json'], tables['train.jsonl']
    n_users, n_items = len(maps['users']), len(maps['items'])
    if entry['kind'] == 'popularity':
        from foodyrec.models.popularity import popularity_scores
        s = popularity_scores(train, n_items)
        return {u: s for u in users}
    if entry['kind'] == 'graph':
        from foodyrec.graph.user_item import graph_score_rows
        return graph_score_rows(train, n_users, n_items, users)
    from foodyrec.models.factory import restore_scores
    payload = json.loads((ROOT / run['artifact'] / 'run.json').read_text(encoding='utf-8'))
    matrix = np.asarray(restore_scores(payload | {'_artifact_dir': str(ROOT / run['artifact'])}, folder, manifest_hash,
                                       train, n_users, n_items))
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite scores: ' + run['artifact'])
    return {u: matrix[u] for u in users}


def verify_lock(lock, identity):
    if lock_content_hash(lock) != lock['lock_id']:
        raise ValueError('Lock file content does not match its lock_id; it was edited after locking')
    if lock['dataset_manifest_sha256'] != identity:
        raise ValueError('Lock refers to a different dataset version')
    for entry in lock['entries']:
        for run in entry['runs']:
            artifact = ROOT / run['artifact']
            if digest(artifact / 'run.json') != run['run_json_sha256']:
                raise ValueError('run.json changed after lock: ' + run['artifact'])
            if digest(checkpoint_file(artifact, run['model'])) != run['checkpoint_sha256']:
                raise ValueError('Checkpoint changed after lock: ' + run['artifact'])


def reproduce_validation(lock, folder, identity, tables):
    """Rebuilt checkpoints must give the locked validation metrics before test is opened."""
    from foodyrec.models.train import evaluate, validation_inputs
    targets, seen = validation_inputs(tables)
    users = tables['eval_users.json']['validation']
    for entry in lock['entries']:
        for run in entry['runs']:
            rows = entry_scores(entry, run, folder, identity, tables, users)
            n_items = len(tables['id_maps.json']['items'])
            matrix = np.zeros((max(users) + 1, n_items), dtype=np.float64)
            for u in users:
                matrix[u] = rows[u]
            metrics, _ = evaluate(matrix, targets, seen, users, list(KS))
            if any(not isclose(value, run['validation_metrics'][k], rel_tol=0.0, abs_tol=TOL)
                   for k, value in metrics.items()):
                raise ValueError('Checkpoint no longer reproduces its locked validation metrics: ' + run['artifact'])


def run(args):
    if not args.confirm_final:
        raise SystemExit('Refusing: final test is a one-time step. Re-run with --confirm-final after the selection is final.')
    if args.resamples < 1:
        raise ValueError('Final test requires at least one resample')
    lock_path = Path(args.lock).resolve()
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if lock_content_hash(lock) != lock['lock_id']:
        raise ValueError('Lock file content does not match its lock_id; it was edited after locking')
    scope = Scope(tuple(lock['scope']['district_ids']), lock['scope']['requested_mode'])
    if args.district_id is not None or args.district_ids or args.all_districts:
        if scope_from_args(args).district_ids != scope.district_ids:
            raise ValueError('Requested scope does not match the model-selection lock')
    out = scope.report_dir(ROOT) / 'final_test'
    out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(out / '.evaluation.lock', timeout=0):
            return evaluate_locked(args, lock_path, lock, scope, out)
    except Timeout as exc:
        raise AlreadyEvaluated(f'Another final-test evaluation is in progress for scope {scope.key}') from exc


def evaluate_locked(args, lock_path, lock, scope, out):
    ledger = out / 'LEDGER.jsonl'
    path = out / f"{lock['name']}_{lock['lock_id']}.json"
    previous = [e for e in ledger_entries(ledger) if e['lock_id'] == lock['lock_id']]
    if path.exists() and not previous:
        raise AlreadyEvaluated(f"A final-test result already exists for lock {lock['lock_id']}: {relative(path)}")
    crashed = (previous and all(e['status'] in ('started', 'retry_after_crash') for e in previous)
               and any(e['status'] == 'started' for e in previous) and not path.exists())
    if previous and not (crashed and args.retry_crashed):
        raise AlreadyEvaluated(f"Lock {lock['lock_id']} already has a final-test record ({previous[-1]['status']} at "
                               f"{previous[-1]['at']}). Not evaluating again; see {previous[-1].get('result', 'the ledger')}.")
    base = ['id_maps.json', 'train.jsonl', 'validation.jsonl', 'seen_history.jsonl', 'eval_users.json']
    folder, _, identity, tables = load_locked(scope, lock['protocol'], base, args.dataset or ROOT / lock['dataset'])
    verify_lock(lock, identity)
    reproduce_validation(lock, folder, identity, tables)
    if crashed:
        print('Previous attempt started but wrote no result (crash); retrying because --retry-crashed was given.')
        append_ledger(ledger, {'lock_id': lock['lock_id'], 'status': 'retry_after_crash', 'at': datetime.now(timezone.utc).isoformat()})
    append_ledger(ledger, {'lock_id': lock['lock_id'], 'lock': relative(lock_path), 'status': 'started',
                           'at': datetime.now(timezone.utc).isoformat()})
    # The only place where test labels are opened.
    _, _, test_identity, test_tables = load_locked(scope, lock['protocol'], ['test.jsonl'], folder, allow_test=True)
    if test_identity != identity:
        raise ValueError('Dataset manifest changed after validation verification')
    targets, seen = defaultdict(set), defaultdict(set)
    for r in test_tables['test.jsonl']:
        targets[r['user_id']].add(r['item_id'])
    seen_splits = lock['spec'].get('test_seen_splits', ['train', 'validation'])
    for r in tables['seen_history.jsonl']:
        if r['observed_in'] in seen_splits:
            seen[r['user_id']].add(r['item_id'])
    users = tables['eval_users.json']['test']
    if not users or set(users) != set(targets):
        raise ValueError('Test users do not match eval_users.json')
    for u in users:
        if targets[u] & seen[u]:
            raise ValueError('Test target overlaps train/validation history (leakage)')
    n_items = len(tables['id_maps.json']['items'])
    results, per_user_by_label = [], {}
    for entry in lock['entries']:
        runs = entry['runs'] or [None]
        per_seed, rows_out = [], []
        for run in runs:
            scores = entry_scores(entry, run, folder, identity, tables, users)
            per_user = {u: rank_metrics(scores[u], targets[u], seen[u], n_items) for u in users}
            per_seed.append(flatten(per_user))
            rows_out.append({'seed': run['seed'] if run else None, 'artifact': run['artifact'] if run else None,
                             'experiment_id': run['experiment_id'] if run else None, 'test_metrics': macro(per_user)})
        per_user_by_label[entry['label']] = seed_averaged(per_seed)
        metrics = rows_out[0]['test_metrics'].keys()
        results.append({'label': entry['label'], 'kind': entry['kind'], 'runs': rows_out,
                        'summary': {m: seed_summary([r['test_metrics'][m] for r in rows_out]) for m in metrics}})
    paired = []
    for a, b in lock['spec'].get('paired_tests', []):
        for metric in lock['spec'].get('paired_metrics', ['ndcg@10', 'recall@20']):
            t = compare_paired(per_user_by_label[a], per_user_by_label[b], metric, args.resamples, args.seed) | {'a': a, 'b': b}
            t['interpretation'] = interpret(t)
            paired.append(t)
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'split': 'test', 'lock_id': lock['lock_id'],
              'lock': relative(lock_path), 'scope': scope.describe(), 'dataset': relative(folder),
              'dataset_manifest_sha256': identity, 'test_users': len(users), 'catalog_items': n_items,
              'candidate_rule': f'full warm catalog minus {"+".join(seen_splits)} history; models trained on train only',
              'results': results, 'paired_tests': paired, 'test_metrics_computed': True,
              'pre_checks': ['lock hash', 'dataset hash', 'artifact SHA256', 'validation reproduced from checkpoints']}
    with path.open('x', encoding='utf-8') as f:
        f.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    lines = [f"# Final test — {lock['name']} (lock `{lock['lock_id']}`)", '',
             f"{len(users)} test user, {n_items} quán. Mask lịch sử {'+'.join(seen_splits)}. Đánh giá sau khi khóa checkpoint.", '',
             '| Mô hình | Seeds | Recall@10 | nDCG@10 | Recall@20 | nDCG@20 |', '|---|---:|---:|---:|---:|---:|']
    for r in results:
        cells = []
        for m in ('recall@10', 'ndcg@10', 'recall@20', 'ndcg@20'):
            s = r['summary'][m]
            cells.append(f"{s['mean']:.4f}" + (f" ± {s['sample_std']:.4f}" if s['sample_std'] is not None else ''))
        lines.append(f"| {r['label']} | {len(r['runs'])} | " + ' | '.join(cells) + ' |')
    for t in paired:
        b = t['bootstrap']
        lines.append(f"\n- {t['a']} vs {t['b']} ({t['metric']}): Δ={b['mean_difference']:+.4f}, CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}], "
                     f"p={t['permutation']['p_value']:.3f} — {t['interpretation']}")
    path.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    append_ledger(ledger, {'lock_id': lock['lock_id'], 'lock': relative(lock_path), 'status': 'completed',
                           'at': datetime.now(timezone.utc).isoformat(), 'result': relative(path)})
    print('\n'.join(lines))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--lock', required=True, type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--confirm-final', action='store_true')
    parser.add_argument('--retry-crashed', action='store_true',
                        help='Only if the ledger shows a started attempt with no result file (process crashed).')
    parser.add_argument('--resamples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261120)
    run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
