"""Train Popularity on locked train edges; evaluate validation only, no test metrics."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from foodyrec.collection.foody import ROOT
from foodyrec.data.locked import load_locked, read_jsonl
from foodyrec.data.prepare import digest, write_jsonl
from foodyrec.evaluation.metrics import user_metrics
from foodyrec.scope import add_scope_arguments, scope_from_args


def popularity_scores(train, n_items):
    """Train-only unique-user popularity per item index."""
    scores = Counter(r['item_id'] for r in train)
    return [scores[i] for i in range(n_items)]


def popularity_rank(train, n_items):
    scores = popularity_scores(train, n_items)
    return sorted(range(n_items), key=lambda item: (-scores[item], item))


def write_report(path, text, dataset_hash):
    """Write a deterministic baseline report; never replace one that belongs to another dataset."""
    if path.is_file():
        try:
            other = json.loads(path.read_text(encoding='utf-8')) if path.suffix == '.json' else None
        except ValueError:
            other = None
        if path.read_text(encoding='utf-8') == text:
            return 'unchanged'
        if other is None or other.get('dataset_manifest_sha256') != dataset_hash:
            print(f'Kept existing {path.name} (belongs to another dataset or run); see runs/ for this result.', flush=True)
            return 'kept_existing'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return 'written'


def run(args):
    scope = scope_from_args(args)
    required = ['id_maps.json', 'train.jsonl', 'validation.jsonl', 'seen_history.jsonl', 'eval_users.json']
    folder, manifest, manifest_hash, tables = load_locked(scope, args.protocol, required, args.dataset)
    train, validation, maps = tables['train.jsonl'], tables['validation.jsonl'], tables['id_maps.json']
    rank = popularity_rank(train, len(maps['items']))
    scores = popularity_scores(train, len(maps['items']))
    seen, targets = defaultdict(set), defaultdict(set)
    for r in tables['seen_history.jsonl']:
        if r['observed_in'] == 'train':
            seen[r['user_id']].add(r['item_id'])
    for r in validation:
        targets[r['user_id']].add(r['item_id'])
    users = tables['eval_users.json']['validation']
    if not users:
        raise ValueError('No eligible validation users')
    totals = {k: Counter() for k in args.k}
    recommendations, candidate_counts = [], []
    for user in users:
        if not targets[user] or targets[user] & seen[user]:
            raise ValueError('Empty targets or target overlaps observed training history')
        available = [item for item in rank if item not in seen[user]]
        if not targets[user] <= set(available):
            raise ValueError('Target outside ranking candidates')
        candidate_counts.append(len(available))
        for k in args.k:
            totals[k].update(user_metrics(available, targets[user], k))
        recommendations.append({'user_id': user, 'items': available[:max(args.k)]})
    result = {'model': 'Popularity', 'split': 'validation', 'protocol': manifest['config']['protocol'],
              'dataset': str(folder), 'dataset_manifest_sha256': manifest_hash,
              'training_positive_edges': len(train), 'evaluated_users': len(users), 'catalog_items': len(rank),
              'candidate_count_min': min(candidate_counts), 'candidate_count_max': max(candidate_counts),
              'metrics': {f'{metric}@{k}': totals[k][metric] / len(users) for k in args.k for metric in ('recall', 'ndcg')},
              'note': 'Full ranking, train-only unique-user popularity, deterministic item-index ties; mask all train observed pairs including low ratings. No test metrics computed.'}
    artifact = ROOT / 'artifacts' / ('popularity_' + (folder.name if folder.parent.name.isdigit() else folder.parent.name + '_' + folder.name))
    artifact.mkdir(parents=True, exist_ok=True)
    write_jsonl(artifact / 'validation_topk.jsonl', recommendations)
    (artifact / 'model.json').write_text(json.dumps({'scores': scores, 'dataset_manifest_sha256': manifest_hash}, indent=2)+'\n', encoding='utf-8')
    out = scope.report_dir(ROOT)
    name = 'popularity_' + manifest['config']['protocol'] + '_validation'
    body = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    write_report(out / 'runs' / f'{name}_{folder.name}.json', body, manifest_hash)
    write_report(out / (name + '.json'), body, manifest_hash)
    lines = ['# Popularity — validation', '', f"Protocol: {result['protocol']}. User: {len(users)}. Catalog: {len(rank)}.", '',
             '| K | Recall | nDCG |', '|---:|---:|---:|']
    for k in args.k:
        lines.append(f"| {k} | {result['metrics'][f'recall@{k}']:.6f} | {result['metrics'][f'ndcg@{k}']:.6f} |")
    lines += ['', result['note'], '', 'Đây là baseline validation, không phải kết quả test hay bằng chứng BM3 tốt hơn.']
    markdown = out / (name + '.md')
    if write_report(out / (name + '.json'), body, manifest_hash) != 'kept_existing':
        markdown.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_scope_arguments(parser)
    parser.add_argument('--protocol', choices=['static', 'temporal'], default='static')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--k', nargs='+', type=int, default=[5, 10, 20])
    args = parser.parse_args()
    if min(args.k) < 1:
        parser.error('K must be positive')
    run(args)
