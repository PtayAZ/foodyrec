"""Audit a train-only bipartite graph and test three-hop normalized propagation.

Uses no image/text feature files, no pretrained encoder, no trainable embedding.
This is a collaborative graph baseline, not BM3 or trained LightGCN.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics

from foodyrec.paths import ROOT
from foodyrec.data.locked import load_locked
from foodyrec.data.prepare import digest, write_jsonl
from foodyrec.evaluation.metrics import user_metrics
from foodyrec.scope import add_scope_arguments, scope_from_args


def build_graph(train, n_users, n_items):
    edges = []
    for row in train:
        u, i = row['user_id'], row['item_id']
        if type(u) is not int or type(i) is not int or not 0 <= u < n_users or not 0 <= i < n_items:
            raise ValueError('User/item ID out of range')
        edges.append((u, i))
    if len(edges) != len(set(edges)):
        raise ValueError('Repeated training edge')
    neighbors = [set() for _ in range(n_users + n_items)]
    for u, i in edges:
        node = n_users + i
        neighbors[u].add(node)
        neighbors[node].add(u)
    if not neighbors or any(not ns for ns in neighbors):
        raise ValueError('Warm graph unexpectedly contains isolated nodes')
    adjacency = [{v: 1 / math.sqrt(len(ns) * len(neighbors[v])) for v in sorted(ns)} for ns in neighbors]
    return adjacency


def audit_graph(adjacency, n_users, n_items):
    if len(adjacency) != n_users + n_items:
        raise ValueError('Graph shape does not match ID maps')
    for u, ns in enumerate(adjacency):
        for v, weight in ns.items():
            if (u < n_users) == (v < n_users):
                raise ValueError('Non-bipartite edge or self-loop')
            if not math.isfinite(weight) or weight <= 0 or adjacency[v].get(u) != weight:
                raise ValueError('Invalid weight or asymmetric adjacency')
    components, visited = [], set()
    for start in range(len(adjacency)):
        if start in visited:
            continue
        pending, size = [start], 0
        visited.add(start)
        while pending:
            node = pending.pop(); size += 1
            for other in adjacency[node]:
                if other not in visited:
                    visited.add(other); pending.append(other)
        components.append(size)

    def degrees(nodes):
        values = [len(adjacency[u]) for u in nodes]
        return {'min': min(values), 'median': statistics.median(values),
                'mean': statistics.mean(values), 'max': max(values)}

    directed = sum(len(ns) for ns in adjacency)
    return {'users': n_users, 'items': n_items, 'nodes': len(adjacency), 'train_edges': directed // 2,
            'directed_adjacency_entries': directed, 'adjacency_shape': [len(adjacency), len(adjacency)],
            'user_item_shape': [n_users, n_items], 'bipartite_density': directed / 2 / (n_users * n_items),
            'connected_components': len(components), 'component_sizes': sorted(components, reverse=True),
            'isolated_nodes': sum(not ns for ns in adjacency), 'user_train_degree': degrees(range(n_users)),
            'item_train_degree': degrees(range(n_users, len(adjacency))),
            'checks': {'bipartite': True, 'symmetric': True, 'duplicate_edges': False, 'self_loops': False}}


def propagate(adjacency, user):
    # Starting from one user, S^3 reaches items through user -> item -> user -> item.
    # S = D^(-1/2) A D^(-1/2), with A built strictly from positive train edges.
    state = {user: 1.0}
    for _ in range(3):
        following = defaultdict(float)
        for node, score in state.items():
            for other, weight in adjacency[node].items():
                following[other] += score * weight
        state = dict(following)
    return state


def graph_score_rows(train, n_users, n_items, users):
    """Three-hop propagation scores for the given users (item index order)."""
    adjacency = build_graph(train, n_users, n_items)
    rows = {}
    for user in users:
        state = propagate(adjacency, user)
        rows[user] = [state.get(n_users + i, 0.0) for i in range(n_items)]
    return rows


def run(args):
    required = ['id_maps.json', 'train.jsonl', 'validation.jsonl', 'seen_history.jsonl', 'eval_users.json']
    scope = scope_from_args(args)
    folder, manifest, manifest_hash, tables = load_locked(scope, args.protocol, required, args.dataset)
    maps, train = tables['id_maps.json'], tables['train.jsonl']
    n_users, n_items = len(maps['users']), len(maps['items'])
    adjacency = build_graph(train, n_users, n_items)
    graph = audit_graph(adjacency, n_users, n_items)
    train_pairs = {(r['user_id'], r['item_id']) for r in train}
    val = tables['validation.jsonl']
    if train_pairs & {(r['user_id'], r['item_id']) for r in val}:
        raise ValueError('Validation edge leaked into train graph')
    targets, seen = defaultdict(set), defaultdict(set)
    for r in val:
        targets[r['user_id']].add(r['item_id'])
    for r in tables['seen_history.jsonl']:
        if r['observed_in'] == 'train':
            seen[r['user_id']].add(r['item_id'])
    users = tables['eval_users.json']['validation']
    if not users:
        raise ValueError('No validation users')
    totals = {k: Counter() for k in args.k}
    recommendations, candidate_counts = [], []
    for user in users:
        if not targets[user] or targets[user] & seen[user]:
            raise ValueError('Empty or already-observed validation targets')
        state = propagate(adjacency, user)
        candidates = [i for i in range(n_items) if i not in seen[user]]
        if not targets[user] <= set(candidates):
            raise ValueError('Target outside candidate catalog')
        ranked = sorted(candidates, key=lambda i: (-state.get(n_users + i, 0), i))
        candidate_counts.append(len(candidates))
        for k in args.k:
            totals[k].update(user_metrics(ranked, targets[user], k))
        recommendations.append({'user_id': user, 'items': ranked[:max(args.k)]})
    result = {'model': 'ThreeHopUserItemPropagation', 'split': 'validation',
              'protocol': manifest['config']['protocol'], 'dataset': str(folder),
              'dataset_manifest_sha256': manifest_hash, 'loaded_inputs': required,
              'uses_text': False, 'uses_images': False, 'uses_trainable_embeddings': False,
              'graph': graph, 'validation_edges_in_train': 0, 'evaluated_users': len(users),
              'candidate_count_min': min(candidate_counts), 'candidate_count_max': max(candidate_counts),
              'metrics': {f'{metric}@{k}': totals[k][metric] / len(users) for k in args.k for metric in ('recall', 'ndcg')},
              'notes': ['Fixed three-hop symmetric-normalized train graph propagation; no hyperparameter search.',
                        'Full warm catalog ranking, train seen mask includes low-rated observations; deterministic ties.',
                        'Not trained BM3/LightGCN and not a substitute for multimodal experiments.',
                        'Only validation metrics computed; no test labels or feature files loaded.']}
    report_dir = scope.report_dir(ROOT)
    report_dir.mkdir(parents=True, exist_ok=True)
    popularity = report_dir / ('popularity_' + result['protocol'] + '_validation.json')
    if popularity.exists():
        other = json.loads(popularity.read_text(encoding='utf-8'))
        if other['dataset_manifest_sha256'] == manifest_hash:
            result['popularity_same_dataset'] = other['metrics']
    artifact = ROOT / 'artifacts' / ('user_item_graph_' + (folder.name if folder.parent.name.isdigit() else folder.parent.name + '_' + folder.name))
    artifact.mkdir(parents=True, exist_ok=True)
    write_jsonl(artifact / 'normalized_adjacency.jsonl',
                ({'source': u, 'target': v, 'weight': w} for u, ns in enumerate(adjacency) for v, w in ns.items()))
    write_jsonl(artifact / 'validation_topk.jsonl', recommendations)
    (artifact / 'graph_manifest.json').write_text(json.dumps({'dataset_manifest_sha256': manifest_hash,
        'node_order': 'users [0,U), items [U,U+I) in id_maps.json order', 'normalization': 'D^-1/2 A D^-1/2',
        'graph': graph, 'artifact_sha256': {p.name: digest(p) for p in [artifact/'normalized_adjacency.jsonl', artifact/'validation_topk.jsonl']}}
        , ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    name = 'user_item_graph_' + result['protocol']
    from foodyrec.models.popularity import write_report
    body = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    write_report(report_dir / 'runs' / f'{name}_{folder.name}.json', body, manifest_hash)
    legacy_state = write_report(report_dir / (name + '.json'), body, manifest_hash)
    lines = ['# Kiểm tra đồ thị user–item, không ảnh/văn bản', '',
             f"Graph train: {n_users} user, {n_items} quán, {graph['train_edges']} cạnh; {graph['connected_components']} thành phần liên thông.", '',
             'Đồ thị hai phía, đối xứng, không cạnh trùng/self-loop; validation không nằm trong graph train. Chỉ đọc train, validation, ID maps và lịch sử seen; không đọc feature hoặc nhãn test.', '',
             'Baseline cố định: user → quán → user → quán, dùng S³ với S=D^(-1/2)AD^(-1/2). Không có tham số học, không phải BM3/LightGCN đã huấn luyện.', '',
             '| K | Recall validation | nDCG validation |', '|---:|---:|---:|']
    for k in args.k:
        lines.append(f"| {k} | {result['metrics'][f'recall@{k}']:.6f} | {result['metrics'][f'ndcg@{k}']:.6f} |")
    lines += ['', 'Cùng manifest/catalog/seen mask với Popularity. Không diễn giải kết quả này là hiệu quả mô hình ảnh/văn bản.']
    if legacy_state != 'kept_existing':
        (report_dir / (name+'.md')).write_text('\n'.join(lines)+'\n', encoding='utf-8')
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
