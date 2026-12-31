"""Validation comparison reports from an explicit spec, never by report filename.

Usage:
  run.cmd compare --spec configs/comparisons/validation_i5_3seeds.json [--district-id 12]

Each entry selects runs from artifacts/trained_*/run.json by attributes (model, variant,
image budget, epochs, stopping policy, seeds). Ambiguity is an error, so the best
score is never picked silently. Popularity and graph baselines are recomputed
(deterministic, cheap). All entries must share the dataset manifest, evaluated users
and catalog; feature-based entries listed in require_same_features must share the
feature manifest. Output goes to reports/<scope>/comparisons/<name>_<inputs-hash>.*
and is never overwritten: identical inputs give the identical file name.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from math import isclose
from pathlib import Path

from foodyrec.analysis.model_comparison import validate_runs
from foodyrec.analysis.stats import (compare_paired, interpret, per_user_metrics, seed_averaged, seed_summary,
                                     targets_from_rows, validate_validation_topk, validation_history)
from foodyrec.artifacts import relative
from foodyrec.data.locked import load_locked, read_jsonl
from foodyrec.data.prepare import digest
from foodyrec.evaluation.metrics import user_metrics
from foodyrec.experiments.runs import legacy_identity, resolve_entry, scan_runs
from foodyrec.paths import ROOT
from foodyrec.scope import add_scope_arguments, scope_from_args

ALL_METRICS = ['recall@5', 'ndcg@5', 'recall@10', 'ndcg@10', 'recall@20', 'ndcg@20']
PRIMARY = ['recall@10', 'ndcg@10', 'recall@20', 'ndcg@20']


def deterministic_rankings(kind, tables):
    """Popularity or graph rankings recomputed from locked train data (top 20 per validation user)."""
    maps, train = tables['id_maps.json'], tables['train.jsonl']
    n_users, n_items = len(maps['users']), len(maps['items'])
    seen = validation_history(tables)
    users = tables['eval_users.json']['validation']
    if kind == 'popularity':
        from foodyrec.models.popularity import popularity_rank
        rank = popularity_rank(train, n_items)
        return [{'user_id': u, 'items': [i for i in rank if i not in seen[u]][:20]} for u in users]
    if kind == 'graph':
        from foodyrec.graph.user_item import graph_score_rows
        rows = graph_score_rows(train, n_users, n_items, users)
        return [{'user_id': u, 'items': sorted((i for i in range(n_items) if i not in seen[u]),
                                               key=lambda i: (-rows[u][i], i))[:20]} for u in users]
    raise ValueError('Unknown deterministic baseline: ' + kind)


def macro(per_user, metrics=ALL_METRICS):
    out = {}
    for metric in metrics:
        name, k = metric.split('@')
        values = [v[int(k)][name] for v in per_user.values()]
        out[metric] = sum(values) / len(values)
    return out


def per_user_all_k(topk_rows, targets):
    result = {}
    for k in (5, 10, 20):
        for user, values in per_user_metrics(topk_rows, targets, k).items():
            result.setdefault(user, {})[k] = values
    return result


def flatten(per_user):
    return {u: {f'{m}@{k}': v[k][m] for k in v for m in v[k]} for u, v in per_user.items()}


def run(args):
    spec = json.loads(Path(args.spec).read_text(encoding='utf-8'))
    return run_spec(spec, scope_from_args(args), args.dataset, args.resamples, args.seed)


def run_spec(spec, scope, dataset=None, resamples=10000, seed=20261120):
    from types import SimpleNamespace
    args = SimpleNamespace(dataset=dataset, resamples=resamples, seed=seed)
    protocol = spec.get('protocol', 'static')
    required = ['id_maps.json', 'train.jsonl', 'validation.jsonl', 'seen_history.jsonl', 'eval_users.json']
    folder, manifest, identity, tables = load_locked(scope, protocol, required, args.dataset)
    users = tables['eval_users.json']['validation']
    items = len(tables['id_maps.json']['items'])
    targets = targets_from_rows(tables['validation.jsonl'])
    rows = scan_runs(identity)
    entries, fingerprints = [], []
    for entry in spec['entries']:
        label = entry['label']
        if entry.get('kind') in ('popularity', 'graph'):
            topk = deterministic_rankings(entry['kind'], tables)
            per_user = per_user_all_k(topk, targets)
            entries.append({'label': label, 'kind': entry['kind'], 'runs': [], 'per_seed_user': [flatten(per_user)],
                            'per_run_metrics': [macro(per_user)], 'deterministic': True})
            fingerprints.append([label, entry['kind'], identity])
            continue
        model = entry['model']
        selected = resolve_entry(rows, entry)
        runs = [r['run'] for r in selected]
        if model != 'embedding' and entry.get('early_stopping') is False and not entry.get('artifacts'):
            validate_runs(runs, model, entry['seeds'], identity, len(users), items, entry['epochs'])
        per_seed_user, per_run = [], []
        for r in selected:
            if r['run']['evaluated_users'] != len(users) or r['run']['items'] != items:
                raise ValueError(f'{label}: run uses a different evaluation cohort')
            topk = read_jsonl(Path(r['artifact_dir']) / 'validation_topk.jsonl')
            try:
                validate_validation_topk(topk, tables, 20)
            except ValueError as exc:
                raise ValueError(f'{label}: {r["artifact_dir"]}: {exc}') from exc
            per_user = per_user_all_k(topk, targets)
            recomputed = macro(per_user)
            for metric in ALL_METRICS:
                if not isclose(recomputed[metric], r['metrics'][metric], rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(f'{label}: validation_topk.jsonl does not reproduce run.json {metric} ({r["artifact_dir"]})')
            per_seed_user.append(flatten(per_user))
            per_run.append(r['metrics'])
            fingerprints.append([label, relative(r['path']), digest(Path(r['path']))])
        entries.append({'label': label, 'kind': model, 'variant': entry.get('variant', 'full'),
                        'runs': [{'seed': r['seed'], 'best_epoch': r['best_epoch'], 'artifact': relative(r['artifact_dir']),
                                  'experiment_id': legacy_identity(r, manifest, folder, identity),
                                  'feature_manifest_sha256': r['feature_manifest_sha256'], 'metrics': r['metrics']}
                                 for r in selected],
                        'per_seed_user': per_seed_user, 'per_run_metrics': per_run, 'deterministic': model == 'embedding',
                        'config': {k: v for k, v in runs[0]['config'].items() if k != 'seed'}})
    by_label = {e['label']: e for e in entries}
    shared = spec.get('require_same_features') or []
    feature_sets = {lab: {r['feature_manifest_sha256'] for r in by_label[lab]['runs']} for lab in shared}
    if len(set().union(*feature_sets.values()) if feature_sets else set()) > 1:
        raise ValueError(f'Entries {shared} use different feature manifests: {feature_sets}')
    summary = {e['label']: {m: seed_summary([r[m] for r in e['per_run_metrics']]) for m in ALL_METRICS} for e in entries}
    paired = []
    for a, b in spec.get('paired_tests', []):
        ua, ub = seed_averaged(by_label[a]['per_seed_user']), seed_averaged(by_label[b]['per_seed_user'])
        for metric in spec.get('paired_metrics', ['ndcg@10', 'recall@20']):
            result = compare_paired(ua, ub, metric, args.resamples, args.seed) | {'a': a, 'b': b}
            result['interpretation'] = interpret(result)
            paired.append(result)
    inputs_hash = hashlib.sha256(json.dumps([spec, fingerprints, identity, args.resamples, args.seed],
                                            sort_keys=True).encode()).hexdigest()[:12]
    out = scope.report_dir(ROOT) / 'comparisons'
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{spec['name']}_{inputs_hash}"
    if stem.with_suffix('.json').exists():
        print(f'Unchanged inputs; existing report kept: {relative(stem.with_suffix(".json"))}')
        return stem
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'name': spec['name'], 'spec': spec,
              'inputs_sha256_12': inputs_hash, 'scope': scope.describe(), 'dataset': relative(folder),
              'dataset_manifest_sha256': identity, 'split': 'validation', 'evaluated_users': len(users),
              'catalog_items': items, 'summary': summary,
              'entries': [{k: v for k, v in e.items() if k not in ('per_seed_user',)} for e in entries],
              'paired_tests': paired, 'sampling_units': {
                  'seed': 'mean, sample SD and t-based 95% CI across training seeds on one fixed split',
                  'user': 'paired bootstrap / sign-flip permutation over validation users, per-user values averaged over seeds'},
              'test_metrics_computed': False}
    stem.with_suffix('.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    stem.with_suffix('.md').write_text(markdown(result), encoding='utf-8')
    print(markdown(result))
    print('Saved ' + relative(stem.with_suffix('.md')))
    return stem


def fmt(stat):
    text = f"{stat['mean']:.4f}"
    if stat['sample_std'] is not None:
        text += f" ± {stat['sample_std']:.4f}"
    return text


def markdown(result):
    spec = result['spec']
    lines = [f"# {spec.get('title', result['name'])}", '',
             f"Validation ({result['spec'].get('protocol', 'static')}), scope `{result['scope']['scope_key']}`, dataset `{result['dataset']}`. "
             f"{result['evaluated_users']} user, {result['catalog_items']} quán, full-ranking với mask lịch sử train. "
             f"Manifest `{result['dataset_manifest_sha256'][:12]}…`. Không đọc nhãn test.", '',
             '| Mô hình | Seeds | ' + ' | '.join(m.replace('recall', 'Recall').replace('ndcg', 'nDCG') for m in PRIMARY) + ' |',
             '|---|---:|' + '---:|' * len(PRIMARY)]
    for entry in result['entries']:
        n = len(entry['runs']) if entry['runs'] else 1
        lines.append(f"| {entry['label']} | {n} | " + ' | '.join(fmt(result['summary'][entry['label']][m]) for m in PRIMARY) + ' |')
    lines += ['', '± là độ lệch chuẩn mẫu giữa các seed trên cùng một split (không phải khoảng tin cậy). '
              'Popularity, graph và cosine là xác định nên chỉ có một lần chạy.', '',
              '## Khoảng tin cậy 95% theo seed (t-Student) cho nDCG@10', '', '| Mô hình | n | Mean | 95% CI |', '|---|---:|---:|---|']
    for entry in result['entries']:
        s = result['summary'][entry['label']]['ndcg@10']
        ci = f"[{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]" if s['ci95'] else '—'
        lines.append(f"| {entry['label']} | {s['n']} | {s['mean']:.4f} | {ci} |")
    if result['paired_tests']:
        lines += ['', '## So sánh cặp theo user (validation)', '',
                  '| A vs B | Metric | Mean A | Mean B | Δ (A−B) | Bootstrap 95% CI | p (sign-flip) | A>B / A<B / = | Diễn giải |',
                  '|---|---|---:|---:|---:|---|---:|---|---|']
        for t in result['paired_tests']:
            b = t['bootstrap']
            lines.append(f"| {t['a']} vs {t['b']} | {t['metric']} | {t['mean_a']:.4f} | {t['mean_b']:.4f} | {b['mean_difference']:+.4f} | "
                         f"[{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | {t['permutation']['p_value']:.3f} | "
                         f"{t['wins_a']}/{t['wins_b']}/{t['ties']} | {t['interpretation']} |")
        lines += ['', 'Đơn vị lấy mẫu là user; giá trị mỗi user được lấy trung bình qua seed trước khi ghép cặp. '
                  'Đây là phân tích thăm dò trên validation đã dùng để chọn checkpoint, nên p-value lạc quan; không thay thế đánh giá test đã khoá.']
    lines += ['', '## Run được dùng', '', '| Mô hình | Seed | Best epoch | Experiment ID | Artifact |', '|---|---:|---:|---|---|']
    for entry in result['entries']:
        for r in entry['runs']:
            lines.append(f"| {entry['label']} | {r['seed']} | {r['best_epoch']} | `{r['experiment_id']}` | `{r['artifact']}` |")
    lines += ['', f"Inputs hash `{result['inputs_sha256_12']}`. Tạo lại: `run.cmd compare --spec <spec>` (kết quả giống hệt sẽ không ghi lại)."]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--spec', required=True, type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--resamples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261120, help='RNG seed for bootstrap/permutation.')
    run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
