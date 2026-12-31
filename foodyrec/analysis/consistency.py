"""Check that checkpoints, run.json files and reports agree; never edits any of them.

Checks for one scope/dataset:
  1. every trained run: required files exist, run.json fields are coherent;
     validation_topk.jsonl reproduces run.json metrics;
  2. --deep: rebuild the model from model.pt (needs .venv-models) and re-score validation;
     metrics must equal run.json (proves the checkpoint is the validated one);
  3. every report JSON that cites an artifact or another report: the cited numbers must
     still be the numbers in that source. Overwritten legacy reports are flagged as
     stale and the run that actually holds the cited numbers is named when found.
Writes reports/<scope>/consistency/RUN_CONSISTENCY_<timestamp>.{json,md}.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from foodyrec.artifacts import relative
from foodyrec.data.locked import load_locked, read_jsonl
from foodyrec.experiments.runs import legacy_identity, scan_runs
from foodyrec.paths import ROOT
from foodyrec.scope import add_scope_arguments, scope_from_args

TOL = 1e-9
METRICS = ['recall@5', 'ndcg@5', 'recall@10', 'ndcg@10', 'recall@20', 'ndcg@20']


def same_metrics(a, b, keys=METRICS):
    keys = [k for k in keys if k in (a or {}) and k in (b or {})]
    return bool(keys) and all(abs(a[k] - b[k]) <= TOL for k in keys)


def norm(path):
    return str(path).replace('\\', '/').rstrip('/')


def validation_metrics_from_topk(topk, targets, ks=(5, 10, 20)):
    from foodyrec.evaluation.metrics import user_metrics
    sums = {f'{m}@{k}': 0. for k in ks for m in ('recall', 'ndcg')}
    for row in topk:
        for k in ks:
            values = user_metrics(row['items'][:k], targets[row['user_id']], k)
            for m in ('recall', 'ndcg'):
                sums[f'{m}@{k}'] += values[m]
    return {k: v / len(topk) for k, v in sums.items()}


def check_runs(rows, tables, deep, manifest, folder, identity):
    from foodyrec.analysis.stats import targets_from_rows, validate_validation_topk
    targets = targets_from_rows(tables['validation.jsonl'])
    results = []
    for row in rows:
        run, artifact = row['run'], Path(row['artifact_dir'])
        issues = []
        needed = ['run.json', 'validation_topk.jsonl'] + (['user_profile.npy'] if run['model'] == 'embedding' else ['model.pt'])
        issues += [f'missing {n}' for n in needed if not (artifact / n).is_file()]
        if norm(run.get('artifact', '')) != norm(relative(artifact)):
            issues.append(f"run.json artifact field {run.get('artifact')} != folder {relative(artifact)}")
        if run.get('test_metrics_computed') is not False:
            issues.append('test_metrics_computed is not False in a validation run')
        ks = sorted({int(metric.partition('@')[2]) for metric in run['metrics']})
        if not issues:
            topk = read_jsonl(artifact / 'validation_topk.jsonl')
            try:
                validate_validation_topk(topk, tables, max(ks))
                if not same_metrics(validation_metrics_from_topk(topk, targets, ks), run['metrics'], run['metrics']):
                    issues.append('validation_topk.jsonl does not reproduce run.json metrics')
            except ValueError as exc:
                issues.append(f'invalid validation_topk.jsonl: {exc}')
        deep_state = None
        if deep and not issues:
            import numpy as np
            from foodyrec.models.factory import restore_scores
            from foodyrec.models.train import evaluate, validation_inputs
            maps = tables['id_maps.json']
            try:
                scores = restore_scores(run | {'_artifact_dir': str(artifact)}, folder, identity, tables['train.jsonl'],
                                        len(maps['users']), len(maps['items']))
                t, seen = validation_inputs(tables)
                metrics, top = evaluate(np.asarray(scores), t, seen, tables['eval_users.json']['validation'], ks)
                if not same_metrics(metrics, run['metrics'], run['metrics']):
                    deep_state = 'metrics_differ'
                    issues.append('checkpoint re-scoring differs from run.json: ' +
                                  ', '.join(f'{k}={metrics[k]:.6f}/{run["metrics"][k]:.6f}' for k in run['metrics']))
                elif {r['user_id']: r['items'] for r in topk} != {r['user_id']: r['items'] for r in top}:
                    deep_state = 'ranking_differs'
                    issues.append('checkpoint re-scoring differs from saved validation top-k rankings')
                else:
                    deep_state = 'reproduced'
            except Exception as exc:  # report, keep checking other runs
                deep_state = 'error'
                issues.append(f'deep check failed: {type(exc).__name__}: {exc}')
        results.append({'artifact': relative(artifact), 'model': run['model'], 'variant': row['variant'], 'seed': row['seed'],
                        'images_per_item': row['images_per_item'], 'epochs': row['epochs'],
                        'early_stopping': row['early_stopping'],
                        'experiment_id': legacy_identity(row, manifest, folder, identity),
                        'status': 'consistent' if not issues else 'inconsistent', 'deep': deep_state, 'issues': issues})
    return results


def walk(value, trail=''):
    if isinstance(value, dict):
        if isinstance(value.get('metrics'), dict) and ('artifact' in value or 'report' in value):
            yield trail, value
        for key, child in value.items():
            if key != 'metrics':
                yield from walk(child, f'{trail}.{key}' if trail else key)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from walk(child, f'{trail}[{i}]')


def check_reports(report_dir, rows):
    by_artifact = {norm(relative(r['artifact_dir'])): r for r in rows}
    findings = []
    paths = sorted(report_dir.glob('*.json')) + sorted((report_dir / 'runs').glob('*.json'))
    for path in paths:
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
        except ValueError:
            continue
        for trail, cited in walk(value):
            finding = {'report': relative(path), 'location': trail or '(top level)'}
            if 'artifact' in cited and cited['artifact']:
                run = by_artifact.get(norm(cited['artifact']))
                if run is None:
                    finding.update(status='artifact_not_in_scope_or_missing', cited=cited['artifact'])
                elif not same_metrics(cited['metrics'], run['metrics']):
                    finding.update(status='metrics_differ_from_artifact', cited=cited['artifact'])
                elif 'config' in cited and cited['config'] != run['run']['config']:
                    finding.update(status='config_differs_from_artifact', cited=cited['artifact'])
                else:
                    finding.update(status='consistent', cited=cited['artifact'])
            else:
                source = report_dir / cited['report']
                if not source.is_file():
                    finding.update(status='cited_report_missing', cited=cited['report'])
                else:
                    holder = json.loads(source.read_text(encoding='utf-8'))
                    if same_metrics(cited['metrics'], holder.get('metrics')):
                        finding.update(status='consistent', cited=cited['report'])
                    else:
                        matches = [relative(r['artifact_dir']) for r in rows if same_metrics(cited['metrics'], r['metrics'])]
                        finding.update(status='stale_cited_report_overwritten', cited=cited['report'],
                                       current_holder_artifact=holder.get('artifact'), numbers_found_in=matches)
            if finding['status'] != 'consistent' or trail == '':
                findings.append(finding)
    return findings


def run(args):
    scope = scope_from_args(args)
    required = ['id_maps.json', 'train.jsonl', 'validation.jsonl', 'seen_history.jsonl', 'eval_users.json']
    folder, manifest, identity, tables = load_locked(scope, args.protocol, required, args.dataset)
    rows = scan_runs(identity)
    runs = check_runs(rows, tables, args.deep, manifest, folder, identity)
    reports = check_reports(scope.report_dir(ROOT), rows)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'scope': scope.describe(), 'dataset': relative(folder),
              'dataset_manifest_sha256': identity, 'deep': args.deep, 'runs': runs, 'reports': reports,
              'summary': {'runs': len(runs), 'runs_inconsistent': sum(r['status'] != 'consistent' for r in runs),
                          'deep_reproduced': sum(r['deep'] == 'reproduced' for r in runs),
                          'report_citations_problematic': sum(f['status'] != 'consistent' for f in reports)},
              'policy': 'Read-only check. Stale legacy reports are kept unchanged; use run.cmd compare with a spec to rebuild tables from artifacts.'}
    out = scope.report_dir(ROOT) / 'consistency'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'RUN_CONSISTENCY_{stamp}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = [f'# Kiểm tra nhất quán checkpoint ↔ run.json ↔ report ({stamp})', '',
             f"Scope `{scope.key}`, dataset `{relative(folder)}`. Deep re-scoring: {'có' if args.deep else 'không'}.", '',
             f"Runs: {result['summary']['runs']}, không nhất quán: {result['summary']['runs_inconsistent']}, "
             f"tái lập được từ checkpoint: {result['summary']['deep_reproduced']}. Trích dẫn report có vấn đề: {result['summary']['report_citations_problematic']}.", '',
             '| Artifact | Model | Variant | Seed | Ảnh | Epoch | ES | Experiment ID | Trạng thái | Deep |', '|---|---|---|---:|---:|---:|---|---|---|---|']
    for r in runs:
        lines.append(f"| `{r['artifact'].split('/')[-1]}` | {r['model']} | {r['variant']} | {r['seed']} | {r['images_per_item']} | {r['epochs']} | "
                     f"{r['early_stopping']} | `{r['experiment_id']}` | {r['status']} | {r['deep'] or '—'} |")
    issues = [f for f in reports if f['status'] != 'consistent']
    lines += ['', '## Report trích dẫn số liệu không còn khớp', '']
    if not issues:
        lines.append('Không có.')
    for f in issues:
        lines.append(f"- `{f['report']}` → {f['location']}: **{f['status']}** (nguồn `{f['cited']}`"
                     + (f"; số liệu được trích hiện nằm ở {', '.join('`'+m+'`' for m in f.get('numbers_found_in', []))}" if f.get('numbers_found_in') else '')
                     + (f"; file nguồn hiện chứa `{f.get('current_holder_artifact')}`" if f.get('current_holder_artifact') else '') + ')')
    for r in runs:
        for issue in r['issues']:
            lines.append(f"- run `{r['artifact']}`: {issue}")
    lines += ['', 'Không file report/checkpoint nào bị sửa. Bảng đúng được tái tạo bằng `run.cmd compare --spec configs/comparisons/<spec>.json`.']
    (out / f'RUN_CONSISTENCY_{stamp}.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return 1 if result['summary']['runs_inconsistent'] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--protocol', choices=['static', 'temporal'], default='static')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--deep', action='store_true', help='Rebuild each checkpoint and re-score validation (needs torch).')
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
