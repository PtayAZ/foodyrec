"""End-to-end offline pipeline for any scope, resumable, with a dry-run plan.

  run.cmd pipeline --district-id 12                         status -> eda -> prepare -> popularity (historical default)
  run.cmd pipeline --district-id 12 --through compare --dry-run
  run.cmd pipeline --district-ids 12,13 --through train --models bpr,bm3,tmlp --seeds 42,43,44
  run.cmd pipeline --district-id 12 --crawl                  (opens a browser; manual login; explicit only)

Stages: crawl* -> status -> eda -> prepare -> popularity -> graph -> features -> train -> compare -> verify
(*only with --crawl). Each stage checks its inputs, skips work whose verified output
already exists (DB unchanged, dataset reused, run completed), and never overwrites
experiments. Final test is never part of this pipeline: use lock-selection + final-test.
Every invocation is logged to reports/<scope>/pipeline_runs/<timestamp>.json.
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from foodyrec.paths import CODE_ROOT, ROOT
from foodyrec.registry import load_registry
from foodyrec.scope import add_scope_arguments, parse_ids, scope_from_args

STAGES = ['crawl', 'status', 'eda', 'prepare', 'popularity', 'graph', 'features', 'train', 'compare', 'verify']
MODEL_STAGES = {'features', 'train', 'verify'}


def model_python():
    candidate = CODE_ROOT / '.venv-models' / 'Scripts' / 'python.exe'
    if not candidate.is_file():
        candidate = CODE_ROOT / '.venv-models' / 'bin' / 'python'
    if candidate.is_file():
        return str(candidate)
    if importlib.util.find_spec('torch') is not None:
        return sys.executable
    return None


def scope_flags(scope):
    return ['--district-ids', ','.join(map(str, scope.district_ids))] if scope.is_multi else ['--district-id', str(scope.district_id)]


def newer(output, source):
    return output.is_file() and source.is_file() and output.stat().st_mtime >= source.stat().st_mtime


def plan_stages(args, scope, registry):
    """Return [(stage, description, [commands], skip_reason_or_None)]."""
    through = STAGES.index(args.through)
    plan = []
    proto = ['--protocol', args.protocol]
    districts = scope.districts(registry)
    if args.crawl:
        cmds = [[sys.executable, '-m', 'foodyrec.collection.authenticated', '--district-id', str(d.district_id),
                 '--no-images', '--no-gallery', '--delay', '3'] for d in districts]
        plan.append(('crawl', 'authenticated collection (manual login)', cmds, None))
    for stage in ('status', 'eda'):
        cmds, skipped = [], []
        for d in districts:
            db = d.path('database', ROOT)
            out = d.path('reports', ROOT) / ('crawl_status.json' if stage == 'status' else 'eda_basic.json')
            if not db.is_file():
                raise FileNotFoundError(f'No database for district {d.district_id}: {db}. Collect first (--crawl).')
            if newer(out, db) and not args.force:
                skipped.append(d.district_id)
            else:
                cmds.append([sys.executable, '-m', f'foodyrec.analysis.{stage}', '--district-id', str(d.district_id)])
        plan.append((stage, f'{stage} per district', cmds, f'outputs newer than database for {skipped}' if skipped and not cmds else None))
    plan.append(('prepare', 'freeze/clean/split (reuses an identical dataset version)',
                 [[sys.executable, '-m', 'foodyrec.data.prepare', *scope_flags(scope), *proto]]
                 + ([[sys.executable, '-m', 'foodyrec.data.prepare', *scope_flags(scope), '--protocol', 'temporal']]
                    if args.temporal_diagnostic and args.protocol != 'temporal' else []), None))
    plan.append(('popularity', 'validation baseline', [[sys.executable, '-m', 'foodyrec.models.popularity', *scope_flags(scope), *proto]], None))
    plan.append(('graph', 'graph audit + 3-hop baseline', [[sys.executable, '-m', 'foodyrec.graph.user_item', *scope_flags(scope), *proto]], None))
    mpy = model_python() or '<missing .venv-models>'
    needs_features = any(m != 'bpr' for m in args.models)
    plan.append(('features', 'train-only image download + frozen E5/CLIP encoding',
                 [[mpy, '-m', 'foodyrec.data.features', *scope_flags(scope), *proto, '--images-per-item', str(args.images_per_item)]]
                 if needs_features else [], None if needs_features else 'no feature-based model requested'))
    plan_file = {'name': 'pipeline_' + scope.key, 'protocol': args.protocol, 'seeds': args.seeds,
                 'scope': {'district_ids': list(scope.district_ids)},
                 'defaults': {'epochs': args.epochs, 'batch_size': 256, 'threads': args.threads,
                              'disable_early_stopping': True, 'images_per_item': args.images_per_item},
                 'runs': [{'model': m} for m in args.models]}
    plan.append(('train', f'{len(args.models)} models x {len(args.seeds)} seeds (completed runs skipped)',
                 [[mpy, '-m', 'foodyrec.experiments.plan', '--plan', '<generated>', '--execute', *scope_flags(scope)]], None))
    plan.append(('compare', 'validation comparison report (idempotent)', [['<internal>']], None))
    plan.append(('verify', 'checkpoint/run/report consistency (--deep)',
                 [[mpy, '-m', 'foodyrec.analysis.consistency', *scope_flags(scope), *proto, '--deep']], None))
    return [p for p in plan if STAGES.index(p[0]) <= through], plan_file


def comparison_spec(args, scope):
    entries = [{'label': 'Popularity', 'kind': 'popularity'}, {'label': 'Graph 3 bước', 'kind': 'graph'}]
    fixed = {'seeds': args.seeds, 'epochs': args.epochs, 'early_stopping': False}
    for m in args.models:
        if m == 'embedding':
            entries.append({'label': 'Cosine', 'model': 'embedding', 'images_per_item': args.images_per_item})
        elif m == 'bpr':
            entries.append({'label': 'BPR-MF', 'model': 'bpr'} | fixed)
        else:
            entries.append({'label': m.upper(), 'model': m, 'images_per_item': args.images_per_item} | fixed)
    labels = [e['label'] for e in entries]
    paired = [[a, b] for a, b in [('TMLP', 'BM3'), ('BM3', 'BPR-MF'), ('TMLP', 'BPR-MF')] if a in labels and b in labels]
    return {'name': f'pipeline_{scope.key}_i{args.images_per_item}_e{args.epochs}', 'protocol': args.protocol,
            'title': f'Pipeline comparison, scope {scope.key}', 'entries': entries, 'paired_tests': paired}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--protocol', choices=['static', 'temporal'], default='static')
    parser.add_argument('--through', choices=STAGES[1:], default='popularity', help='Last stage to run (default: popularity).')
    parser.add_argument('--crawl', action='store_true', help='Start/resume authenticated collection first (manual login).')
    parser.add_argument('--temporal-diagnostic', action='store_true', help='Also prepare temporal data when the main protocol is static.')
    parser.add_argument('--models', default='bpr,embedding,bm3,tmlp')
    parser.add_argument('--seeds', default='42,43,44')
    parser.add_argument('--images-per-item', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true', help='Print the stage plan and exit.')
    parser.add_argument('--force', action='store_true', help='Re-run status/eda even if their outputs are newer than the DB.')
    args = parser.parse_args(argv)
    args.models = [m.strip() for m in args.models.split(',') if m.strip()]
    args.seeds = parse_ids(args.seeds)
    if set(args.models) - {'bpr', 'embedding', 'bm3', 'tmlp'}:
        parser.error('--models accepts bpr, embedding, bm3, tmlp')
    if args.crawl and importlib.util.find_spec('playwright') is None:
        parser.error('Playwright missing in this interpreter. Use run.cmd pipeline with .venv, or install requirements/collection.txt.')
    registry = load_registry()
    scope = scope_from_args(args, registry)
    stages, plan_file = plan_stages(args, scope, registry)
    report_dir = scope.report_dir(ROOT)
    log_dir = report_dir / 'pipeline_runs'
    record = {'started_at': datetime.now(timezone.utc).isoformat(), 'arguments': vars(args) | {'models': args.models},
              'scope': scope.describe(), 'stages': [], 'state': 'running', 'final_test_included': False}
    print(f'Pipeline scope {scope.key} ({scope.mode}), through {args.through}:')
    for stage, description, cmds, skip in stages:
        print(f'  [{stage}] {description}' + (f' - SKIP: {skip}' if skip else ''))
        for cmd in cmds:
            print('       ' + ' '.join(map(str, cmd)))
    if args.dry_run:
        print('\nDry run only; nothing executed.')
        return 0
    if any(s[0] in MODEL_STAGES and s[2] for s in stages) and model_python() is None:
        print('Model stages need torch: run commands\\setup_models.cmd first.', file=sys.stderr)
        return 1
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json')

    def persist():
        log_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    try:
        for stage, description, cmds, skip in stages:
            entry = {'stage': stage, 'state': 'skipped' if skip else 'running', 'reason': skip,
                     'started_at': datetime.now(timezone.utc).isoformat(), 'commands': []}
            record['stages'].append(entry)
            persist()
            if skip:
                continue
            print(f'\n=== {stage}: {description}', flush=True)
            if stage == 'compare':
                from foodyrec.analysis.compare import run_spec
                stem = run_spec(comparison_spec(args, scope), scope)
                entry.update(state='completed', output=str(stem))
                persist()
                continue
            for cmd in cmds:
                if stage == 'train':
                    generated = log_dir / (log_path.stem + '_plan.json')
                    generated.write_text(json.dumps(plan_file, indent=2) + '\n', encoding='utf-8')
                    cmd = [str(generated) if c == '<generated>' else c for c in cmd]
                full = [cmd[0], '-u', '-X', 'utf8', *cmd[1:]]
                completed = subprocess.run(full, cwd=CODE_ROOT)
                entry['commands'].append({'command': full, 'exit_code': completed.returncode})
                persist()
                if completed.returncode:
                    raise RuntimeError(f'{stage} failed with exit code {completed.returncode}; completed work is kept, rerun to resume')
            entry.update(state='completed', ended_at=datetime.now(timezone.utc).isoformat())
            persist()
        record.update(state='completed', ended_at=datetime.now(timezone.utc).isoformat())
        persist()
        print(f'\nPIPELINE COMPLETE through {args.through}. Log: {log_path}')
        print('Final test is not part of the pipeline: lock-selection, then final-test --confirm-final.')
        return 0
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt, LookupError) as exc:
        record.update(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}', ended_at=datetime.now(timezone.utc).isoformat())
        persist()
        print(record['error'], file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == '__main__':
    sys.exit(main())
