"""Configurable experiment plans (JSON), dry-run by default.

  run.cmd experiment --plan configs/experiments/tmlp_ablation.json            # show plan + status
  run.cmd experiment --plan configs/experiments/tmlp_ablation.json --execute  # train pending runs
  run.cmd experiment --plan ... --execute --max-runs 2 --district-ids 12,13   # limit / override scope

A plan lists model runs (model, variant, image budget, seeds, epochs, batch size,
stopping policy, output root). Completed runs are detected in the run index and
skipped, so an interrupted plan resumes. Nothing is executed without --execute.
Plans never evaluate on test.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from foodyrec.data.locked import load_locked
from foodyrec.experiments.runs import scan_runs, select_runs
from foodyrec.paths import CODE_ROOT, ROOT
from foodyrec.scope import Scope, add_scope_arguments, scope_from_args

RUN_KEYS = {'model', 'variant', 'images_per_item', 'seeds', 'epochs', 'batch_size', 'dim', 'threads',
            'disable_early_stopping', 'artifacts_dir', 'protocol', 'label'}


def plan_scope(plan, args):
    if any(getattr(args, k, None) for k in ('district_id', 'district_ids', 'all_districts')):
        return scope_from_args(args)
    scope = plan.get('scope') or {}
    if 'district_ids' in scope:
        ids = scope['district_ids']
        return Scope(tuple(ids), 'multi' if len(ids) > 1 else 'single')
    if 'district_id' in scope:
        return Scope((scope['district_id'],), 'single')
    return scope_from_args(args)


def expand(plan):
    defaults = plan.get('defaults', {})
    jobs = []
    for spec in plan['runs']:
        unknown = set(spec) - RUN_KEYS
        if unknown:
            raise ValueError(f'Unknown run keys {sorted(unknown)} in plan {plan["name"]}')
        merged = defaults | spec
        seeds = merged.get('seeds', plan.get('seeds', [42]))
        for seed in (seeds if merged['model'] != 'embedding' else [seeds[0]]):
            jobs.append({k: v for k, v in merged.items() if k != 'seeds'} | {'seed': seed})
    return jobs


def command(job, scope, python):
    cmd = [python, '-u', '-X', 'utf8', '-m', 'foodyrec.models.train', '--model', job['model'],
           '--protocol', job.get('protocol', 'static'), '--seed', str(job['seed'])]
    cmd += ['--district-ids', ','.join(map(str, scope.district_ids))] if scope.is_multi else ['--district-id', str(scope.district_id)]
    for key, flag in [('images_per_item', '--images-per-item'), ('epochs', '--epochs'), ('batch_size', '--batch-size'),
                      ('dim', '--dim'), ('threads', '--threads'), ('artifacts_dir', '--artifacts-dir')]:
        if job.get(key) is not None and not (key == 'images_per_item' and job['model'] == 'bpr'):
            cmd += [flag, str(job[key])]
    if job['model'] == 'tmlp' and job.get('variant', 'full') != 'full':
        cmd += ['--variant', job['variant']]
    if job.get('disable_early_stopping') and job['model'] != 'embedding':
        cmd.append('--disable-early-stopping')
    return cmd


def status(job, rows):
    try:
        select_runs(rows, job['model'], [job['seed']], job.get('variant', 'full'),
                    job.get('images_per_item') if job['model'] != 'bpr' else None,
                    job.get('epochs') if job['model'] != 'embedding' else None,
                    (not job.get('disable_early_stopping')) if job['model'] != 'embedding' else None)
        return 'completed'
    except LookupError as exc:
        return 'ambiguous' if 'runs match' in str(exc) else 'pending'


def run(args):
    plan = json.loads(Path(args.plan).read_text(encoding='utf-8'))
    scope = plan_scope(plan, args)
    _, _, identity, _ = load_locked(scope, plan.get('protocol', 'static'), ['id_maps.json'])
    rows = scan_runs(identity)
    python = args.python or sys.executable
    jobs = expand(plan)
    table = [(job, status(job, rows)) for job in jobs]
    print(f"Plan {plan['name']} on scope {scope.key}: {len(jobs)} runs, "
          f"{sum(s == 'completed' for _, s in table)} completed, {sum(s == 'pending' for _, s in table)} pending.")
    for job, state in table:
        label = f"{job['model']}[{job.get('variant', 'full')}] seed={job['seed']} img={job.get('images_per_item')} epochs={job.get('epochs')}"
        print(f'  {state:10s} {label}')
    pending = [job for job, state in table if state == 'pending']
    if any(state == 'ambiguous' for _, state in table):
        raise SystemExit('Ambiguous completed runs exist; resolve explicitly before executing.')
    if not args.execute:
        print('\nDry run. Commands that --execute would start:')
        for job in pending[:args.max_runs or None]:
            print('  ' + ' '.join(command(job, scope, python)))
        return 0
    for index, job in enumerate(pending[:args.max_runs or None], 1):
        cmd = command(job, scope, python)
        print(f'\n[{index}/{len(pending)}] ' + ' '.join(cmd), flush=True)
        completed = subprocess.run(cmd, cwd=CODE_ROOT, env=None)
        if completed.returncode:
            print(f'Run failed with exit code {completed.returncode}; completed runs are kept, rerun the plan to resume.')
            return completed.returncode
    if plan.get('report_spec') and not args.max_runs:
        print(f"\nAll runs present. Report: run.cmd compare --spec {plan['report_spec']}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--execute', action='store_true', help='Actually train pending runs (default: dry run).')
    parser.add_argument('--max-runs', type=int, default=0, help='Execute at most N pending runs.')
    parser.add_argument('--python', help='Interpreter with torch (default: current interpreter).')
    return run(parser.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
