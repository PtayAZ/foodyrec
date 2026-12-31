"""Summarize matched fixed-budget BPR/BM3 validation runs without reading test labels.

Runs are selected from the run index (artifacts/trained_*/run.json) by model, image
budget, seeds, epochs and fixed-budget policy, not by report filename. Output goes to
reports/<scope>/comparisons/validation_comparison_<inputs-hash>.{json,md}; existing
VALIDATION_COMPARISON.* files are left untouched.
"""
import argparse
import json
import statistics


def validate_runs(runs, model, seeds, identity, users, items, epochs):
    if len(runs) != len(seeds) or {r['config']['seed'] for r in runs} != set(seeds):
        raise ValueError('Missing or duplicate seeds: ' + model)
    signatures = set()
    for r in runs:
        c = dict(r['config'])
        if (r['model'] != model or r['split'] != 'validation'
                or r['dataset_manifest_sha256'] != identity
                or r['evaluated_users'] != users or r['items'] != items
                or c.get('early_stopping_enabled', True)
                or c['epochs'] != epochs or r['history'][-1]['epoch'] != epochs
                or r.get('test_metrics_computed') is not False):
            raise ValueError('Incompatible validation run: ' + model)
        c.pop('seed')
        signatures.add(json.dumps(c, sort_keys=True))
    if len(signatures) != 1:
        raise ValueError('Different configurations within model: ' + model)


def summarize(runs):
    return {m: {'mean': statistics.mean(r['metrics'][m] for r in runs),
                'sample_std': statistics.stdev(r['metrics'][m] for r in runs) if len(runs) > 1 else None}
            for m in ['recall@5', 'ndcg@5', 'recall@10', 'ndcg@10', 'recall@20', 'ndcg@20']}


def spec_from_args(args, include_tmlp=False):
    seeds = list(args.seeds)
    fixed = {'seeds': seeds, 'epochs': args.epochs, 'early_stopping': False}
    entries = [{'label': 'popularity', 'kind': 'popularity'},
               {'label': 'graph', 'kind': 'graph'},
               {'label': 'content_cosine', 'model': 'embedding', 'images_per_item': args.images_per_item},
               {'label': 'bpr', 'model': 'bpr'} | fixed,
               {'label': 'bm3', 'model': 'bm3', 'images_per_item': args.images_per_item} | fixed]
    paired = [['bm3', 'bpr']]
    if include_tmlp:
        entries.append({'label': 'tmlp', 'model': 'tmlp', 'variant': 'full', 'images_per_item': args.images_per_item} | fixed)
        paired = [['tmlp', 'bm3'], ['tmlp', 'bpr'], ['bm3', 'bpr']]
    name = ('tmlp_validation' if include_tmlp else 'validation_comparison') + f'_i{args.images_per_item}_e{args.epochs}'
    return {'name': name, 'title': 'So sánh validation cùng ngân sách' + (' (gồm TMLP)' if include_tmlp else ''),
            'protocol': args.protocol, 'entries': entries,
            'require_same_features': ['content_cosine', 'bm3'] + (['tmlp'] if include_tmlp else []),
            'paired_tests': paired, 'paired_metrics': ['ndcg@10', 'recall@20']}


def add_common(parser):
    from foodyrec.scope import add_scope_arguments
    add_scope_arguments(parser)
    parser.add_argument('--protocol', choices=['static', 'temporal'], default='static')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--images-per-item', type=int, default=5)
    return parser


def main(include_tmlp=False):
    from foodyrec.analysis.compare import run_spec
    from foodyrec.scope import scope_from_args
    parser = add_common(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    if len(set(args.seeds)) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error('At least two distinct seeds required')
    run_spec(spec_from_args(args, include_tmlp), scope_from_args(args))


if __name__ == '__main__':
    main()
