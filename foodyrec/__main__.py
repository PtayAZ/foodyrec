"""Project command line: python -m foodyrec <command> [options]."""
import runpy
import sys

COMMANDS = {
    'crawl': ('foodyrec.collection.authenticated', 'Collect with manual browser login'),
    'crawl-public': ('foodyrec.collection.foody', 'Collect public responses'),
    'survey': ('foodyrec.collection.survey', 'Compare district pilot samples'),
    'status': ('foodyrec.analysis.status', 'Read collection status'),
    'eda': ('foodyrec.analysis.eda', 'Describe the current SQLite data'),
    'audit': ('foodyrec.analysis.audit', 'Audit an explicit database'),
    'init-db': ('foodyrec.data.init_db', 'Initialize an empty database'),
    'export': ('foodyrec.data.export', 'Export SQLite tables and reports'),
    'prepare': ('foodyrec.data.prepare', 'Freeze, clean and split data'),
    'pipeline': ('foodyrec.pipeline', 'Run offline pipeline; --crawl is explicit'),
    'popularity': ('foodyrec.models.popularity', 'Evaluate Popularity on validation'),
    'graph': ('foodyrec.graph.user_item', 'Audit train graph and run interaction-only propagation'),
    'features': ('foodyrec.data.features', 'Download train images and encode Vietnamese text/images'),
    'train': ('foodyrec.models.train', 'Train BPR, content cosine, BM3 or TMLP on validation'),
    'seed-report': ('foodyrec.analysis.seed_stability', 'Compare all seeds under matched stopping policies'),
    'compare-models': ('foodyrec.analysis.model_comparison', 'Compare matched BPR/BM3 validation runs and content/popularity'),
    'tmlp-report': ('foodyrec.analysis.tmlp_report', 'Compare three-seed TMLP against existing validation baselines'),
    'districts': ('foodyrec.cli.districts', 'List the district registry and data availability'),
    'datasets': ('foodyrec.cli.datasets', 'List prepared dataset versions for a scope'),
    'compare': ('foodyrec.analysis.compare', 'Validation comparison from a spec (mean/SD/CI + paired user tests)'),
    'verify-runs': ('foodyrec.analysis.consistency', 'Check checkpoint/run.json/report consistency (--deep re-scores)'),
    'experiment': ('foodyrec.experiments.plan', 'Run or dry-run a configurable experiment plan (JSON)'),
    'lock-selection': ('foodyrec.evaluation.lock', 'Freeze model selection from validation before any test'),
    'final-test': ('foodyrec.evaluation.final_test', 'One-time test evaluation of a locked selection'),
    'posthoc-groups': ('foodyrec.evaluation.posthoc_groups', 'Exploratory per-group test analysis after a completed final test'),
    'recommend': ('foodyrec.serving.cli', 'Top-K recommendations for one user (CLI, no Streamlit)'),
    'demo': ('foodyrec.serving.launch', 'Start the Streamlit demo (requires streamlit)'),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print('Usage: python -m foodyrec <command> [options]\n')
        for name, (_, description) in COMMANDS.items():
            print(f'  {name:15s} {description}')
        print('\nExample: .\\run.cmd graph --district-id 12')
        return 0
    command = sys.argv[1]
    if command not in COMMANDS:
        print('Unknown command: ' + command, file=sys.stderr)
        return 2
    sys.argv = [f'foodyrec {command}', *sys.argv[2:]]
    runpy.run_module(COMMANDS[command][0], run_name='__main__')
    return 0


if __name__ == '__main__':
    sys.exit(main())
