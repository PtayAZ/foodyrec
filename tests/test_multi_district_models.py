"""Model pipeline on a synthetic combined dataset (needs the .venv-models environment).

Covers: BPR/BM3/TMLP training on a multi-district dataset without district-specific
code, TMLP ablation variants, no-overwrite and rerun policy, checkpoint re-scoring,
wrong-feature rejection, missing-modality handling, the model-selection lock and the
one-time final test (validation and test never mixed).
Features are synthetic random vectors with a valid manifest, not encoder output.
"""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import synthetic_workspace as ws  # noqa: E402

HAS_MODELS = all(importlib.util.find_spec(m) for m in ('torch', 'torch_geometric', 'scipy'))
FIXED = ['--epochs', '5', '--disable-early-stopping', '--threads', '2', '--batch-size', '64']


@unittest.skipUnless(HAS_MODELS, 'Run with .venv-models for model tests')
class MultiDistrictModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='foodyrec_models_')
        cls.root = ws.build(cls.tmp)
        ws.cli(cls.root, 'prepare', '--district-id', 12)
        ws.cli(cls.root, 'prepare', '--district-ids', '12,13')
        cls.multi = ws.pointer(cls.root, 'reports/scopes/multi-12-13')
        cls.d12 = ws.pointer(cls.root, 'reports/districts/12')
        cls.features = ws.write_features(cls.root, cls.multi, 5)
        ws.write_features(cls.root, cls.d12, 5, seed=1)
        cls.scope = ['--district-ids', '12,13']
        for model in ('bpr', 'bm3', 'tmlp'):
            ws.cli(cls.root, 'train', '--model', model, *cls.scope, '--images-per-item', 5, '--seed', 42, *FIXED)
        ws.cli(cls.root, 'train', '--model', 'embedding', *cls.scope, '--images-per-item', 5)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def runs(self):
        return [json.loads(p.read_text(encoding='utf-8')) for p in sorted((self.root / 'artifacts').glob('trained_*/run.json'))]

    # Training pipeline is district-agnostic and records full experiment identity.
    def test_runs_record_identity_and_scope(self):
        runs = [r for r in self.runs() if r['dataset'].startswith('data/processed/multi-12-13')]
        self.assertEqual({r['model'] for r in runs} >= {'bpr', 'bm3', 'tmlp', 'embedding'}, True)
        for r in runs:
            ident = r['experiment']['identity']
            self.assertEqual(ident['scope']['district_ids'], [12, 13])
            self.assertFalse(r['test_metrics_computed'])
            self.assertIn('torch', r['experiment']['dependencies'])
            self.assertTrue(Path(self.root / r['artifact']).name.startswith(f"trained_{r['model']}_multi-12-13_"))
        reports = list((self.root / 'reports/scopes/multi-12-13/runs').glob('*.json'))
        self.assertGreaterEqual(len(reports), 4)

    # 10. Checkpoints and reports are never overwritten.
    def test_identical_run_is_not_retrained_or_overwritten(self):
        artifact = next(self.root / r['artifact'] for r in self.runs() if r['model'] == 'bpr' and 'multi' in r['artifact'])
        before = (artifact / 'model.pt').read_bytes()
        again = ws.cli(self.root, 'train', '--model', 'bpr', *self.scope, '--seed', 42, *FIXED)
        self.assertIn('already_completed', again.stdout)
        self.assertEqual((artifact / 'model.pt').read_bytes(), before)
        forced = ws.cli(self.root, 'train', '--model', 'bpr', *self.scope, '--seed', 42, *FIXED, '--force-new-run')
        self.assertIn('_rerun2', forced.stdout)
        self.assertEqual((artifact / 'model.pt').read_bytes(), before)

    def test_incomplete_attempt_is_kept_aside(self):
        from foodyrec.models.train import claim_artifact
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'trained_x'
            folder.mkdir()
            (folder / 'model.pt.tmp').write_bytes(b'partial')
            claimed = claim_artifact(folder, False)
            self.assertEqual(claimed, folder)
            self.assertEqual(len(list(Path(tmp).glob('trained_x_incomplete_*'))), 1)

    # Every checkpoint reproduces its validation metrics when rebuilt.
    def test_deep_verification_reproduces_all_checkpoints(self):
        result = ws.cli(self.root, 'verify-runs', *self.scope, '--deep')
        self.assertIn('không nhất quán: 0', result.stdout)
        self.assertNotIn('| error |', result.stdout)

    # TMLP ablation variants run through the same code path.
    def test_tmlp_variants_train(self):
        for variant in ('text_only', 'image_only', 'no_tps', 'no_topology_loss'):
            out = ws.cli(self.root, 'train', '--model', 'tmlp', '--variant', variant, *self.scope, '--images-per-item', 5,
                         '--seed', 42, *FIXED)
            self.assertIn(f'tmlp[{variant}]', out.stdout)
        runs = [r for r in self.runs() if r['model'] == 'tmlp' and 'multi' in r['artifact']]
        variants = {r['experiment']['identity']['variant'] for r in runs}
        self.assertEqual(variants, {'full', 'text_only', 'image_only', 'no_tps', 'no_topology_loss'})
        text_only = next(r for r in runs if r['experiment']['identity']['variant'] == 'text_only')
        self.assertNotIn('image_projection', text_only['gradient_check'])
        self.assertEqual(text_only['topology']['image_weight'], 0.0)
        no_tps = next(r for r in runs if r['experiment']['identity']['variant'] == 'no_tps')
        self.assertFalse(no_tps['topology']['pruned'])
        no_loss = next(r for r in runs if r['experiment']['identity']['variant'] == 'no_topology_loss')
        self.assertEqual(no_loss['config']['tmlp_config']['alpha1'], 0.0)
        self.assertFalse(any((self.features / n).exists() for n in ('mm_adj_freedomdsp_10_1.pt',)))

    # 9. Features of another dataset version are rejected.
    def test_features_from_other_dataset_are_rejected(self):
        other = ws.write_features(self.root, self.d12, 5, seed=3)
        result = ws.cli(self.root, 'train', '--model', 'bm3', *self.scope, '--features', other, '--seed', 7, *FIXED, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('different split/item order', result.stderr)

    # 13. Missing image modality: masked, never imputed; full-modality models refuse.
    def test_missing_modality_handling(self):
        with tempfile.TemporaryDirectory(prefix='foodyrec_mask_') as tmp:
            root = ws.build(tmp)
            ws.cli(root, 'prepare', '--district-id', 13)
            dataset = ws.pointer(root, 'reports/districts/13')
            ws.write_features(root, dataset, 5, missing=(0, 3))
            emb = ws.cli(root, 'train', '--model', 'embedding', '--district-id', 13, '--images-per-item', 5)
            run = json.loads(next((root / 'artifacts').glob('trained_embedding_*/run.json')).read_text(encoding='utf-8'))
            self.assertIn('missing_image_handling', run['config'])
            self.assertIn('already' not in emb.stdout and 'ndcg@10', emb.stdout)
            bm3 = ws.cli(root, 'train', '--model', 'bm3', '--district-id', 13, '--images-per-item', 5, *FIXED, check=False)
            self.assertNotEqual(bm3.returncode, 0)
            self.assertIn('no valid image', bm3.stderr)
            # Opt-in: zero image vectors for exactly the missing items, kept zero, full catalog scored.
            bpr_flag = ws.cli(root, 'train', '--model', 'bpr', '--district-id', 13, '--allow-missing-bm3-images', *FIXED, check=False)
            self.assertNotEqual(bpr_flag.returncode, 0)
            ws.cli(root, 'train', '--model', 'bm3', '--district-id', 13, '--images-per-item', 5, '--allow-missing-bm3-images', *FIXED)
            folder = next((root / 'artifacts').glob('trained_bm3_*'))
            run = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
            self.assertIn('missing_image_handling', run['config'])
            self.assertEqual(run['config']['bm3_config']['missing_image_items'], 2)
            n_items = len(json.loads((dataset / 'id_maps.json').read_text(encoding='utf-8'))['items'])
            self.assertEqual(run['items'], n_items)
            import numpy as np
            import torch
            state = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)['state_dict']
            image = state['image_embedding.weight']
            self.assertEqual(image.shape[0], n_items)
            self.assertTrue(bool((image[[0, 3]] == 0).all()))
            features = np.load(next((root / 'artifacts').glob('features_*_i5')) / 'image.npy')
            self.assertFalse(np.allclose(image.numpy()[1], features[1]))  # items with an image still train upstream-style
            deep = ws.cli(root, 'verify-runs', '--district-id', 13, '--deep')
            self.assertIn('reproduced', deep.stdout)
            report = json.loads(next((root / 'reports/districts/13/consistency').glob('RUN_CONSISTENCY_*.json')).read_text(encoding='utf-8'))
            self.assertEqual({r['model']: r['deep'] for r in report['runs']}.get('bm3'), 'reproduced')

    # 15 + 4.2. Selection lock, one-time final test, no re-evaluation.
    def test_lock_and_final_test_once(self):
        from filelock import FileLock

        # Make sure a deliberate identical rerun exists, then pin the original run explicitly.
        ws.cli(self.root, 'train', '--model', 'bpr', *self.scope, '--seed', 42, *FIXED, '--force-new-run')
        bpr = sorted(r['artifact'] for r in self.runs() if r['model'] == 'bpr' and 'multi' in r['artifact'])
        ambiguous = {'name': 'ambiguous', 'entries': [{'label': 'BPR', 'model': 'bpr', 'seeds': [42], 'epochs': 5, 'early_stopping': False}]}
        (self.root / 'spec_ambiguous.json').write_text(json.dumps(ambiguous), encoding='utf-8')
        refused_lock = ws.cli(self.root, 'lock-selection', *self.scope, '--spec', self.root / 'spec_ambiguous.json', check=False)
        self.assertIn('instead of choosing one by score', refused_lock.stderr)
        spec = {'name': 'synthetic_final', 'protocol': 'static',
                'entries': [{'label': 'Popularity', 'kind': 'popularity'},
                            {'label': 'BPR', 'model': 'bpr', 'seeds': [42], 'artifacts': [bpr[0]]},
                            {'label': 'BM3', 'model': 'bm3', 'images_per_item': 5, 'seeds': [42], 'epochs': 5, 'early_stopping': False}],
                'paired_tests': [['BM3', 'BPR']], 'paired_metrics': ['ndcg@10']}
        spec_path = self.root / 'spec_final.json'
        spec_path.write_text(json.dumps(spec), encoding='utf-8')
        refused = ws.cli(self.root, 'final-test', *self.scope, '--lock', spec_path, check=False)
        self.assertNotEqual(refused.returncode, 0)  # --confirm-final missing
        ws.cli(self.root, 'lock-selection', *self.scope, '--spec', spec_path)
        lock = next((self.root / 'reports/scopes/multi-12-13/locks').glob('synthetic_final_*.json'))
        tampered = self.root / 'tampered.json'
        data = json.loads(lock.read_text(encoding='utf-8'))
        data['entries'][1]['runs'][0]['seed'] = 99
        tampered.write_text(json.dumps(data), encoding='utf-8')
        bad = ws.cli(self.root, 'final-test', *self.scope, '--lock', tampered, '--confirm-final', check=False)
        self.assertIn('edited after locking', bad.stderr)
        wrong_scope = ws.cli(self.root, 'final-test', '--district-id', 12, '--lock', lock, '--confirm-final', check=False)
        self.assertIn('scope does not match', wrong_scope.stderr)
        out = lock.parent.parent / 'final_test'
        out.mkdir()
        with FileLock(out / '.evaluation.lock'):
            busy = ws.cli(self.root, 'final-test', '--lock', lock, '--confirm-final', check=False)
            self.assertIn('evaluation is in progress', busy.stderr)
        self.assertFalse((out / 'LEDGER.jsonl').exists())
        # A later prepare can advance the pointer while the lock still names the original split.
        pointer = out.parent / 'prepared_static.json'
        original = pointer.read_bytes()
        try:
            pointer.write_text(json.dumps({'dataset': 'data/processed/new_version'}), encoding='utf-8')
            first = ws.cli(self.root, 'final-test', '--lock', lock, '--confirm-final')
        finally:
            pointer.write_bytes(original)
        self.assertIn('Final test', first.stdout)
        result = json.loads(next((self.root / 'reports/scopes/multi-12-13/final_test').glob('synthetic_final_*.json')).read_text(encoding='utf-8'))
        self.assertTrue(result['test_metrics_computed'])
        self.assertEqual(result['split'], 'test')
        second = ws.cli(self.root, 'final-test', *self.scope, '--lock', lock, '--confirm-final', check=False)
        self.assertNotEqual(second.returncode, 0)
        self.assertIn('already has a final-test record', second.stderr)
        ledger = (self.root / 'reports/scopes/multi-12-13/final_test/LEDGER.jsonl').read_text(encoding='utf-8')
        self.assertEqual(ledger.count('"completed"'), 1)
        self.check_posthoc_groups(lock)

    def check_posthoc_groups(self, lock):
        """Post-hoc groups: plan first (train only), exact reconciliation, final test untouched, once only."""
        final_dir = self.root / 'reports/scopes/multi-12-13/final_test'
        final_files = {p.name: p.read_bytes() for p in final_dir.iterdir() if p.is_file() and not p.name.startswith('.')}
        out = self.root / 'reports/scopes/multi-12-13/posthoc_groups'
        early = ws.cli(self.root, 'posthoc-groups', '--lock', lock, '--confirm-posthoc', check=False)
        self.assertIn('freeze the group plan first', early.stderr)
        ws.cli(self.root, 'posthoc-groups', '--lock', lock, '--plan')
        plan_path = next(out.glob('*_plan.json'))
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        self.assertFalse(plan['test_labels_read'])
        self.assertGreaterEqual(len(plan['group_sizes']['district']), 2)
        again = ws.cli(self.root, 'posthoc-groups', '--lock', lock, '--plan')
        self.assertIn('already frozen', again.stdout)
        # An edited plan is refused before any test label is read.
        original_plan = plan_path.read_bytes()
        edited = dict(plan, users=[dict(u, history_group='high') for u in plan['users']])
        plan_path.write_text(json.dumps(edited), encoding='utf-8')
        refused = ws.cli(self.root, 'posthoc-groups', '--lock', lock, '--confirm-posthoc', check=False)
        self.assertIn('edited after it was frozen', refused.stderr)
        plan_path.write_bytes(original_plan)
        # A stored final-test metric that cannot be reproduced aborts without group output.
        result_path = next(final_dir.glob('synthetic_final_*.json'))
        doctored = json.loads(final_files[result_path.name])
        doctored['results'][1]['runs'][0]['test_metrics']['ndcg@10'] += 1e-6
        result_path.write_text(json.dumps(doctored), encoding='utf-8')
        mismatch = ws.cli(self.root, 'posthoc-groups', '--lock', lock, '--confirm-posthoc', check=False)
        self.assertIn('differ from the stored final test', mismatch.stderr)
        self.assertFalse(list(out.glob('*_groups.json')))
        result_path.write_bytes(final_files[result_path.name])
        ws.cli(self.root, 'posthoc-groups', '--lock', lock, '--confirm-posthoc')
        groups = json.loads(next(out.glob('*_groups.json')).read_text(encoding='utf-8'))
        self.assertTrue(groups['not_for_model_selection'])
        self.assertLessEqual(groups['reconciliation']['max_abs_diff'], 1e-12)
        sizes = [g['users'] for g in groups['groupings']['history']['groups']]
        self.assertEqual(sum(sizes), groups['test_users'])
        self.assertEqual(sum(g['users'] for g in groups['groupings']['district']['groups']), groups['test_users'])
        rows = [json.loads(line) for line in next(out.glob('*_per_user.jsonl')).read_text(encoding='utf-8').splitlines()]
        runs = sum(len(e['runs']) or 1 for e in json.loads(lock.read_text(encoding='utf-8'))['entries'])
        self.assertEqual(len(rows), runs * groups['test_users'])
        # Per-user rows average back to the stored final-test metrics.
        stored = json.loads(final_files[result_path.name])
        bm3 = next(r for r in stored['results'] if r['label'] == 'BM3')['runs'][0]
        values = [r['ndcg@10'] for r in rows if r['label'] == 'BM3']
        self.assertAlmostEqual(sum(values) / len(values), bm3['test_metrics']['ndcg@10'], places=12)
        self.assertEqual({p.name: p.read_bytes() for p in final_dir.iterdir() if p.is_file() and not p.name.startswith('.')},
                         final_files)
        second = ws.cli(self.root, 'posthoc-groups', '--lock', lock, '--confirm-posthoc', check=False)
        self.assertIn('already completed', second.stderr)

    def test_validation_comparison_report_is_idempotent(self):
        spec = {'name': 'synthetic_val', 'protocol': 'static',
                'entries': [{'label': 'Popularity', 'kind': 'popularity'}, {'label': 'Graph', 'kind': 'graph'},
                            {'label': 'BM3', 'model': 'bm3', 'images_per_item': 5, 'seeds': [42], 'epochs': 5, 'early_stopping': False},
                            {'label': 'TMLP', 'model': 'tmlp', 'images_per_item': 5, 'seeds': [42], 'epochs': 5, 'early_stopping': False}],
                'paired_tests': [['TMLP', 'BM3']]}
        path = self.root / 'spec_val.json'
        path.write_text(json.dumps(spec), encoding='utf-8')
        ws.cli(self.root, 'compare', *self.scope, '--spec', path, '--resamples', 200)
        again = ws.cli(self.root, 'compare', *self.scope, '--spec', path, '--resamples', 200)
        self.assertIn('existing report kept', again.stdout)
        self.assertEqual(len(list((self.root / 'reports/scopes/multi-12-13/comparisons').glob('synthetic_val_*.json'))), 1)

    @unittest.skipUnless(importlib.util.find_spec('streamlit'), 'needs streamlit (requirements/demo.txt)')
    def test_streamlit_demo_flows(self):
        """Known user with a trained model, then a new visitor with liked venues (graph from the liked venues)."""
        import os
        import subprocess
        script = (
            'import sys\n'
            'from streamlit.testing.v1 import AppTest\n'
            'at = AppTest.from_file(sys.argv[1], default_timeout=300); at.run()\n'
            'def show(tag):\n'
            '    errs = [e.value for e in at.exception] + [e.value for e in at.error]\n'
            '    n = sum(str(h.proto.body).count(\'class="foody-venue"\') for h in at.get("html"))\n'
            '    print(tag, n, errs)\n'
            'show("default")\n'
            'print("labels", [w.label for w in [*at.sidebar.selectbox, *at.sidebar.radio]])\n'
            'opts = at.sidebar.selectbox[0].options\n'
            'at.sidebar.selectbox[0].select_index(next(i for i, o in enumerate(opts) if o.startswith("TMLP"))); at.run()\n'
            'show("tmlp")\n'
            'at.sidebar.radio[0].set_value("Khách mới"); at.run(); show("new")\n'
            'at.multiselect[0].set_value([0, 1]); at.run(); show("liked")\n'
            'print([m.value for m in at.markdown if "Xếp hạng theo" in m.value])\n')
        env = dict(os.environ, FOODYREC_ROOT=str(self.root), PYTHONIOENCODING='utf-8')
        env.pop('FOODYREC_REGISTRY', None)
        out = subprocess.run([sys.executable, '-X', 'utf8', '-c', script, str(ROOT / 'app' / 'streamlit_app.py')],
                             cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        lines = {line.split(' ', 1)[0]: line for line in out.stdout.splitlines()}
        for tag in ('default', 'tmlp', 'new', 'liked'):
            self.assertIn(tag, lines, out.stdout)
            self.assertTrue(lines[tag].endswith(' []'), lines[tag])  # no exception or error box
            self.assertGreater(int(lines[tag].split()[1]), 0, lines[tag])
        self.assertIn('Người cùng đánh giá quán bạn thích', out.stdout)
        self.assertNotIn('Phạm vi dữ liệu', lines['labels'])  # the demo shows one dataset

    def test_trained_model_recommendations(self):
        tmlp = next(r['artifact'] for r in self.runs() if r['model'] == 'tmlp' and 'multi' in r['artifact']
                    and r['experiment']['identity']['variant'] == 'full')
        out = json.loads(ws.cli(self.root, 'recommend', *self.scope, '--user', 1, '--model', tmlp, '--k', 5,
                                '--filter-districts', 12).stdout)
        self.assertEqual(out['mode'], 'personalized')
        self.assertTrue(all(12 in i['districts'] for i in out['items']))


if __name__ == '__main__':
    unittest.main()
