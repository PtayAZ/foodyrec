"""End-to-end multi-district behaviour on a synthetic two-district workspace.

Runs the real CLI in subprocesses with FOODYREC_ROOT pointing at a temporary folder.
Covers: registry-added district, independent and combined datasets, duplicate IDs,
duplicate reviews, cross-district users, versioning on data change, isolation of
old versions, split leakage, test-label guard, pipeline resume and cold start.
Model-dependent cases live in test_multi_district_models.py.
"""
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import synthetic_workspace as ws  # noqa: E402
from foodyrec.data.prepare import digest, verify_existing  # noqa: E402
from foodyrec.registry import Registry  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def folder_checksums(folder):
    return {p.name: digest(p) for p in sorted(Path(folder).iterdir()) if p.is_file()}


class MultiDistrictWorkspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='foodyrec_multi_')
        cls.root = ws.build(cls.tmp)
        ws.cli(cls.root, 'prepare', '--district-id', 12)
        ws.cli(cls.root, 'prepare', '--district-id', 13)
        ws.cli(cls.root, 'prepare', '--district-ids', '12,13')
        cls.d12 = ws.pointer(cls.root, 'reports/districts/12')
        cls.d13 = ws.pointer(cls.root, 'reports/districts/13')
        cls.multi = ws.pointer(cls.root, 'reports/scopes/multi-12-13')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # 2. Add a district through the registry only.
    def test_new_district_is_configuration_only(self):
        data = ws.registry(districts=(12, 13, 14))
        registry = Registry(data, 'memory')
        d14 = registry.get(14, strict=True)
        self.assertTrue(d14.registered)
        self.assertEqual(d14.path('database', self.root), self.root / 'data/districts/14/foody.sqlite')
        self.assertFalse(registry.get(99).registered)
        with self.assertRaises(KeyError):
            registry.get(99, strict=True)
        clash = ws.registry(districts=(12, 13))
        clash['districts'][1]['paths'] = {'database': 'data/districts/12/foody.sqlite'}
        with self.assertRaises(ValueError):
            Registry(clash, 'memory')

    def test_registry_ids_need_not_be_contiguous(self):
        registry = Registry(ws.registry(districts=(12, 693)), 'memory')
        self.assertEqual(registry.ids(), [12, 693])

    # 3. Two districts processed independently.
    def test_independent_datasets_have_separate_storage(self):
        self.assertEqual(self.d12.parent, self.root / 'data/processed/12')
        self.assertEqual(self.d13.parent, self.root / 'data/processed/13')
        venues12 = {v['venue_id'] for v in read_jsonl(self.d12 / 'catalog.jsonl')}
        venues13 = {v['venue_id'] for v in read_jsonl(self.d13 / 'catalog.jsonl')}
        self.assertEqual(venues12 & venues13, {'9999'})  # only the border venue is shared
        self.assertTrue((self.root / 'data/snapshots/12').is_dir())
        self.assertTrue((self.root / 'data/snapshots/13').is_dir())

    # 4-6. Combined dataset with identity resolution.
    def test_combined_dataset_manifest_and_identity(self):
        manifest = json.loads((self.multi / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(self.multi.parent, self.root / 'data/processed/multi-12-13')
        self.assertEqual(manifest['scope']['district_ids'], [12, 13])
        self.assertEqual(manifest['config']['version'], 'prepare-multi-1')
        self.assertEqual([s['district_id'] for s in manifest['sources']], [12, 13])
        identity = json.loads((self.multi / 'identity_report.json').read_text(encoding='utf-8'))
        self.assertEqual(identity['venue_duplicates'], 1)
        self.assertEqual(identity['venue_conflicts'][0]['venue_id'], '9999')
        self.assertIn('description', identity['venue_conflicts'][0]['fields'])
        self.assertEqual(identity['review_duplicates_identical'], 1)
        self.assertTrue(identity['cross_district_user_merge'])
        self.assertGreater(identity['users_in_multiple_districts'], 0)
        catalog = read_jsonl(self.multi / 'catalog.jsonl')
        ids = [v['venue_id'] for v in catalog]
        self.assertEqual(len(ids), len(set(ids)))
        border = next(v for v in catalog if v['venue_id'] == '9999')
        self.assertEqual(border['district_ids'], [12, 13])
        reviews = read_jsonl(self.multi / 'clean_pairs.jsonl')
        self.assertEqual(len({(p['user_id_hash'], p['venue_id']) for p in reviews}), len(reviews))
        items = json.loads((self.multi / 'id_maps.json').read_text(encoding='utf-8'))['items']
        districts = json.loads((self.multi / 'item_districts.json').read_text(encoding='utf-8'))['item_district_ids']
        self.assertEqual(len(items), len(districts))

    def test_users_are_not_merged_without_policy(self):
        ws.cli(self.root, 'prepare', '--district-ids', '12,13', '--no-user-merge')
        separate = ws.pointer(self.root, 'reports/scopes/multi-12-13')
        self.assertNotEqual(separate, self.multi)
        users = json.loads((separate / 'id_maps.json').read_text(encoding='utf-8'))['users']
        self.assertTrue(all(u.startswith(('d12:', 'd13:')) for u in users))
        ws.cli(self.root, 'prepare', '--district-ids', '12,13')  # restore latest pointer for other tests
        self.assertEqual(ws.pointer(self.root, 'reports/scopes/multi-12-13'), self.multi)

    def test_all_districts_mode_uses_usable_registry_entries(self):
        result = ws.cli(self.root, 'prepare', '--all-districts')
        self.assertIn('Reused verified dataset', result.stdout)
        self.assertIn('multi-12-13', result.stdout)

    # 11 + 15. Split leakage and test-label guard.
    def test_split_is_pair_disjoint_and_features_are_train_only(self):
        for folder in (self.d12, self.d13, self.multi):
            splits = {s: {(r['user_id'], r['item_id']) for r in read_jsonl(folder / f'{s}.jsonl')} for s in ('train', 'validation', 'test')}
            self.assertFalse(splits['train'] & splits['validation'])
            self.assertFalse(splits['train'] & splits['test'])
            self.assertFalse(splits['validation'] & splits['test'])
            seen = {(r['user_id'], r['item_id']) for r in read_jsonl(folder / 'seen_history.jsonl')}
            self.assertFalse(seen & splits['test'])
            pairs = {(p['user_id_hash'], p['venue_id']): p['split'] for p in read_jsonl(folder / 'clean_pairs.jsonl')}
            for r in read_jsonl(folder / 'feature_reviews_train.jsonl'):
                self.assertEqual(pairs[(r['user_id_hash'], r['venue_id'])], 'train')

    def test_test_labels_are_guarded(self):
        from foodyrec.data.locked import TestAccessDenied, load_locked
        with self.assertRaises(TestAccessDenied):
            load_locked(12, 'static', ['train.jsonl', 'test.jsonl'], self.multi)
        _, _, _, tables = load_locked(12, 'static', ['test.jsonl'], self.multi, allow_test=True)
        self.assertTrue(tables['test.jsonl'])

    # 12. Pipeline resume: second run skips unchanged stages and reuses outputs.
    def test_pipeline_runs_and_resumes(self):
        first = ws.cli(self.root, 'pipeline', '--district-ids', '12,13', '--through', 'graph')
        self.assertIn('PIPELINE COMPLETE', first.stdout)
        second = ws.cli(self.root, 'pipeline', '--district-ids', '12,13', '--through', 'graph')
        self.assertIn('SKIP: outputs newer than database', second.stdout)
        self.assertIn('Reused verified dataset', second.stdout)
        logs = sorted((self.root / 'reports/scopes/multi-12-13/pipeline_runs').glob('*.json'))
        self.assertGreaterEqual(len(logs), 1)
        dry = ws.cli(self.root, 'pipeline', '--district-id', 12, '--through', 'compare', '--dry-run')
        self.assertIn('Dry run only', dry.stdout)
        self.assertNotIn('final-test --confirm', dry.stdout.split('Dry run')[0])

    # 14. Cold start and district filter at inference time.
    def test_cold_start_and_district_filter(self):
        cold = json.loads(ws.cli(self.root, 'recommend', '--district-ids', '12,13', '--k', 5, '--filter-districts', 13).stdout)
        self.assertEqual(cold['mode'], 'cold_start_popularity')
        self.assertTrue(all(13 in item['districts'] for item in cold['items']))
        self.assertIn('không phải xác suất', cold['score_meaning'])
        warm = json.loads(ws.cli(self.root, 'recommend', '--district-ids', '12,13', '--user', 0, '--model', 'graph', '--k', 5).stdout)
        self.assertEqual(warm['mode'], 'personalized')
        history = {(r['item_id']) for r in read_jsonl(self.multi / 'seen_history.jsonl') if r['user_id'] == 0}
        self.assertFalse(history & {i['item_id'] for i in warm['items']})
        unknown = json.loads(ws.cli(self.root, 'recommend', '--district-ids', '12,13', '--user', 10 ** 6).stdout)
        self.assertEqual(unknown['mode'], 'cold_start_popularity')

    def test_status_and_districts_commands(self):
        status = ws.cli(self.root, 'status', '--district-id', 13, '--no-write')
        self.assertIn('"district_id": 13', status.stdout)
        listing = ws.cli(self.root, 'districts')
        self.assertIn('Usable for --all-districts', listing.stdout)
        missing = ws.cli(self.root, 'status', '--district-id', 99, check=False)
        self.assertNotEqual(missing.returncode, 0)


class DatasetVersioning(unittest.TestCase):
    """7-8: changed data -> new version; old versions and other districts untouched."""

    def test_new_data_creates_new_version_and_keeps_old(self):
        with tempfile.TemporaryDirectory(prefix='foodyrec_version_') as tmp:
            root = ws.build(tmp)
            ws.cli(root, 'prepare', '--district-id', 12)
            ws.cli(root, 'prepare', '--district-id', 13)
            old13 = ws.pointer(root, 'reports/districts/13')
            d12 = ws.pointer(root, 'reports/districts/12')
            before12, before13 = folder_checksums(d12), folder_checksums(old13)
            snapshots = len(list((root / 'data/snapshots/13').glob('*.sqlite')))
            again = ws.cli(root, 'prepare', '--district-id', 13)
            self.assertIn('Reused verified dataset', again.stdout)
            self.assertEqual(len(list((root / 'data/snapshots/13').glob('*.sqlite'))), snapshots)  # no redundant snapshot
            db = sqlite3.connect(root / 'data/districts/13/foody.sqlite')
            db.execute("INSERT INTO reviews VALUES ('late-review', ?, '13000', 9.0, 'mới', '2025-02-01T10:00:00+07:00', 'u', '2026-11-02T00:00:00+00:00')",
                       (ws.USERS[7],))
            db.commit(); db.close()
            ws.cli(root, 'prepare', '--district-id', 13)
            new13 = ws.pointer(root, 'reports/districts/13')
            self.assertNotEqual(new13, old13)
            self.assertEqual(folder_checksums(old13), before13)
            verify_existing(old13)
            self.assertEqual(folder_checksums(d12), before12)
            versions = read_jsonl(root / 'reports/districts/13/dataset_versions.jsonl')
            self.assertEqual([v['dataset'].split('/')[-1] for v in versions], [old13.name, new13.name])
            listing = ws.cli(root, 'datasets', '--district-id', 13, '--verify')
            self.assertEqual(listing.stdout.count(' OK'), 2)


class FeatureCompatibility(unittest.TestCase):
    """9: feature caches are reused only for the same dataset and settings."""

    def test_cache_settings_must_match(self):
        from types import SimpleNamespace
        from foodyrec.data.features import check_cache_compatible, feature_config
        wanted = feature_config(SimpleNamespace(text_prefix='query: ', images_per_item=5, missing_images='fail'))
        legacy = {k: v for k, v in wanted.items() if k not in ('max_text_tokens', 'missing_image_policy')}
        check_cache_compatible(legacy, wanted)  # historical manifests use the documented defaults
        with self.assertRaisesRegex(ValueError, 'text_prefix'):
            check_cache_compatible(legacy | {'text_prefix': 'passage: '}, wanted)
        with self.assertRaisesRegex(ValueError, 'images_per_item'):
            check_cache_compatible(legacy | {'images_per_item_requested': 1}, wanted)


if __name__ == '__main__':
    unittest.main()
