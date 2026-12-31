"""Unit tests for scope/registry parsing, experiment identity, run selection, statistics,
crawler cleanup and the pinned-upstream compatibility patch. In-memory fixtures only."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodyrec.analysis import stats  # noqa: E402
from foodyrec.experiments.identity import experiment_identity, scope_of  # noqa: E402
from foodyrec.experiments.runs import select_runs  # noqa: E402
from foodyrec.registry import Registry  # noqa: E402
from foodyrec.scope import Scope, parse_ids  # noqa: E402


def registry_data(entries):
    import json
    defaults = json.loads((ROOT / 'config/districts.json').read_text(encoding='utf-8'))['defaults']
    return {'schema_version': 1, 'default_district_id': 12, 'defaults': defaults, 'districts': entries}


class ScopeAndRegistry(unittest.TestCase):
    def test_scope_keys_and_modes(self):
        self.assertEqual(Scope((12,)).key, '12')
        self.assertEqual(Scope((13, 12), 'multi').key, 'multi-12-13')
        self.assertEqual(Scope((12,), 'all').mode, 'single')  # 'all' with one district is a single scope
        with self.assertRaises(ValueError):
            Scope((12, 12), 'multi')
        with self.assertRaises(ValueError):
            Scope((12, 13), 'multi').district_id
        self.assertEqual(parse_ids('12, 13;693'), [12, 13, 693])
        with self.assertRaises(ValueError):
            parse_ids('12,abc')

    def test_registry_validation(self):
        with self.assertRaises(ValueError):
            Registry(registry_data([{'district_id': 12}, {'district_id': 12}]))
        with self.assertRaises(ValueError):
            Registry(registry_data([{'district_id': 12, 'status': 'finished?'}]))
        with self.assertRaises(ValueError):
            Registry(registry_data([{'district_id': -3}]))
        registry = Registry(registry_data([{'district_id': 12, 'status': 'locked'}]))
        self.assertEqual(registry.get(12).status, 'locked')
        self.assertEqual(registry.get(40).status, 'unregistered')

    def test_project_registry_keeps_quan10_layout(self):
        from foodyrec.registry import load_registry
        registry = load_registry()
        d12 = registry.get(12)
        self.assertEqual(registry.default_district_id, 12)
        self.assertEqual(d12.path('database', ROOT), ROOT / 'data/districts/12/foody.sqlite')
        self.assertEqual(d12.path('processed', ROOT), ROOT / 'data/processed/12')
        self.assertEqual(d12.path('raw_cache', ROOT), ROOT / 'data/raw_authenticated')  # legacy cache kept for resume
        self.assertEqual(registry.get(11).status, 'legacy_unavailable')


class Identity(unittest.TestCase):
    def ident(self, **change):
        config = {'model': 'bm3', 'seed': 42, 'epochs': 300, 'batch_size': 256, 'feature_manifest_sha256': 'f',
                  'dataset_manifest_sha256': 'd'} | change
        return experiment_identity(manifest={'config': {'protocol': 'static'}}, dataset_folder=Path('data/processed/12/static_x'),
                                   manifest_hash='d', model='bm3', protocol='static', config=config,
                                   feature_manifest={'images_per_item_requested': 5}, variant=change.pop('variant', 'full'))

    def test_identity_is_stable_and_sensitive(self):
        a, id_a = self.ident()
        self.assertEqual(id_a, self.ident()[1])
        self.assertNotEqual(id_a, self.ident(seed=43)[1])
        self.assertNotEqual(id_a, self.ident(epochs=200)[1])
        self.assertNotEqual(id_a, self.ident(early_stopping_enabled=False)[1])
        self.assertEqual(a['scope'], {'scope_key': '12', 'district_ids': [12]})
        self.assertEqual(a['features']['images_per_item'], 5)

    def test_legacy_scope_from_folder(self):
        self.assertEqual(scope_of({}, Path('data/processed/12/static_abc'))['district_ids'], [12])
        self.assertEqual(scope_of({'scope': {'scope_key': 'multi-12-13', 'district_ids': [12, 13]}})['district_ids'], [12, 13])


class RunSelection(unittest.TestCase):
    def row(self, seed, es=False, epochs=300, last=300, images=5, variant='full', path='a'):
        return {'model': 'bm3', 'variant': variant, 'seed': seed, 'epochs': epochs, 'early_stopping': es, 'last_epoch': last,
                'images_per_item': images, 'artifact_dir': path, 'created_at': '2026', 'metrics': {}, 'run': {'config': {'seed': seed}}}

    def test_exactly_one_run_per_seed(self):
        rows = [self.row(42), self.row(43), self.row(42, es=True, last=145), self.row(44, images=1)]
        self.assertEqual([r['seed'] for r in select_runs(rows, 'bm3', [42, 43], images_per_item=5, epochs=300, early_stopping=False)], [42, 43])
        with self.assertRaisesRegex(LookupError, 'Missing run'):
            select_runs(rows, 'bm3', [44], images_per_item=5, epochs=300, early_stopping=False)
        with self.assertRaisesRegex(LookupError, 'choosing one by score'):
            select_runs(rows + [self.row(42, path='b')], 'bm3', [42], images_per_item=5, epochs=300, early_stopping=False)
        with self.assertRaisesRegex(LookupError, 'Missing run'):  # incomplete fixed budget is not a valid fixed-budget run
            select_runs([self.row(45, last=150)], 'bm3', [45], images_per_item=5, epochs=300, early_stopping=False)


class Statistics(unittest.TestCase):
    def test_seed_summary_t_interval(self):
        s = stats.seed_summary([.1, .2, .3])
        self.assertAlmostEqual(s['mean'], .2)
        self.assertAlmostEqual(s['sample_std'], .1)
        half = 4.303 * .1 / math.sqrt(3)
        self.assertAlmostEqual(s['ci95'][0], .2 - half)
        self.assertIsNone(stats.seed_summary([.5])['ci95'])

    def test_paired_tests(self):
        a = [.1, .2, .3, .4] * 10
        same = stats.compare_paired({i: {'m': v} for i, v in enumerate(a)}, {i: {'m': v} for i, v in enumerate(a)}, 'm', 500)
        self.assertEqual(same['bootstrap']['mean_difference'], 0)
        self.assertEqual(same['permutation']['p_value'], 1.0)
        self.assertIn('No reliable difference', stats.interpret(same))
        better = stats.compare_paired({i: {'m': v + .5} for i, v in enumerate(a)}, {i: {'m': v} for i, v in enumerate(a)}, 'm', 500)
        self.assertGreater(better['bootstrap']['ci95'][0], 0)
        self.assertLess(better['permutation']['p_value'], .01)
        with self.assertRaises(ValueError):
            stats.compare_paired({0: {'m': 1}}, {1: {'m': 1}}, 'm')

    @unittest.skipUnless(importlib.util.find_spec('filelock'), 'needs filelock')
    def test_posthoc_group_rules(self):
        from foodyrec.evaluation.posthoc_groups import district_groups, history_groups
        groups, meta = history_groups({u: n for u, n in enumerate([3, 3, 4, 5, 6, 8, 9, 12, 20])})
        c1, c2 = meta['cut_points']
        self.assertEqual((c1, c2), (4, 8))  # q(1/3) = 4.67, q(2/3) = 8.33
        self.assertEqual([groups[u] for u in range(9)], ['low'] * 3 + ['mid'] * 3 + ['high'] * 3)
        same, meta = history_groups({0: 4, 1: 4, 2: 4})
        self.assertEqual(set(same.values()), {'low'})
        self.assertEqual(list(meta['bins']), ['low'])
        train = [{'user_id': 0, 'item_id': 0}, {'user_id': 0, 'item_id': 1}, {'user_id': 0, 'item_id': 2},
                 {'user_id': 1, 'item_id': 0}, {'user_id': 1, 'item_id': 1}, {'user_id': 2, 'item_id': 2}]
        districts = [[12], [13], [12, 13]]
        assigned, info = district_groups(train, [0, 1, 2], districts)
        # user 0: 12 -> 1.5, 13 -> 1.5 (tie -> smaller ID); user 1: tie -> 12; user 2: split item -> 12
        self.assertEqual(assigned, {0: 'district_12', 1: 'district_12', 2: 'district_12'})
        self.assertEqual(info['users_with_train_history_in_several_districts'], 3)
        assigned, _ = district_groups([{'user_id': 0, 'item_id': 1}], [0], districts)
        self.assertEqual(assigned, {0: 'district_13'})

    def test_per_user_metrics_from_topk(self):
        targets = {0: {3}, 1: {9}}
        rows = [{'user_id': 0, 'items': [3, 1, 2]}, {'user_id': 1, 'items': list(range(20))}]
        result = stats.per_user_metrics(rows, targets, 10)
        self.assertEqual(result[0]['recall'], 1)  # short list = complete ranking
        self.assertEqual(result[1]['recall'], 1)
        with self.assertRaises(ValueError):
            stats.per_user_metrics(rows, targets, 50)  # list of 20 may be truncated

    def test_seed_averaging_requires_same_users(self):
        with self.assertRaises(ValueError):
            stats.seed_averaged([{0: {'m': 1}}, {1: {'m': 1}}])
        self.assertEqual(stats.seed_averaged([{0: {'m': 1}}, {0: {'m': 0}}])[0]['m'], .5)

    def test_validation_topk_uses_the_locked_users_and_candidates(self):
        tables = {
            'id_maps.json': {'items': ['a', 'b', 'c']},
            'eval_users.json': {'validation': [0, 1]},
            'validation.jsonl': [{'user_id': 0, 'item_id': 1}, {'user_id': 1, 'item_id': 2}],
            'seen_history.jsonl': [{'user_id': 0, 'item_id': 0, 'observed_in': 'train'},
                                   {'user_id': 0, 'item_id': 1, 'observed_in': 'validation'}],
        }
        first = {'user_id': 0, 'items': [1, 2]}
        second = {'user_id': 1, 'items': [2, 1, 0]}
        stats.validate_validation_topk([first, second], tables, 20)
        with self.assertRaisesRegex(ValueError, 'locked validation users'):
            stats.validate_validation_topk([first, first], tables, 20)
        for items, error in [([1, 0], 'ineligible'), ([1, 1], 'repeated'), ([1], 'too short')]:
            with self.subTest(items=items), self.assertRaisesRegex(ValueError, error):
                stats.validate_validation_topk([first | {'items': items}, second], tables, 20)


class CrawlerCleanup(unittest.TestCase):
    def test_browser_closes_even_if_export_fails(self):
        from foodyrec.collection.authenticated import finish_session
        worker, context, browser = Mock(), Mock(), Mock()
        errors = finish_session(worker, context, browser, 12, export=Mock(side_effect=OSError('disk full')))
        worker.db.close.assert_called_once()
        context.close.assert_called_once()
        browser.close.assert_called_once()
        self.assertTrue(any('export' in e for e in errors))

    def test_cleanup_without_worker_or_browser(self):
        from foodyrec.collection.authenticated import finish_session
        self.assertEqual(finish_session(None, None, None, 12), [])


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('torch_geometric'), 'needs .venv-models')
class UpstreamPatch(unittest.TestCase):
    def test_ast_patch_only_touches_attribute_reads(self):
        from foodyrec.models.tmlp_adapter import dense_attribute_compat
        source = "x = m.sum(axis=1).A\n# comment .A stays\ns = 'text.A'\nA = 1\ny = z.A\n"
        patched = dense_attribute_compat(source, 'src/utils/tools.py')
        self.assertIn('m.sum(axis=1).__array__()', patched)
        self.assertIn('y = z.__array__()', patched)
        self.assertIn("# comment .A stays", patched)
        self.assertIn("'text.A'", patched)
        with self.assertRaisesRegex(ValueError, 'upstream changed'):
            dense_attribute_compat('x = y.A\n', 'src/utils/tools.py')

    def test_pinned_tools_have_two_reads(self):
        from foodyrec.models.tmlp_adapter import VENDOR, dense_attribute_compat
        patched = dense_attribute_compat((VENDOR / 'src/utils/tools.py').read_text(encoding='utf-8'), 'src/utils/tools.py')
        self.assertEqual(patched.count('.__array__()'), 2)


if __name__ == '__main__':
    unittest.main()
