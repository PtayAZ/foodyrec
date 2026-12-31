import unittest

from foodyrec.analysis.model_comparison import validate_runs, summarize


class ComparisonTests(unittest.TestCase):
    def runs(self):
        return [{'model': 'bpr', 'split': 'validation', 'dataset_manifest_sha256': 'locked',
                 'evaluated_users': 8, 'items': 10, 'test_metrics_computed': False,
                 'config': {'seed': s, 'epochs': 300, 'early_stopping_enabled': False},
                 'history': [{'epoch': 300}]} for s in [42, 43, 44]]

    def check(self, runs):
        validate_runs(runs, 'bpr', [42, 43, 44], 'locked', 8, 10, 300)

    def test_accept_matched_runs(self):
        self.check(self.runs())

    def test_reject_incomplete_or_mixed_experiments(self):
        for field, value in [('split', 'test'), ('evaluated_users', 7),
                             ('dataset_manifest_sha256', 'other')]:
            with self.subTest(field=field):
                rows = self.runs()
                rows[0][field] = value
                with self.assertRaises(ValueError):
                    self.check(rows)
        rows = self.runs()
        rows[0]['history'][-1]['epoch'] = 30
        with self.assertRaises(ValueError):
            self.check(rows)
        rows = self.runs()
        rows[0]['config']['extra_setting'] = 1
        with self.assertRaises(ValueError):
            self.check(rows)
        with self.assertRaises(ValueError):
            self.check(self.runs()[:2])

    def test_mean_and_sample_std_not_best_seed(self):
        keys = ['recall@5', 'ndcg@5', 'recall@10', 'ndcg@10', 'recall@20', 'ndcg@20']
        rows = [{'metrics': dict.fromkeys(keys, x)} for x in [.1, .2, .3]]
        stats = summarize(rows)['ndcg@10']
        self.assertAlmostEqual(stats['mean'], .2)
        self.assertAlmostEqual(stats['sample_std'], .1)
        self.assertIsNone(summarize(rows[:1])['ndcg@10']['sample_std'])


if __name__ == '__main__':
    unittest.main()
