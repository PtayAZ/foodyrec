from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foodyrec.evaluation.metrics import user_metrics


class Metrics(unittest.TestCase):
    def test_two_targets_hand_computed(self):
        result = user_metrics(['wrong', 'a', 'b'], {'a', 'b'}, 2)
        self.assertEqual(result['recall'], .5)
        self.assertAlmostEqual(result['ndcg'], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))

    def test_single_target_and_short_catalog(self):
        self.assertEqual(user_metrics(['a'], {'a'}, 20), {'recall': 1, 'ndcg': 1})
        self.assertEqual(user_metrics(['wrong'], {'a'}, 20), {'recall': 0, 'ndcg': 0})

    def test_invalid_ranking_rejected(self):
        with self.assertRaises(ValueError):
            user_metrics(['a', 'a'], {'a'}, 10)
        with self.assertRaises(ValueError):
            user_metrics([], set(), 10)


if __name__ == '__main__':
    unittest.main()
