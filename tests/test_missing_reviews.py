"""Regression checks using real captured zero-review and reviewed venue pages."""
import hashlib
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from foodyrec.collection.foody import Crawler, embedded
from fixture_paths import fixture


class MissingReviews(unittest.TestCase):
    def test_actual_zero_review_page_needs_no_api(self):
        url = 'https://www.foody.vn/ho-chi-minh/synthetic-bakery'
        path = ROOT / 'data/raw_authenticated' / (hashlib.sha256(url.encode()).hexdigest() + '.body')
        if not path.exists():
            path = fixture('foody_zero_review_page.html')  # synthetic page with the same structure
        text = path.read_text(encoding='utf-8-sig')
        data = embedded(text, 'initData')
        self.assertEqual(data['TotalReview'], 0)
        worker = object.__new__(Crawler)
        worker.json_fetch = Mock(side_effect=AssertionError('Do not request reviews for confirmed zero count'))
        payload = worker.initial_reviews(text, data)
        self.assertEqual(payload['Items'], [])
        self.assertEqual(payload['Total'], 0)
        worker.json_fetch.assert_not_called()

    def test_missing_widget_with_positive_count_uses_review_api(self):
        path = fixture('foody_venue_page.html')
        text = path.read_text(encoding='utf-8-sig')
        data = embedded(text, 'initData')
        payload = embedded(text, 'initDataReviews')
        worker = object.__new__(Crawler)
        worker.json_fetch = Mock(return_value=payload)
        self.assertEqual(worker.initial_reviews(text.replace('initDataReviews', 'removedWidget'), data), payload)
        self.assertIn('/__get/Review/ResLoadMore?', worker.json_fetch.call_args.args[0])

    def test_malformed_widget_is_not_silently_empty(self):
        worker = object.__new__(Crawler)
        worker.json_fetch = Mock()
        with self.assertRaises(ValueError):
            worker.initial_reviews('var initDataReviews = undefined;', {'TotalReview': 0})
        worker.json_fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
