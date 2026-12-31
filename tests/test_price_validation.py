"""Bad source metadata must not break a crawl or become an invented price."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import sqlite3
import sys
import unittest
from unittest.mock import Mock
from argparse import Namespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from foodyrec.collection.foody import Crawler, embedded, price_range
from fixture_paths import fixture


class PriceValidation(unittest.TestCase):
    def test_price_edge_cases(self):
        cases = [(25000, 55000, (25000, 55000, 'valid')),
                 (55000, 25000, (None, None, 'invalid_order')),
                 (-1, 55000, (None, None, 'invalid_value')),
                 ('NaN', 55000, (None, None, 'invalid_value')),
                 ('Infinity', 55000, (None, None, 'invalid_value')),
                 (10**30, 55000, (None, None, 'invalid_value')),
                 ('25000.00', 55000, (25000, 55000, 'valid')),
                 ('unknown', 55000, (None, None, 'invalid_value')),
                 (None, 55000, (None, 55000, 'partial')),
                 (None, None, (None, None, 'missing'))]
        for low, high, expected in cases:
            with self.subTest(low=low, high=high):
                self.assertEqual(price_range(low, high), expected)

    def test_reversed_price_keeps_real_venue_and_reviews(self):
        text = fixture('foody_venue_page.html').read_text(encoding='utf-8-sig')
        venue = deepcopy(embedded(text, 'initData'))
        reviews = embedded(text, 'initDataReviews')
        # Mutated metadata is confined to an in-memory regression test, never research data.
        venue['PriceMin'], venue['PriceMax'] = 55000, 25000
        response = 'var initData=' + json.dumps(venue) + '; var initDataReviews=' + json.dumps(reviews) + ';'
        worker = object.__new__(Crawler)
        worker.args = Namespace(district_id=venue['DistrictID'])  # explicit: no hidden default district
        worker.db = sqlite3.connect(':memory:')
        worker.db.executescript((ROOT / 'schema.sql').read_text(encoding='utf-8'))
        worker.db.execute('CREATE TABLE review_details(review_id TEXT PRIMARY KEY,title TEXT,expected_images INTEGER)')
        worker.db.execute('CREATE TABLE venue_crawl(venue_id TEXT PRIMARY KEY,expected_reviews INTEGER,fetched_reviews INTEGER,review_status TEXT,is_active INTEGER,restaurant_status INTEGER)')
        worker.key = b'test-only-key'
        worker.fetch = Mock(return_value=response.encode())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(worker.venue('https://www.foody.vn/ho-chi-minh/synthetic-cafe'), 'complete')
        self.assertEqual(worker.db.execute('SELECT price_min_vnd,price_max_vnd FROM venues').fetchone(), (None, None))
        self.assertEqual(worker.db.execute('SELECT raw_min_json,raw_max_json,status FROM venue_price_observations').fetchone(), ('55000', '25000', 'invalid_order'))
        self.assertEqual(worker.db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0], len(reviews['Items']))
        self.assertFalse(worker.db.execute('PRAGMA foreign_key_check').fetchall())
        worker.db.close()


if __name__ == '__main__':
    unittest.main()
