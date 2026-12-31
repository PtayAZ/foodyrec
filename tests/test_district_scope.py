"""District selection must control URLs, filtering and independent checkpoints."""
from argparse import Namespace
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from foodyrec.collection.foody import Crawler, district_paths, listing_items
from foodyrec.registry import load_registry
from fixture_paths import fixture


class DistrictScope(unittest.TestCase):
    def test_listing_keeps_nested_branch_ids(self):
        actual = list(listing_items([{'Id': 1, 'SubItems': [{'Id': 2, 'SubItems': [{'Id': 3}]}]}]))
        self.assertEqual([r['Id'] for r in actual], [1, 2, 3])

    def test_default_and_selected_listing(self):
        worker = object.__new__(Crawler)
        worker.args = Namespace()
        # No district argument: the registry default (config/districts.json), Quận 10 = 12.
        self.assertEqual(parse_qs(urlparse(worker.listing_url(1)).query)['dtids'], [str(load_registry().default_district_id)])
        self.assertEqual(load_registry().default_district_id, 12)
        worker.args.district_id = 15
        self.assertEqual(parse_qs(urlparse(worker.listing_url(1)).query)['dtids'], ['15'])

    def test_other_district_venue_is_rejected(self):
        page = fixture('foody_venue_page.html')
        worker = object.__new__(Crawler)
        worker.args = Namespace(district_id=15)
        worker.fetch = Mock(return_value=page.read_bytes())
        self.assertEqual(worker.venue('https://www.foody.vn/ho-chi-minh/synthetic-cafe'), 'outside_district')

    def test_independent_progress_preserves_shared_user_hash_key(self):
        schema = (ROOT / 'schema.sql').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'schema.sql').write_text(schema, encoding='utf-8')
            with patch('foodyrec.collection.foody.ROOT', root):
                first = Crawler(Namespace(district_id=11))
                second = Crawler(Namespace(district_id=15))
                try:
                    first.db.execute("INSERT INTO discovery VALUES (1,12,100,'nonempty')")
                    first.db.commit()
                    self.assertEqual(second.db.execute('SELECT COUNT(*) FROM discovery').fetchone()[0], 0)
                    self.assertEqual(first.key, second.key)
                    self.assertEqual(first.db_path, root / 'data/foody.sqlite')
                    self.assertEqual(second.db_path, root / 'data/districts/15/foody.sqlite')
                    self.assertNotEqual(district_paths(11)[2], district_paths(15)[2])
                finally:
                    first.db.close()
                    second.db.close()


if __name__ == '__main__':
    unittest.main()
