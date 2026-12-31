"""Checks against captured real responses; no fabricated research interactions."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
from foodyrec.collection.foody import embedded, date_value
from fixture_paths import fixture


class ObservedResponses(unittest.TestCase):
    def test_real_venue_and_reviews(self):
        path = fixture('foody_venue_page.html')
        text = path.read_text(encoding='utf-8-sig')
        venue = embedded(text, 'initData')
        reviews = embedded(text, 'initDataReviews')
        self.assertEqual(venue['DistrictID'], 11)
        self.assertEqual(venue['RestaurantID'], reviews['ResId'])
        self.assertEqual(len(reviews['Items']), reviews['Total'])
        self.assertEqual(len({r['Id'] for r in reviews['Items']}), 8)
        for review in reviews['Items']:
            self.assertTrue(review['Owner']['Id'])
            self.assertIsNotNone(date_value(review['CreatedDate']))
            self.assertTrue(0 <= review['AvgRating'] <= 10)

    def test_default_dotnet_date_is_missing(self):
        self.assertIsNone(date_value('/Date(-62135596800000)/'))
        self.assertIsNone(date_value(None))

    def test_actual_gallery_response(self):
        path = fixture('foody_gallery.json')
        gallery = json.loads(path.read_bytes())
        self.assertTrue(gallery['success'])
        self.assertEqual(len(gallery['data']), gallery['total'])
        self.assertTrue(all(p['Id'] and p['FullSizeImageUrl'].startswith('https://') for p in gallery['data']))


if __name__ == '__main__':
    unittest.main()
