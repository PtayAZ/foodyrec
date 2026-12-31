"""Survey accounting checks; synthetic fixtures never enter collected data."""
import sys
from pathlib import Path
import unittest
from argparse import Namespace
import json
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foodyrec.collection.survey import flatten, select_sample, summarize, save_report


def venue(vid, rows):
    return {'venue_id': vid, 'reviews': rows, 'category': 'food',
            'review_status': 'sample_page_limit', 'source_review_count': 100,
            'endpoint_totals': [100], 'price_status': 'missing', 'description': '', 'cuisines': []}


def review(user, vid, day, rating=8, rid=None):
    return {'review_id': rid or user + vid, 'user_hash': user, 'venue_id': vid,
            'reviewed_at': '2024-01-' + day, 'rating': rating, 'text': '', 'image_urls': []}


class SurveyAccounting(unittest.TestCase):
    def test_full_review_records_stay_out_of_public_report(self):
        v = venue('1', [review('private_hash', '1', '01')])
        v.update(name='Example', url='https://example.org')
        d = {'id': 1, 'name': 'Sample', 'summary': summarize([v]), 'venues': [v]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out = root / 'reports'
            out.mkdir()
            with patch('foodyrec.collection.survey.ROOT', root):
                save_report(out, [d], Namespace(report_name='pilot'))
            public = (out / 'pilot.json').read_text(encoding='utf-8')
            self.assertNotIn('private_hash', public)
            private = json.loads((root / 'data/survey/pilot_observations.json').read_text(encoding='utf-8'))
            self.assertEqual(private['districts'][0]['venues'][0]['reviews'][0]['user_hash'], 'private_hash')

    def test_nested_branches_are_discovered(self):
        self.assertEqual([x['Id'] for x in flatten([{'Id': 1, 'SubItems': [{'Id': 2}]}])], [1, 2])

    def test_later_low_rating_replaces_positive_pair(self):
        s = summarize([venue('1', [review('u', '1', '01'), review('u', '1', '02', 2, 'later')])])
        self.assertEqual(s['pairs'], 1)
        self.assertEqual(s['thresholds']['rating_ge_7']['pairs'], 0)

    def test_cold_test_items_are_not_warm_eval(self):
        vs = [venue(str(i), [review('u', str(i), f'{i:02d}')]) for i in range(1, 6)]
        s = summarize(vs)['thresholds']['rating_ge_7']
        self.assertEqual(s['dated_users_3train_1val_1test'], 1)
        self.assertEqual(s['warm_item_eval_users'], 0)
        vs[3]['reviews'].append(review('v', '4', '01'))
        vs[4]['reviews'].append(review('w', '5', '01'))
        self.assertEqual(summarize(vs)['thresholds']['rating_ge_7']['warm_item_eval_users'], 1)

    def test_missing_time_cannot_make_split_eligible(self):
        rows = [review('u', str(i), f'{i:02d}') for i in range(1, 6)]
        rows[-1]['reviewed_at'] = None
        vs = [venue(r['venue_id'], [r]) for r in rows]
        s = summarize(vs)['thresholds']['rating_ge_7']
        self.assertEqual(s['users_ge_5'], 1)
        self.assertEqual(s['dated_users_3train_1val_1test'], 0)

    def test_sample_has_no_duplicate_and_is_deterministic(self):
        items = [{'Id': i, 'TotalReview': i, 'Categories': [{'Id': 2, 'Name': 'Café/Dessert'}]}
                 for i in range(12)]
        selected = select_sample(items, 8)
        self.assertEqual(len({x['Id'] for x in selected}), 8)
        self.assertEqual(selected, select_sample(items, 8))


if __name__ == '__main__':
    unittest.main()
