"""Critical pair/split/feature invariants; fixtures are in-memory only."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foodyrec.data.prepare import clean_pairs, core_edges, partition, validate


def pair(user, item, day, rating=8):
    return {'user_id_hash': user, 'venue_id': item, 'rating': rating,
            'reviewed_at': f'2020-01-{day:02d}T00:00:00+00:00', 'anchor_review_id': user + item}


class PreparationInvariants(unittest.TestCase):
    def test_first_valid_observation_does_not_take_future_rating(self):
        rows = [dict(review_id='later', user_id_hash='u', venue_id='v', rating=9,
                     reviewed_at='2020-01-03T00:00:00+00:00', text='new'),
                dict(review_id='first', user_id_hash='u', venue_id='v', rating=2,
                     reviewed_at='2020-01-01T07:00:00+07:00', text='old'),
                dict(review_id='no-date', user_id_hash='u', venue_id='v', rating=10,
                     reviewed_at=None, text='unknown')]
        pairs, flags = clean_pairs(rows, {'v'})
        self.assertEqual(pairs[0]['rating'], 2)
        self.assertEqual(pairs[0]['anchor_review_id'], 'first')
        self.assertEqual(flags['missing_or_invalid_time'], 1)

    def test_core_repeats_until_cascade_is_pruned(self):
        self.assertEqual(core_edges({('a', 'x'), ('a', 'y'), ('b', 'x')}, 2, 2), set())

    def test_static_pair_disjoint_reproducible_and_low_rating_seen(self):
        original = [pair(f'u{u}', f'i{i}', i + 1) for u in range(5) for i in range(5)]
        original.append(pair('u0', 'low', 8, 2))
        a, b = deepcopy(original), deepcopy(original)
        partition(a); partition(b)
        self.assertEqual(a, b)
        for user in {p['user_id_hash'] for p in a if p['positive']}:
            counts = {s: sum(p['user_id_hash'] == user and p['positive'] and p['split'] == s for p in a)
                      for s in ('train', 'validation', 'test')}
            self.assertEqual(counts, {'train': 3, 'validation': 1, 'test': 1})
        self.assertEqual(a[-1]['split'], 'train')
        self.assertFalse(a[-1]['positive'])

    def test_temporal_ties_stay_together_no_future_core(self):
        rows = [pair('one-user', f'i{i}', i//2 + 1) for i in range(20)]
        notes = partition(rows, protocol='temporal')
        self.assertIsNone(notes['core_before_split'])
        for stamp in {p['reviewed_at'] for p in rows}:
            self.assertEqual(len({p['split'] for p in rows if p['reviewed_at'] == stamp}), 1)
        self.assertTrue(any(p['split'] == 'train' for p in rows))

    def test_mmrec_assigns_odd_holdout_to_test(self):
        rows = [pair(f'u{u}', f'i{i}', i + 1, rating=2) for u in range(5) for i in range(15)]
        partition(rows, threshold=0, mmrec_split=True)
        self.assertEqual([sum(p['positive'] and p['split'] == split for p in rows)
                          for split in ('train', 'validation', 'test')], [60, 5, 10])

    def test_heldout_review_cannot_enter_features(self):
        p = pair('u', 'i', 1); p['split'] = 'test'
        r = {'review_id': 'r', 'user_id_hash': 'u', 'venue_id': 'i', 'reviewed_at': p['reviewed_at']}
        with self.assertRaisesRegex(ValueError, 'Held-out'):
            validate([p], [r], [], [], [], [], {'i'}, 'static', None)

    def test_future_image_or_review_link_must_be_train_eligible(self):
        p = pair('u', 'i', 1); p['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'Image without'):
            validate([p], [], [{'review_id': 'not-train'}], [], [], [], {'i'}, 'static', None)
        r = {'review_id': 'r', 'user_id_hash': 'u', 'venue_id': 'i', 'reviewed_at': '2021-01-01T00:00:00+00:00'}
        with self.assertRaisesRegex(ValueError, 'Future review'):
            validate([p], [r], [], [], [], [], {'i'}, 'temporal', {'train_before': '2020-02-01T00:00:00+00:00'})


if __name__ == '__main__':
    unittest.main()
