"""Demo cards: review highlights, local photos and filters are display-only."""
import hashlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodyrec.serving.recommender import Recommender
from foodyrec.serving.sample_profiles import sample_profiles
from foodyrec.serving.venue_details import local_photos, summarize, thumbnail, venue_details


def review(rating, text='x' * 60, date='2020-01-01'):
    return {'rating': rating, 'text': text, 'date': date}


class Summaries(unittest.TestCase):
    def test_highest_and_lowest_ignore_unscored_and_short_reviews(self):
        info = summarize([review(0.0, 'Ăn nhiều lần, rất ngon ' * 4), review(1.0, 'Dở'), review(3.0), review(9.0), review(7.0)])
        self.assertEqual((info['highest']['rating'], info['lowest']['rating']), (9.0, 3.0))
        self.assertEqual((info['count'], info['average'], info['liked'], info['disliked']), (4, 5.0, 2, 2))

    def test_one_review_is_not_shown_as_both_extremes(self):
        info = summarize([review(8.0)])
        self.assertEqual(info['highest']['rating'], 8.0)
        self.assertIsNone(info['lowest'])

    def test_no_reviews(self):
        self.assertEqual(summarize([])['count'], 0)
        self.assertIsNone(summarize([review(None), review(0)])['average'])


class Photos(unittest.TestCase):
    def test_people_last_and_missing_files_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            names = {u: hashlib.sha256(u.encode()).hexdigest() + '.img' for u in ('me', 'dish1', 'dish2', 'gone')}
            for url in ('me', 'dish1', 'dish2'):
                (folder / names[url]).write_bytes(b'not an image')
            rows = [('a', 'me'), ('b', 'dish1'), ('b', 'dish2'), ('c', 'gone')]
            got = local_photos(rows, folder, 4, {names['me']: 'person', names['dish1']: 'dish', names['dish2']: 'dish'})
            self.assertEqual([Path(p).name for p in got], [names['dish1'], names['dish2'], names['me']])
            self.assertIsNone(thumbnail(got[0], 10, 10))


class Database(unittest.TestCase):
    def test_reads_only_requested_venues_and_exposes_no_author(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'foody.sqlite'
            db = sqlite3.connect(path)
            db.executescript((ROOT / 'schema.sql').read_text(encoding='utf-8'))
            for v in ('1', '2'):
                db.execute("INSERT INTO venues VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (v, 'Q', 'A', 'D', 'b', 'food', '', None, None, 'u' + v, 't'))
                db.execute('INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?)', ('r' + v, 'secret-user', v, 8.0, 'n' * 50, '2020', 'u', 't'))
            db.commit()
            db.close()
            before = path.read_bytes()
            got = venue_details([path, path, Path(folder) / 'absent.sqlite'], ['1'], root=Path(folder))
            self.assertEqual(list(got), ['1'])
            self.assertEqual(got['1']['count'], 1)  # the same review in two crawls counts once
            self.assertNotIn('secret-user', str(got))
            self.assertEqual(path.read_bytes(), before)


class Filters(unittest.TestCase):
    def setUp(self):
        rec = self.rec = Recommender.__new__(Recommender)
        rec.n_users, rec.n_items = 3, 4
        rec.items = [{'venue_id': str(i), 'category': c} for i, c in enumerate(('food', 'cafe', 'food', 'cafe'))]
        rec.item_districts = [[12]] * 4
        rec.history = {0: {0}}
        rec.train_degree = {0: 1, 1: 3, 2: 2}
        pairs = [(0, 0), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1)]
        rec.tables = {'train.jsonl': [{'user_id': u, 'item_id': i} for u, i in pairs]}
        rec.models = lambda: [{'key': 'popularity', 'model': 'popularity'}]
        rec._user_scores = lambda option, user: [4.0, 3.0, 2.0, 1.0]

    def test_filter_keeps_order_and_scores(self):
        every = self.rec.recommend(0)['items']
        cafes = self.rec.recommend(0, keep=lambda v: v['category'] == 'cafe')
        self.assertEqual([(v['item_id'], v['score']) for v in cafes['items']],
                         [(v['item_id'], v['score']) for v in every if v['category'] == 'cafe'])
        self.assertEqual(cafes['candidates_after_filter'], 2)

    def test_shared_reviewers_needs_two_people(self):
        self.assertEqual(self.rec.shared_reviewers([1, 2, 3], {0}), {1: (0, 2)})
        self.assertEqual(self.rec.shared_reviewers([1], ()), {})


class Guests(unittest.TestCase):
    def test_guest_scores_match_the_graph_baseline_of_the_same_history(self):
        """A visitor who likes exactly what user 0 rated ranks venues like the 3-step graph does for user 0."""
        from collections import defaultdict
        from foodyrec.graph.user_item import graph_score_rows
        train = [{'user_id': u, 'item_id': i} for u, i in [(0, 0), (0, 1), (1, 1), (1, 2), (2, 0), (2, 3), (2, 2)]]
        rec = Recommender.__new__(Recommender)
        rec.n_items = 4
        rec.train_degree, rec.train_history, rec.train_users = defaultdict(int), defaultdict(list), defaultdict(set)
        for r in train:
            rec.train_degree[r['user_id']] += 1
            rec.train_history[r['user_id']].append(r['item_id'])
            rec.train_users[r['item_id']].add(r['user_id'])
        guest, graph = rec.guest_scores([0, 1]), graph_score_rows(train, 3, 4, [0])[0]
        for g, s in zip(guest, graph):
            self.assertAlmostEqual(g / guest[0], s / graph[0])

    def test_sample_profiles_use_theme_share_then_lowest_index(self):
        names = ['Trà Sữa A', 'Trà sữa B', 'Cafe C', 'Cơm D']
        got = sample_profiles(names, {5: [0, 1, 3], 2: [0, 1, 3], 1: [2, 3]}, least=1, sizes=(2, 3))
        self.assertEqual([(s['label'], s['user'], s['matches']) for s in got], [('Hay uống trà sữa', 2, [0, 1]), ('Hay đi cà phê', 1, [2])])


if __name__ == '__main__':
    unittest.main()
