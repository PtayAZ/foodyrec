"""Regression tests for page-cap handling. Mocks never enter the research DB."""
from argparse import Namespace
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodyrec.collection.foody import Crawler, DiscoveryIncomplete, Blocked
from foodyrec.collection.authenticated import AuthCrawler


class DiscoveryResume(unittest.TestCase):
    def checkpoint_worker(self, states):
        worker = object.__new__(AuthCrawler)
        worker.args = Namespace(restart_discovery=False)
        worker.db = sqlite3.connect(':memory:')
        worker.db.execute('CREATE TABLE discovery(page INTEGER PRIMARY KEY,status TEXT)')
        worker.db.executemany('INSERT INTO discovery VALUES (?,?)', states)
        return worker

    def test_discovery_resumes_from_first_missing_page(self):
        worker = self.checkpoint_worker([(1, 'nonempty'), (2, 'nonempty'), (4, 'nonempty')])
        with patch.object(Crawler, 'discover') as discover, contextlib.redirect_stdout(io.StringIO()):
            worker.discover()
        discover.assert_called_once_with(start_page=3)
        worker.db.close()

    def test_known_repeated_page_does_not_restart_discovery(self):
        worker = self.checkpoint_worker([(1, 'nonempty'), (2, 'incomplete_repeated_page')])
        with patch.object(Crawler, 'discover') as discover, contextlib.redirect_stdout(io.StringIO()):
            worker.discover()
        discover.assert_not_called()
        worker.db.close()

    def test_resume_missing_gallery_does_not_fetch_completed_reviews(self):
        worker = object.__new__(AuthCrawler)
        worker.args = Namespace(refresh=False, no_gallery=False)
        worker.db = sqlite3.connect(':memory:')
        worker.db.executescript('''CREATE TABLE venues(venue_id TEXT,source_url TEXT);
            CREATE TABLE venue_crawl(venue_id TEXT,review_status TEXT);
            CREATE TABLE venue_details(venue_id TEXT,expected_images INTEGER);
            CREATE TABLE gallery_crawl(venue_id TEXT,status TEXT);''')
        url = 'https://www.foody.vn/ho-chi-minh/synthetic-cafe'
        worker.db.execute('INSERT INTO venues VALUES (?,?)', ('900001', url))
        worker.db.execute('INSERT INTO venue_crawl VALUES (?,?)', ('900001', 'complete'))
        worker.db.execute('INSERT INTO venue_details VALUES (?,?)', ('900001', 5))
        worker.fetch = Mock(side_effect=AssertionError('Completed metadata/reviews must not be downloaded'))
        worker.gallery = Mock()
        with patch.object(Crawler, 'venue') as venue, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(worker.venue(url), 'complete')
        venue.assert_not_called()
        worker.fetch.assert_not_called()
        worker.gallery.assert_called_once_with('900001', 5)
        worker.db.execute('INSERT INTO gallery_crawl VALUES (?,?)', ('900001', 'complete'))
        worker.gallery.reset_mock()
        with contextlib.redirect_stdout(io.StringIO()):
            worker.venue(url)
        worker.gallery.assert_not_called()
        worker.db.close()

    def test_real_repeated_listing_is_marked_incomplete(self):
        # The two actual source responses were observed to contain the same IDs.
        if not (ROOT / 'data/foody.sqlite').is_file():
            self.skipTest('Private observation database not present')
        existing = sqlite3.connect((ROOT / 'data/foody.sqlite').as_uri() + '?mode=ro', uri=True)
        rows = existing.execute(
            "SELECT raw_path FROM crawl_log WHERE source_url LIKE '%dtids=11&page=50&%' AND raw_path LIKE '%raw_authenticated%' ORDER BY id DESC LIMIT 1").fetchall()
        existing.close()
        if not rows:
            self.skipTest('Actual authenticated listing fixture not present')
        value = json.loads(Path(rows[0][0]).read_bytes())
        worker = object.__new__(Crawler)
        worker.args = Namespace(max_pages=2)
        worker.db = sqlite3.connect(':memory:')
        worker.db.executescript('CREATE TABLE discovery(page INTEGER PRIMARY KEY,item_count INTEGER,total_reported INTEGER,status TEXT); CREATE TABLE crawl_queue(url TEXT PRIMARY KEY);')
        worker.json_fetch = Mock(side_effect=[value, value])
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(DiscoveryIncomplete):
            worker.discover()
        self.assertEqual(worker.db.execute('SELECT status FROM discovery WHERE page=2').fetchone()[0], 'incomplete_repeated_page')
        self.assertEqual(worker.db.execute("SELECT COUNT(*) FROM discovery WHERE status='end'").fetchone()[0], 0)
        self.assertGreater(worker.db.execute('SELECT COUNT(*) FROM crawl_queue').fetchone()[0], 0)
        worker.db.close()

    def test_synthetic_repeated_listing_is_marked_incomplete(self):
        # Same behaviour as the real page-50/51 repeat, using a synthetic listing response.
        value = json.loads((ROOT / 'tests/fixtures/foody_listing_page.json').read_text(encoding='utf-8'))
        worker = object.__new__(Crawler)
        worker.args = Namespace(max_pages=2, district_id=11)
        worker.db = sqlite3.connect(':memory:')
        worker.db.executescript('CREATE TABLE discovery(page INTEGER PRIMARY KEY,item_count INTEGER,total_reported INTEGER,status TEXT); CREATE TABLE crawl_queue(url TEXT PRIMARY KEY);')
        worker.json_fetch = Mock(side_effect=[value, value])
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(DiscoveryIncomplete):
            worker.discover()
        self.assertEqual(worker.db.execute('SELECT status FROM discovery WHERE page=2').fetchone()[0], 'incomplete_repeated_page')
        self.assertEqual(worker.db.execute("SELECT COUNT(*) FROM discovery WHERE status='end'").fetchone()[0], 0)
        self.assertEqual(worker.db.execute('SELECT COUNT(*) FROM crawl_queue').fetchone()[0], 4)  # 3 items + 1 nested branch
        worker.db.close()

    def worker(self, discovery_error):
        worker = object.__new__(AuthCrawler)
        worker.args = Namespace(skip_discovery=False, discover_only=False, refresh=False, no_gallery=True, no_images=False)
        worker.db = sqlite3.connect(':memory:')
        worker.db.executescript('CREATE TABLE crawl_queue(url TEXT PRIMARY KEY,status TEXT,error TEXT);')
        # A real observed source URL; this test only checks dispatch, without inserting interactions.
        worker.db.execute('INSERT INTO crawl_queue VALUES (?, ?, NULL)', ('https://www.foody.vn/ho-chi-minh/synthetic-cafe', 'pending'))
        worker.db.commit()
        worker.discover = Mock(side_effect=discovery_error)
        worker.venue = Mock(return_value='complete')
        worker.download_images = Mock()
        worker.log = Mock()
        return worker

    def test_page_cap_continues_to_venues_and_images(self):
        worker = self.worker(DiscoveryIncomplete('page 51 repeats 50'))
        with patch('foodyrec.collection.authenticated.Path.exists', return_value=False), contextlib.redirect_stdout(io.StringIO()):
            worker.run_all()
        worker.venue.assert_called_once()
        worker.download_images.assert_called_once()
        self.assertEqual(worker.db.execute('SELECT status FROM crawl_queue').fetchone()[0], 'complete')
        worker.db.close()

    def test_access_block_still_stops(self):
        worker = self.worker(Blocked('HTTP 403'))
        with self.assertRaises(Blocked):
            worker.run_all()
        worker.venue.assert_not_called()
        worker.download_images.assert_not_called()
        worker.db.close()


if __name__ == '__main__':
    unittest.main()
