"""Download budget tests use mocked bytes and a temporary DB, never research data."""
from argparse import Namespace
import contextlib
import io
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodyrec.collection.foody import Crawler, Blocked
from foodyrec.collection.authenticated import AuthCrawler


class ImageLimit(unittest.TestCase):
    def worker(self, root, limit=2):
        worker = object.__new__(Crawler)
        worker.args = Namespace(max_images_per_venue=limit)
        worker.data = root / 'data'
        worker.data.mkdir()
        worker.db = sqlite3.connect(':memory:')
        worker.db.execute('CREATE TABLE images(image_id TEXT,venue_id TEXT,source_url TEXT,local_path TEXT,sha256 TEXT,origin TEXT)')
        worker.log = Mock()
        return worker

    def test_cap_applies_per_venue_and_resume_does_not_redownload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = self.worker(root)
            for vid in ('one', 'two'):
                for n in range(7):
                    worker.db.execute('INSERT INTO images VALUES (?,?,?,NULL,NULL,?)', (f'{vid}{n}', vid, f'https://example.invalid/{vid}/{n}', 'review'))
            worker.fetch = Mock(side_effect=lambda url: b'\xff\xd8\xff' + url.encode())
            with patch('foodyrec.collection.foody.ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                worker.download_images()
                worker.download_images()
            self.assertEqual(worker.db.execute('SELECT venue_id,COUNT(*) FROM images WHERE local_path IS NOT NULL GROUP BY venue_id ORDER BY venue_id').fetchall(), [('one', 2), ('two', 2)])
            self.assertEqual(worker.fetch.call_count, 4)
            self.assertEqual(len(list((worker.data / 'images').glob('*.img'))), 4)
            worker.db.close()

    def test_bad_and_duplicate_bytes_do_not_use_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = self.worker(root)
            for n in range(5):
                worker.db.execute('INSERT INTO images VALUES (?,?,?,NULL,NULL,?)', (str(n), 'one', f'https://example.invalid/{n}', 'review'))
            worker.fetch = Mock(side_effect=[b'<html>error</html>', b'\xff\xd8\xffsame', b'\xff\xd8\xffsame', b'\xff\xd8\xffother'])
            with patch('foodyrec.collection.foody.ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                worker.download_images()
            self.assertEqual(worker.db.execute('SELECT COUNT(*) FROM images WHERE local_path IS NOT NULL').fetchone()[0], 2)
            self.assertEqual(worker.fetch.call_count, 4)
            worker.db.close()

    def test_url_size_variants_are_not_downloaded_twice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = self.worker(root)
            for n, url in enumerate(('https://example.invalid/a@resize_w100', 'https://example.invalid/a@resize_w800', 'https://example.invalid/b')):
                worker.db.execute('INSERT INTO images VALUES (?,?,?,NULL,NULL,?)', (str(n), 'one', url, 'review'))
            worker.fetch = Mock(side_effect=lambda url: b'\xff\xd8\xff' + url.encode())
            with patch('foodyrec.collection.foody.ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                worker.download_images()
            self.assertEqual(worker.fetch.call_count, 2)
            worker.db.close()

    def test_gallery_stops_if_review_images_already_cover_budget(self):
        worker = object.__new__(AuthCrawler)
        worker.args = Namespace(max_images_per_venue=2)
        worker.db = sqlite3.connect(':memory:')
        worker.db.executescript('CREATE TABLE images(venue_id TEXT,source_url TEXT); CREATE TABLE gallery_crawl(venue_id TEXT PRIMARY KEY,expected_images INTEGER,observed_images INTEGER,status TEXT);')
        worker.db.executemany('INSERT INTO images VALUES (?,?)', [('one', 'https://example.invalid/a'), ('one', 'https://example.invalid/b')])
        worker.json_fetch = Mock(side_effect=AssertionError('Do not crawl a full gallery after reaching the target'))
        with contextlib.redirect_stdout(io.StringIO()):
            worker.gallery('one', 10000)
        self.assertTrue(worker.gallery_done('one'))
        self.assertEqual(worker.db.execute('SELECT status FROM gallery_crawl').fetchone()[0], 'sampled_limit')
        worker.json_fetch.assert_not_called()
        worker.db.close()

    def test_default_is_five(self):
        self.assertEqual(object.__new__(Crawler).image_limit, 5)


if __name__ == '__main__':
    unittest.main()
