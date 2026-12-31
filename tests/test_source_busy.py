"""Transient HTML must not be parsed as a listing or poison response cache."""
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foodyrec.collection.foody import Crawler, SourceBusy, Blocked, check_response, response_issue
from foodyrec.collection.authenticated import wait_for_login


class SourceBusyTests(unittest.TestCase):
    def test_busy_response_is_not_missing_jsondata(self):
        body = b'<!DOCTYPE html><title>System Busy | Foody.vn</title>'
        self.assertEqual(response_issue(body), 'busy')
        with self.assertRaises(SourceBusy):
            check_response(body)
        worker = object.__new__(Crawler)
        worker.fetch = Mock(return_value=body)
        with self.assertRaises(SourceBusy):
            worker.json_fetch('https://www.foody.vn/ho-chi-minh/dia-diem')

    def test_cached_error_is_archived_and_not_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            worker = object.__new__(Crawler)
            worker.data = Path(temporary)
            worker.log = Mock()
            path = worker.data / 'cached.body'
            body = b'<title>System Busy | Foody.vn</title>'
            path.write_bytes(body)
            self.assertIsNone(worker.cached_body(path, 'https://www.foody.vn/'))
            self.assertFalse(path.exists())
            archives = list((worker.data / 'diagnostics/cache_errors').glob('*.body'))
            self.assertEqual(len(archives), 1)
            self.assertEqual(archives[0].read_bytes(), body)

    def test_successful_listing_cache_is_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            worker = object.__new__(Crawler)
            worker.data = Path(temporary)
            worker.log = Mock()
            path = worker.data / 'valid.body'
            body = b'{"searchItems":[],"totalResult":0}'
            path.write_bytes(body)
            self.assertEqual(worker.cached_body(path, 'https://www.foody.vn/'), body)
            worker.log.assert_not_called()

    def test_access_challenge_still_requires_normal_access(self):
        for body in (b'{"message":"nli"}', b'<title>Access denied</title>'):
            with self.subTest(body=body), self.assertRaises(Blocked):
                check_response(body)

    def test_crawler_waits_before_checking_live_authentication(self):
        events = Mock()
        response = events.context.request.get.return_value
        response.status = 200
        response.body.return_value = b'{"searchItems":[]}'
        with patch('foodyrec.collection.authenticated.time.sleep', events.sleep):
            wait_for_login(events.page, events.context, 15)

        events.sleep.assert_called_once_with(20)
        self.assertEqual([call[0] for call in events.mock_calls[:3]],
                         ['page.goto', 'sleep', 'context.request.get'])
        self.assertIn('dtids=15&page=5&', events.context.request.get.call_args.args[0])
        response.dispose.assert_called_once()

    def test_failed_session_check_prevents_crawl(self):
        for status, body in ((200, b'{"message":"nli"}'), (200, b'<html>'),
                             (200, b'{"searchItems":[],"message":"nli"}'), (302, b'')):
            with self.subTest(status=status, body=body):
                context = Mock()
                response = context.request.get.return_value
                response.status = status
                response.body.return_value = body
                with patch('foodyrec.collection.authenticated.time.sleep'):
                    with self.assertRaisesRegex(Blocked, 'Crawl was not started'):
                        wait_for_login(Mock(), context, 15)
                response.dispose.assert_called_once()


if __name__ == '__main__':
    unittest.main()
