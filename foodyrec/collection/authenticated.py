"""User-run crawler. Login happens manually in a fresh, visible local browser.

No saved passwords, cookie exports, stealth, CAPTCHA solving, or proxy rotation.
Uses the same cookie jar as the browser through Playwright context.request.
"""
import argparse
from copy import copy
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
import urllib.parse

from foodyrec.collection.foody import (BASE, ROOT, VERSION, Blocked, Crawler, DiscoveryIncomplete, SourceBusy, check_response,
                                       date_value, default_district_id, district_record, district_url, embedded, listing_url, now,
                                       record_crawl_event)

LOGIN_WAIT_SECONDS = 20


def wait_for_login(page, context, district_id):
    page.goto(BASE + '/dang-nhap', wait_until='domcontentloaded', timeout=60000)
    print(f'Foody login window opened. Waiting {LOGIN_WAIT_SECONDS} seconds for manual sign-in.', flush=True)
    time.sleep(LOGIN_WAIT_SECONDS)
    print(f'Waited {LOGIN_WAIT_SECONDS} seconds. Checking the Foody session.', flush=True)
    # Foody serves early listing pages to guests. Page 5 is the first known
    # login-gated page; fetch it live so a saved authenticated body cannot pass.
    response = context.request.get(
        listing_url(district_id, 5),
        headers={'Referer': district_url(district_id), 'X-Requested-With': 'XMLHttpRequest',
                 'Cache-Control': 'no-cache'},
        timeout=15000,
        max_redirects=0,
    )
    try:
        if response.status != 200:
            raise Blocked(f'Foody login not verified (HTTP {response.status}). Crawl was not started.')
        body = response.body()
        check_response(body)
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise Blocked('Foody login not verified: expected an authenticated listing. Crawl was not started.') from None
        if not isinstance(payload, dict) or not isinstance(payload.get('searchItems'), list):
            raise Blocked('Foody login not verified: expected an authenticated listing. Crawl was not started.')
    except Blocked as exc:
        raise Blocked(f'Foody session check failed. Crawl was not started. {exc}') from None
    finally:
        response.dispose()
    print('Foody session verified. Starting crawl automatically.', flush=True)


@contextmanager
def single_worker():
    folder = ROOT / 'data'
    folder.mkdir(exist_ok=True)
    with (folder / '.crawler.lock').open('a+b') as handle:
        handle.seek(0)
        handle.write(b'0')
        handle.flush()
        handle.seek(0)
        try:
            if sys.platform == 'win32':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another authenticated crawler is running. Close it first.') from exc
        try:
            yield
        finally:
            handle.seek(0)
            if sys.platform == 'win32':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


class AuthCrawler(Crawler):
    def __init__(self, args, context):
        super().__init__(args)
        self.context = context
        # Never reuse anonymous nli responses or truncated anonymous review pages.
        # District 12 keeps the legacy shared folder via the registry; new districts get their own.
        self.raw = self.district_paths()['raw_cache']
        self.raw.mkdir(parents=True, exist_ok=True)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS venue_details(venue_id TEXT PRIMARY KEY, latitude REAL, longitude REAL, categories_json TEXT, cuisines_json TEXT, expected_images INTEGER);
            CREATE TABLE IF NOT EXISTS gallery_crawl(venue_id TEXT PRIMARY KEY, expected_images INTEGER, observed_images INTEGER, status TEXT);
            CREATE TABLE IF NOT EXISTS image_details(image_id TEXT PRIMARY KEY, source_photo_id TEXT, title TEXT);
        ''')

    def discover(self):
        if getattr(self.args, 'restart_discovery', False):
            print('Replaying discovery from page 1 using existing snapshot cache.', flush=True)
            return super().discover()
        next_page = 1
        for page, state in self.db.execute('SELECT page,status FROM discovery ORDER BY page'):
            if page != next_page:
                break
            if state in ('end', 'incomplete_repeated_page'):
                print(f'Discovery already stopped at page {page}: {state}. '
                      'Resuming unfinished venue/review/gallery/image work.', flush=True)
                return
            if state != 'nonempty':
                break
            next_page += 1
        print(f'Resume discovery from page {next_page}; saved pages are not requested again.', flush=True)
        return super().discover(start_page=next_page)

    def fetch(self, url):
        host = urllib.parse.urlparse(url).hostname or ''
        if host != 'www.foody.vn' and not host.endswith('.img.susercontent.com'):
            raise ValueError('Unsupported source host: ' + host)
        path = self.raw / (hashlib.sha256(url.encode()).hexdigest() + '.body')
        cached = self.cached_body(path, url)
        if cached is not None:
            return cached
        if host != 'www.foody.vn':
            # Public image downloads use an isolated urllib request, not account cookies.
            return super().fetch(url)
        from playwright.sync_api import Error as PlaywrightError
        for attempt in range(3):
            time.sleep(max(0, self.args.delay - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            response = None
            try:
                response = self.context.request.get(url, headers={
                    'Referer': district_url(self.district_id),
                    'X-Requested-With': 'XMLHttpRequest',
                }, timeout=45000, max_redirects=0)
                code = response.status
                if code in (401, 403, 429):
                    raise Blocked(f'HTTP {code}. Stop; retry later using normal account access.')
                if 300 <= code < 400:
                    raise Blocked('Redirect response; session may have expired. Restart and log in again.')
                if code >= 500:
                    raise RuntimeError(f'Server returned HTTP {code}')
                if code >= 400:
                    raise ValueError(f'HTTP {code}: {url}')
                body = response.body()
                check_response(body)
                text = body.decode('utf-8-sig', errors='replace')
                if re.search(r'"message"\s*:\s*"nli"', text):
                    raise Blocked('Login required despite current session. Restart and log in again.')
                if 'id.foody.vn/account/login' in response.url or '<title>Login</title>' in text:
                    raise Blocked('Login page returned. Restart and log in again.')
                if re.search(r'<title>[^<]*(?:captcha|access denied|just a moment)', text, re.I):
                    raise Blocked('Access challenge returned; no automatic bypass.')
                path.write_bytes(body)
                self.log(url, 'fetched', path, 'authenticated transport; no credentials logged', code)
                return body
            except (PlaywrightError, RuntimeError) as exc:
                self.log(url, 'request_error', None, str(exc)[:600])
                if isinstance(exc, Blocked) or attempt == 2:
                    if isinstance(exc, (Blocked, SourceBusy)):
                        raise
                    raise RuntimeError('Request failed after retries: ' + url) from exc
                pause = (10 if isinstance(exc, SourceBusy) else 3) * 2**attempt
                print(f'Temporary source error; retry {attempt + 2}/3 after {pause}s.', flush=True)
                time.sleep(pause)
            finally:
                if response is not None:
                    response.dispose()
        raise RuntimeError('Request failed: ' + url)

    def venue(self, url):
        existing = self.db.execute('''SELECT v.venue_id,c.review_status FROM venues v
                                      LEFT JOIN venue_crawl c ON c.venue_id=v.venue_id WHERE v.source_url=?''', (url,)).fetchone()
        refresh = self.args.refresh
        if existing and existing[1] == 'complete' and not refresh:
            vid, status = existing[0], 'complete'
            print(f'Venue {vid}: metadata/reviews already complete; skipping those stages.', flush=True)
        else:
            status = super().venue(url)
            if status in ('outside_district', 'excluded_category'):
                return status
            vid = str(embedded(self.fetch(url).decode('utf-8-sig'), 'initData')['RestaurantID'])
        detail = self.db.execute('SELECT expected_images FROM venue_details WHERE venue_id=?', (vid,)).fetchone()
        if detail is None or refresh:
            data = embedded(self.fetch(url).decode('utf-8-sig'), 'initData')
            if str(data['RestaurantID']) != vid or data.get('DistrictID') != self.district_id:
                raise ValueError('Metadata identity changed while resuming')
            self.db.execute('INSERT OR REPLACE INTO venue_details VALUES (?,?,?,?,?,?)',
                            (vid, data.get('Latitude'), data.get('Longtitude'),
                             json.dumps(data.get('LstCategory') or [], ensure_ascii=False),
                             json.dumps(data.get('Cuisines') or [], ensure_ascii=False), data.get('TotalPictures')))
            self.db.commit()
            expected_images = data.get('TotalPictures') or 0
        else:
            expected_images = detail[0] or 0
        if not self.args.no_gallery:
            if refresh or not self.gallery_done(vid):
                self.gallery(vid, expected_images)
        return status

    def image_candidates(self, vid):
        return {row[0].split('@')[0] for row in self.db.execute('SELECT source_url FROM images WHERE venue_id=?', (vid,))}

    def gallery_done(self, vid):
        row = self.db.execute('SELECT status FROM gallery_crawl WHERE venue_id=?', (vid,)).fetchone()
        return bool(row and (row[0] == 'complete' or row[0] == 'sampled_limit' and len(self.image_candidates(vid)) >= self.image_limit))

    def gallery(self, vid, expected):
        observed = set()
        signatures = set()
        status = 'incomplete_page_limit'
        candidates = self.image_candidates(vid)
        if len(candidates) >= self.image_limit:
            self.db.execute('INSERT OR REPLACE INTO gallery_crawl VALUES (?,?,?,?)', (vid, expected, 0, 'sampled_limit'))
            self.db.commit()
            print(f'Gallery {vid}: enough existing image candidates; target={self.image_limit}.', flush=True)
            return
        for page in range(self.args.max_pages):
            query = urllib.parse.urlencode({'pageIndex': page, 'pageSize': 20, 'restaurantId': vid,
                                          'predefineAlbumId': '', 'albumId': 0, 'userId': 0,
                                          'orderAscByTime': 1, 'isProfessional': 'false'})
            value = self.json_fetch(BASE + '/__get/Gallery/ListRestaurantPicturesWithPaging?' + query)
            if value.get('success') is not True or not isinstance(value.get('data'), list):
                raise ValueError('Unexpected gallery response shape')
            pictures = value['data']
            expected = max(expected, int(value.get('total') or 0))
            if not pictures:
                status = 'complete' if len(observed) >= expected else 'incomplete_empty_page'
                break
            signature = tuple(str(p.get('Id')) for p in pictures)
            if signature in signatures:
                status = 'incomplete_repeated_page'
                break
            signatures.add(signature)
            for picture in pictures:
                photo_id = picture.get('Id')
                url = picture.get('FullSizeImageUrl') or picture.get('ImageUrl')
                if not photo_id or not url or picture.get('MediaType') not in (None, 0):
                    continue
                observed.add(str(photo_id))
                canonical = url.split('@')[0]
                existing = self.db.execute('SELECT review_id,uploaded_at FROM images WHERE venue_id=? AND (source_url=? OR source_url LIKE ?) AND review_id IS NOT NULL LIMIT 1',
                                           (vid, canonical, canonical + '@%')).fetchone()
                self.image(vid, url, 'review' if existing else 'unknown', existing[0] if existing else None,
                           existing[1] if existing else date_value(picture.get('CreatedOn')))
                iid = hashlib.sha256((vid + '|' + url).encode()).hexdigest()
                self.db.execute('INSERT OR REPLACE INTO image_details VALUES (?,?,?)',
                                (iid, str(photo_id), picture.get('Title')))
                candidates.add(canonical)
                if len(candidates) >= self.image_limit:
                    break
            self.db.commit()
            if len(observed) >= expected:
                status = 'complete'
                break
            if len(candidates) >= self.image_limit:
                status = 'sampled_limit'
                break
        self.db.execute('INSERT OR REPLACE INTO gallery_crawl VALUES (?,?,?,?)', (vid, expected, len(observed), status))
        self.db.commit()
        print(f'Gallery {vid}: {len(observed)}/{expected} {status}', flush=True)

    def run_all(self):
        try:
            if not self.args.skip_discovery:
                try:
                    self.discover()
                except DiscoveryIncomplete as exc:
                    self.log(BASE + '/ho-chi-minh/dia-diem', 'discovery_incomplete', None, str(exc))
                    print(f'WARNING: {exc}\nContinuing with discovered venues; this is not a complete district dataset.', flush=True)
            if self.args.discover_only:
                return
            rows = self.db.execute("SELECT url,status FROM crawl_queue ORDER BY rowid").fetchall()
            stop_files = [ROOT / 'data/STOP_CRAWL', self.district_paths()['stop_file']]
            for index, (url, old_status) in enumerate(rows, 1):
                found = [p for p in stop_files if p.exists()]
                if found:
                    raise Blocked(f'{found[0]} found. Delete that file before resuming.')
                if old_status in ('outside_district', 'excluded_category') and not self.args.refresh:
                    continue
                if old_status == 'complete' and not self.args.refresh:
                    row = self.db.execute('SELECT venue_id FROM venues WHERE source_url=?', (url,)).fetchone()
                    if row:
                        if self.args.no_gallery or self.gallery_done(row[0]):
                            continue
                try:
                    status = self.venue(url)
                    self.db.execute('UPDATE crawl_queue SET status=?,error=NULL WHERE url=?', (status, url))
                    self.db.commit()
                except Blocked:
                    raise
                except (ValueError, KeyError, RuntimeError, sqlite3.IntegrityError) as exc:
                    self.db.rollback()
                    self.db.execute("UPDATE crawl_queue SET status='error',error=? WHERE url=?", (str(exc), url))
                    self.db.commit()
                    self.log(url, 'venue_error', None, str(exc))
                    print(f'Error {url}: {exc}', flush=True)
                print(f'Venue queue progress: {index}/{len(rows)}', flush=True)
            if not self.args.no_images:
                self.download_images()
        finally:
            self.db.commit()


def close_quietly(label, closer, errors):
    try:
        closer()
    except Exception as exc:  # cleanup must continue after one failure
        errors.append(f'{label}: {type(exc).__name__}: {exc}')


def finish_session(worker, context, browser, district_id, export=None):
    """Always release DB, browser context and browser, even if export fails."""
    errors = []
    if worker is not None:
        close_quietly('database', worker.db.close, errors)
        if export is None:
            from foodyrec.data.export import export_all as export
        close_quietly('export', lambda: export(district_id=district_id), errors)
    if context is not None:
        close_quietly('browser context', context.close, errors)
    if browser is not None:
        close_quietly('browser', browser.close, errors)
    for error in errors:
        print('Cleanup warning - ' + error, flush=True)
    return errors


def crawl_district(args, context):
    worker = None
    return_code = 2
    try:
        worker = AuthCrawler(args, context)
        record_crawl_event(args.district_id, 'authenticated_crawl_started', parser_version=VERSION,
                           user_key_fingerprint=worker.key_fingerprint, raw_cache=str(worker.raw),
                           arguments={k: v for k, v in vars(args).items() if k != 'channel'})
        worker.run_all()
        return_code = 0
    except KeyboardInterrupt:
        return_code = 130
        raise
    finally:
        if worker is not None:
            try:
                queue = dict(worker.db.execute('SELECT status,COUNT(*) FROM crawl_queue GROUP BY status'))
                record_crawl_event(args.district_id, 'authenticated_crawl_stopped', return_code=return_code, queue=queue)
            except Exception as exc:
                print(f'Cleanup warning - crawl metadata: {exc}', flush=True)
            finish_session(worker, None, None, args.district_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    districts = parser.add_mutually_exclusive_group()
    districts.add_argument('--district-id', type=int, help='Foody district ID in TP.HCM (default: registry default_district_id).')
    districts.add_argument('--district-ids', type=int, nargs='+', help='Crawl districts in order using one login.')
    parser.add_argument('--allow-unregistered', action='store_true', help='Crawl a district missing from config/districts.json.')
    parser.add_argument('--max-images-per-venue', type=int, default=5, help='Maximum downloaded images per venue (default: 5).')
    parser.add_argument('--delay', type=float, default=3.0)
    parser.add_argument('--max-pages', type=int, default=10000)
    parser.add_argument('--skip-discovery', action='store_true')
    parser.add_argument('--restart-discovery', action='store_true', help='Replay listing discovery from page 1 (uses saved response cache).')
    parser.add_argument('--discover-only', action='store_true')
    parser.add_argument('--no-images', action='store_true')
    parser.add_argument('--no-gallery', action='store_true')
    parser.add_argument('--refresh', action='store_true', help='Reprocess completed venues (cached responses remain unchanged).')
    parser.add_argument('--channel', choices=['chrome', 'msedge'], help='Use installed browser instead of bundled Chromium.')
    args = parser.parse_args()
    district_ids = list(dict.fromkeys(args.district_ids or [
        default_district_id() if args.district_id is None else args.district_id
    ]))
    args.download_images = not args.no_images
    if args.max_images_per_venue < 1:
        parser.error('max-images-per-venue must be positive')
    if any(district_id <= 0 for district_id in district_ids):
        parser.error('district-id must be positive')
    if args.delay < 3 or args.max_pages < 1:
        parser.error('delay >=3 and max-pages >=1 required')
    records = {}
    for district_id in district_ids:
        record = district_record(district_id)
        if not record.registered and not args.allow_unregistered:
            parser.error(f'District {district_id} is not registered in config/districts.json. Add it there first '
                         '(see README.md) or pass --allow-unregistered.')
        if record.status == 'legacy_unavailable':
            parser.error(f'District {district_id} is legacy_unavailable in the registry; refusing to create a new database.')
        records[district_id] = record
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        parser.exit(1, 'Install dependencies first: python -m pip install -r requirements/collection.txt\n')
    with single_worker(), sync_playwright() as pw:
        browser = context = None
        return_code = 2
        try:
            browser = pw.chromium.launch(headless=False, channel=args.channel)
            context = browser.new_context(locale='vi-VN')
            page = context.new_page()
            wait_for_login(page, context, district_ids[0])
            for district_id, record in records.items():
                district_args = copy(args)
                district_args.district_id = district_id
                print(f'Foody district ID: {district_id} ({record.name})', flush=True)
                crawl_district(district_args, context)
            return_code = 0
        except KeyboardInterrupt:
            print('\nStopped. Committed observations are preserved; rerun to resume.', flush=True)
            return_code = 130
        except Exception as exc:
            print(f'\nSTOPPED: {exc}', flush=True)
            return_code = 2
        finally:
            finish_session(None, context, browser, None)
        return return_code


if __name__ == '__main__':
    sys.exit(main())
