"""Resumable, single-worker public Foody crawler for any registered district (stdlib).

The district comes from --district-id or config/districts.json (default_district_id).
Paths (database, raw cache, reports) come from the district registry.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import html
import json
from pathlib import Path
import re
import secrets
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request

from foodyrec.paths import ROOT
from foodyrec.registry import load_registry
BASE = 'https://www.foody.vn'
# Parser label written to crawl_log. 'q9-public-1' rows in old logs come from the same parser.
VERSION = 'foody-public-2'


def default_district_id():
    return load_registry().default().district_id


def district_record(district_id=None):
    registry = load_registry()
    return registry.default() if district_id is None else registry.get(district_id)


def district_paths(district_id=None):
    """(database, exports, reports) for a district, resolved through the registry."""
    district = district_record(district_id)
    paths = district.paths(ROOT)
    return paths['database'], paths['exports'], paths['reports']


def district_url(district_id=None):
    district_id = default_district_id() if district_id is None else district_id
    return BASE + '/ho-chi-minh/dia-diem?' + urllib.parse.urlencode({'dtids': district_id})


def listing_url(district_id, page):
    query = urllib.parse.urlencode({'ds': 'Restaurant', 'vt': 'row', 'st': 1, 'dtids': district_id,
                                  'page': page, 'provinceId': 217, 'append': 'true'})
    return BASE + '/ho-chi-minh/dia-diem?' + query


def now():
    return datetime.now(timezone.utc).isoformat()


def embedded(text, name):
    match = re.search(r'\b' + re.escape(name) + r'\s*=\s*', text)
    if not match:
        raise ValueError(f'Missing embedded {name}; possible changed page/login/soft-404')
    return json.JSONDecoder().raw_decode(text[match.end():])[0]


def listing_items(items):
    """Foody nests actual branch venues under a top-level chain result."""
    for item in items:
        yield item
        yield from listing_items(item.get('SubItems') or [])


def date_value(value):
    match = re.search(r'/Date\((-?\d+)', value or '')
    if not match:
        return None
    try:
        parsed = datetime.fromtimestamp(int(match[1]) / 1000, timezone.utc)
        return parsed.isoformat() if 1990 <= parsed.year <= datetime.now(timezone.utc).year else None
    except (ValueError, OverflowError, OSError):
        return None


def price_range(raw_min, raw_max):
    """Keep invalid source prices unknown; never swap or invent a range."""
    def parse(value):
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError('boolean price')
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError('non-numeric price') from exc
        if not number.is_finite() or number < 0 or number != number.to_integral_value() or number > 9223372036854775807:
            raise ValueError('price outside nonnegative SQLite integer range')
        return int(number)
    try:
        minimum, maximum = parse(raw_min), parse(raw_max)
    except ValueError:
        return None, None, 'invalid_value'
    if minimum is not None and maximum is not None and minimum > maximum:
        return None, None, 'invalid_order'
    state = 'missing' if minimum is None and maximum is None else 'partial' if minimum is None or maximum is None else 'valid'
    return minimum, maximum, state


def key_fingerprint(key):
    """Non-reversible label of the user-hash key; equal labels mean user hashes are comparable."""
    return hashlib.sha256(b'foodyrec-user-hmac-key-fingerprint|' + key).hexdigest()[:16]


def record_crawl_event(district_id, event, **details):
    """Append one collection event to the district's own crawl_metadata.json."""
    record = district_record(district_id)
    path = record.path('crawl_metadata', ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {
        'district_id': record.district_id, 'district_name': record.name, 'data_source': record.data_source,
        'events': []}
    value['events'].append({'event': event, 'at': now(), **details})
    value['last_event'] = value['events'][-1]
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)
    return path


class Blocked(RuntimeError):
    pass


class DiscoveryIncomplete(ValueError):
    """Listing exhausted accessible pages, but venue work can still proceed."""


class SourceBusy(RuntimeError):
    """A temporary source error page returned even though HTTP status was 200."""


def response_issue(body):
    if not body.lstrip(b'\xef\xbb\xbf \r\n\t').startswith((b'<', b'{')):
        return None
    text = body.decode('utf-8-sig', errors='replace')
    title = re.search(r'<title[^>]*>(.*?)</title>', text, re.I | re.S)
    title = html.unescape(title[1]).strip().lower() if title else ''
    if 'system busy' in title or 'hệ thống web foody đang bận xử lý' in text.lower():
        return 'busy'
    if re.search(r'"message"\s*:\s*"nli"', text) or title == 'login':
        return 'login'
    if re.search(r'captcha|access denied|just a moment', title):
        return 'challenge'
    if 'không tìm thấy' in title or 'not found' in title:
        return 'not_found'
    return None


def check_response(body):
    issue = response_issue(body)
    if issue == 'busy':
        raise SourceBusy('Foody returned System Busy (HTTP 200). Retry later; saved progress is preserved.')
    if issue in ('login', 'challenge'):
        raise Blocked(f'Foody returned {issue}; normal login/access is required, no automatic bypass.')
    if issue == 'not_found':
        raise ValueError('Foody returned a not-found page (soft HTTP 200).')


class Crawler:
    @property
    def image_limit(self):
        return getattr(getattr(self, 'args', None), 'max_images_per_venue', 5)

    @property
    def district_id(self):
        value = getattr(getattr(self, 'args', None), 'district_id', None)
        return default_district_id() if value is None else value

    def district_paths(self):
        return district_record(self.district_id).paths(ROOT)

    def __init__(self, args):
        self.args = args
        self.data = ROOT / 'data'
        paths = self.district_paths()
        # Raw responses are content-addressed by URL; the registry decides whether a
        # district keeps a private cache (default) or a legacy shared folder.
        self.raw = paths['public_raw_cache']
        self.raw.mkdir(parents=True, exist_ok=True)
        self.db_path = paths['database']
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.db_path)
        self.db.executescript((ROOT / 'schema.sql').read_text(encoding='utf-8'))
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS crawl_queue(url TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'pending', error TEXT);
            CREATE TABLE IF NOT EXISTS venue_crawl(venue_id TEXT PRIMARY KEY, expected_reviews INTEGER, fetched_reviews INTEGER, review_status TEXT, is_active INTEGER, restaurant_status INTEGER);
            CREATE TABLE IF NOT EXISTS discovery(page INTEGER PRIMARY KEY, item_count INTEGER, total_reported INTEGER, status TEXT);
            CREATE TABLE IF NOT EXISTS review_details(review_id TEXT PRIMARY KEY, title TEXT, expected_images INTEGER);
        ''')
        keyfile = self.data / '.user_hmac_key'
        if not keyfile.exists():
            if self.db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0]:
                raise RuntimeError('HMAC key missing but reviews exist. Restore key before resuming.')
            keyfile.write_bytes(secrets.token_bytes(32))
        self.key = keyfile.read_bytes()
        self.key_fingerprint = key_fingerprint(self.key)
        self.last_request = 0
        # Seed only from actual previously observed response files.
        for metadata in (self.data / 'probe').glob('*.json'):
            record = json.loads(metadata.read_text(encoding='utf-8'))
            if not isinstance(record, dict) or 'path' not in record or 'url' not in record:
                continue
            source = ROOT / record['path']
            target = self.raw / (hashlib.sha256(record['url'].encode()).hexdigest() + '.body')
            if source.exists() and not target.exists():
                target.write_bytes(source.read_bytes())

    def log(self, url, status, path, detail='', code=None):
        self.db.execute('INSERT INTO crawl_log(source_url,collected_at,http_status,parser_version,raw_path,status,detail) VALUES (?,?,?,?,?,?,?)',
                        (url, now(), code, VERSION, str(path) if path else None, status, detail))
        self.db.commit()

    def cached_body(self, path, url):
        if not path.exists():
            return None
        body = path.read_bytes()
        issue = response_issue(body)
        if issue is None:
            return body
        folder = self.data / 'diagnostics/cache_errors'
        folder.mkdir(parents=True, exist_ok=True)
        archived = folder / (path.stem + '.' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '.body')
        path.replace(archived)
        self.log(url, 'invalid_cache_archived', archived, issue)
        return None

    def fetch(self, url):
        host = urllib.parse.urlparse(url).hostname or ''
        if host != 'www.foody.vn' and not host.endswith('.img.susercontent.com'):
            raise ValueError(f'Unapproved source host: {host}')
        path = self.raw / (hashlib.sha256(url.encode()).hexdigest() + '.body')
        cached = self.cached_body(path, url)
        if cached is not None:
            return cached
        for attempt in range(3):
            time.sleep(max(0, self.args.delay - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            try:
                request = urllib.request.Request(url, headers={
                    'User-Agent': 'AcademicFoodRec/0.1 (public-data research)',
                    'Referer': district_url(self.district_id),
                    'X-Requested-With': 'XMLHttpRequest' if '/__get/' in url or 'append=true' in url else 'AcademicFoodRec',
                })
                with urllib.request.urlopen(request, timeout=40) as response:
                    body = response.read()
                    if 'login' in response.url.lower() or 'dang-nhap' in response.url.lower():
                        raise Blocked('Login redirect; stopped without bypass')
                    check_response(body)
                    path.write_bytes(body)
                    self.log(url, 'fetched', path, code=response.status)
                    return body
            except urllib.error.HTTPError as exc:
                self.log(url, 'http_error', None, str(exc), exc.code)
                if exc.code in (401, 403, 429):
                    raise Blocked(f'HTTP {exc.code}; resume later, no bypass') from exc
                if exc.code < 500:
                    raise
            except urllib.error.URLError as exc:
                self.log(url, 'network_error', None, str(exc))
            except SourceBusy as exc:
                self.log(url, 'source_busy', None, str(exc), 200)
                if attempt == 2:
                    raise
            if attempt < 2:
                time.sleep(3 * 2**attempt)
        raise RuntimeError('Three failed requests: ' + url)

    def json_fetch(self, url):
        text = self.fetch(url).decode('utf-8-sig')
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            check_response(text.encode('utf-8'))
            try:
                value = embedded(text, 'jsonData')
            except ValueError as exc:
                raise ValueError(f'Expected JSON/jsonData, but Foody returned a different page. URL: {url}') from exc
        if not isinstance(value, dict):
            raise ValueError(f'Expected a JSON object from Foody. URL: {url}')
        if value.get('message') == 'nli':
            raise Blocked('Foody requires login for further pagination; no bypass')
        return value

    def listing_url(self, page):
        return listing_url(self.district_id, page)

    def discover(self, start_page=1):
        signatures = set()
        # Compare the first resumed response with the last saved page, without HTTP replay.
        if start_page > 1 and hasattr(self, 'raw'):
            previous = self.raw / (hashlib.sha256(self.listing_url(start_page - 1).encode()).hexdigest() + '.body')
            if previous.is_file():
                try:
                    saved = json.loads(previous.read_bytes())
                    signatures.add(tuple(sorted(str(v.get('Id')) for v in saved['searchItems'])))
                except (ValueError, KeyError, TypeError):
                    pass
        for page in range(start_page, self.args.max_pages + 1):
            url = self.listing_url(page)
            value = self.json_fetch(url)
            if 'searchItems' not in value:
                raise ValueError('Listing missing searchItems')
            items = value['searchItems']
            signature = tuple(sorted(str(v.get('Id')) for v in items))
            if items and signature in signatures:
                detail = (f'Pagination repeats at requested page {page}; '
                          f'Foody returned {value.get("searchUrl", "unknown page")}. '
                          'Discovery remains incomplete; process the existing venue queue.')
                self.db.execute('INSERT OR REPLACE INTO discovery VALUES (?,?,?,?)',
                                (page, len(items), value.get('totalResult'), 'incomplete_repeated_page'))
                self.db.commit()
                raise DiscoveryIncomplete(detail)
            signatures.add(signature)
            for item in listing_items(items):
                if item.get('DistrictId') != self.district_id or not item.get('DetailUrl'):
                    continue
                self.db.execute('INSERT OR IGNORE INTO crawl_queue(url) VALUES (?)',
                                (urllib.parse.urljoin(BASE, item['DetailUrl']),))
            self.db.execute('INSERT OR REPLACE INTO discovery VALUES (?,?,?,?)',
                            (page, len(items), value.get('totalResult'), 'nonempty' if items else 'end'))
            self.db.commit()
            print(f'Listing page={page} items={len(items)} total={value.get("totalResult")}', flush=True)
            if not items:
                return
        raise DiscoveryIncomplete('Reached --max-pages; discovery incomplete')

    def image(self, venue_id, url, origin='unknown', review_id=None, uploaded_at=None):
        if not url or not url.startswith('https://'):
            return
        image_id = hashlib.sha256((venue_id + '|' + url).encode()).hexdigest()
        self.db.execute('INSERT OR IGNORE INTO images(image_id,venue_id,source_url,origin,review_id,uploaded_at,collected_at) VALUES (?,?,?,?,?,?,?)',
                        (image_id, venue_id, url, origin, review_id, uploaded_at, now()))

    def reviews(self, venue_id, payload):
        for review in payload.get('Items') or []:
            user = (review.get('Owner') or {}).get('Id')
            rid = review.get('Id')
            if not user or not rid or review.get('Type') != 1 or review.get('IsDraft'):
                continue
            if review.get('ResId') and str(review['ResId']) != venue_id:
                raise ValueError('Review belongs to another venue')
            user_hash = hmac.new(self.key, str(user).encode(), hashlib.sha256).hexdigest()
            rating = review.get('AvgRating')
            rating = float(rating) if rating is not None and 0 <= float(rating) <= 10 else None
            reviewed_at = date_value(review.get('CreatedDate'))
            self.db.execute('INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?,?,?)',
                            (str(rid), user_hash, venue_id, rating, html.unescape(review.get('Description') or ''),
                             reviewed_at, urllib.parse.urljoin(BASE, review.get('Url') or ''), now()))
            self.db.execute('INSERT OR REPLACE INTO review_details VALUES (?,?,?)',
                            (str(rid), html.unescape(review.get('Title') or ''), review.get('TotalPictures')))
            for picture in review.get('Pictures') or []:
                self.image(venue_id, picture.get('Url'), 'review', str(rid), reviewed_at)
        self.db.commit()

    def initial_reviews(self, text, data):
        if re.search(r'\binitDataReviews\s*=', text):
            # A malformed assignment is a parser error, not evidence of zero reviews.
            return embedded(text, 'initDataReviews')
        if data.get('TotalReview') == 0:
            # Foody omits the review widget for actual zero-review venues.
            return {'Items': [], 'Total': 0, 'LastId': None, 'Count': 10}
        query = urllib.parse.urlencode({'ResId': data['RestaurantID'], 'LastId': '', 'Count': 10,
                                      'Type': 1, 'fromOwner': '', 'isLatest': 'true', 'HasPicture': '', 'ExcludeIds': ''})
        payload = self.json_fetch(BASE + '/__get/Review/ResLoadMore?' + query)
        if not isinstance(payload.get('Items'), list) or not isinstance(payload.get('Total'), (int, float)):
            raise ValueError('Missing embedded reviews and unexpected review API response; cannot assume zero reviews')
        return payload

    def venue(self, url):
        text = self.fetch(url).decode('utf-8-sig')
        data = embedded(text, 'initData')
        if data.get('DistrictID') != self.district_id:
            return 'outside_district'
        vid = str(data['RestaurantID'])
        categories = data.get('LstCategory') or []
        cafe = any(c.get('Id') == 2 for c in categories)
        food = any(c.get('CategoryGroupKey') == 'food' and c.get('Id') != 2 for c in categories)
        if not cafe and not food:
            # CategoryGroupKey may be absent: known food categories from the page must be verified, not guessed.
            food = any(c.get('Name') in ('Quán ăn', 'Nhà hàng', 'Ăn vặt/vỉa hè', 'Tiệm bánh', 'Ăn chay', 'Buffet', 'Quán nhậu') for c in categories)
        if not cafe and not food:
            return 'excluded_category'
        category = 'both' if cafe and food else 'cafe' if cafe else 'food'
        price_min, price_max, price_status = price_range(data.get('PriceMin'), data.get('PriceMax'))
        self.db.execute('INSERT INTO venues VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(venue_id) DO UPDATE SET name=excluded.name,address=excluded.address,category=excluded.category,description=excluded.description,price_min_vnd=excluded.price_min_vnd,price_max_vnd=excluded.price_max_vnd,collected_at=excluded.collected_at',
                        (vid, data['Name'], data['Address'], data.get('District') or f'Foody district {self.district_id}', 'foody_legacy_district', category,
                         html.unescape(data.get('MetaDescription') or ''), price_min, price_max, url, now()))
        self.db.execute('INSERT OR REPLACE INTO venue_price_observations VALUES (?,?,?,?,?,?)',
                        (vid, json.dumps(data.get('PriceMin')), json.dumps(data.get('PriceMax')), price_status, url, now()))
        if price_status.startswith('invalid_'):
            self.log(url, 'invalid_price', None, f'{price_status}; normalized range is NULL; original values preserved')
            print(f'Venue {vid}: invalid source price ({price_status}); saved as unknown.', flush=True)
        self.image(vid, (data.get('PictureModel') or {}).get('FullSizeImageUrl'))
        payload = self.initial_reviews(text, data)
        self.reviews(vid, payload)
        cursors = set()
        status = 'complete'
        target = max(data.get('TotalReview') or 0, payload.get('Total') or 0)
        while target > self.db.execute('SELECT COUNT(*) FROM reviews WHERE venue_id=?', (vid,)).fetchone()[0]:
            cursor = payload.get('LastId')
            if cursor is None or str(cursor) in cursors:
                status = 'incomplete_cursor'
                break
            cursors.add(str(cursor))
            query = urllib.parse.urlencode({'ResId': vid, 'LastId': cursor, 'Count': payload.get('Count') or 10,
                                          'Type': 1, 'fromOwner': '', 'isLatest': 'true', 'HasPicture': '', 'ExcludeIds': ''})
            payload = self.json_fetch(BASE + '/__get/Review/ResLoadMore?' + query)
            if not payload.get('Items'):
                status = 'incomplete_empty_page'
                break
            self.reviews(vid, payload)
            target = max(target, payload.get('Total') or 0)
        fetched = self.db.execute('SELECT COUNT(*) FROM reviews WHERE venue_id=?', (vid,)).fetchone()[0]
        expected = data.get('TotalReview')
        if expected is not None and fetched < expected and status == 'complete':
            status = 'incomplete_total_mismatch'
        self.db.execute('INSERT OR REPLACE INTO venue_crawl VALUES (?,?,?,?,?,?)',
                        (vid, expected, fetched, status, int(not data.get('IsInactive', False)), data.get('RestaurantStatus')))
        self.db.commit()
        print(f'Venue {vid}: reviews={fetched}/{expected} {status}', flush=True)
        return status

    def download_images(self):
        groups = defaultdict(list)
        for row in self.db.execute('''SELECT image_id,venue_id,source_url,local_path,sha256 FROM images
                                     ORDER BY venue_id, CASE WHEN origin='review' THEN 0 ELSE 1 END, image_id'''):
            groups[row[1]].append(row)
        for index, (vid, rows) in enumerate(groups.items(), 1):
            selected, hashes = set(), set()
            for _, _, url, local, digest in rows:
                if local and (ROOT / local).is_file():
                    selected.add(url.split('@')[0])
                    if digest:
                        hashes.add(digest)
            for iid, _, url, local, _ in rows:
                if len(selected) >= self.image_limit:
                    break
                canonical = url.split('@')[0]
                if canonical in selected:
                    continue
                try:
                    body = self.fetch(url)
                    valid = body.startswith(b'\xff\xd8\xff') or body.startswith(b'\x89PNG') or (body.startswith(b'RIFF') and body[8:12] == b'WEBP')
                    if not valid:
                        self.log(url, 'image_invalid', None, 'Unsupported image bytes')
                        continue
                    digest = hashlib.sha256(body).hexdigest()
                    if digest in hashes:
                        self.log(url, 'image_duplicate', None, f'Duplicate content for venue {vid}; no extra file selected')
                        continue
                    folder = self.data / 'images'
                    folder.mkdir(exist_ok=True)
                    path = folder / (iid + '.img')
                    path.write_bytes(body)
                    self.db.execute('UPDATE images SET local_path=?,sha256=? WHERE image_id=?',
                                    (str(path.relative_to(ROOT)), digest, iid))
                    self.db.commit()
                    selected.add(canonical)
                    hashes.add(digest)
                except (urllib.error.HTTPError, ValueError, RuntimeError) as exc:
                    if isinstance(exc, Blocked):
                        raise
                    self.log(url, 'image_error', None, str(exc))
            print(f'Images venue {vid}: {len(selected)}/{self.image_limit} selected; venues {index}/{len(groups)}', flush=True)

    def run(self):
        record_crawl_event(self.district_id, 'public_crawl_started', parser_version=VERSION,
                           user_key_fingerprint=self.key_fingerprint, raw_cache=str(self.raw))
        try:
            self._run()
        finally:
            record_crawl_event(self.district_id, 'public_crawl_stopped',
                               queue=dict(self.db.execute('SELECT status,COUNT(*) FROM crawl_queue GROUP BY status')))

    def _run(self):
        discovery_error = None
        if not self.args.skip_discovery:
            try:
                self.discover()
            except (Blocked, ValueError, RuntimeError, urllib.error.HTTPError) as exc:
                discovery_error = str(exc)
                self.log(BASE + '/ho-chi-minh/dia-diem', 'discovery_incomplete', None, discovery_error)
                print('Discovery incomplete: ' + discovery_error, flush=True)
                if isinstance(exc, Blocked) and 'HTTP' in str(exc):
                    return
        for (url,) in self.db.execute("SELECT url FROM crawl_queue WHERE status != 'complete' AND status NOT IN ('excluded_category','outside_district') ORDER BY rowid").fetchall():
            try:
                status = self.venue(url)
                self.db.execute('UPDATE crawl_queue SET status=?,error=NULL WHERE url=?', (status, url))
                self.db.commit()
            except Blocked as exc:
                self.log(url, 'blocked', None, str(exc))
                print(str(exc), flush=True)
                return
            except (ValueError, KeyError, RuntimeError, urllib.error.HTTPError, sqlite3.IntegrityError) as exc:
                self.db.rollback()
                self.db.execute("UPDATE crawl_queue SET status='error',error=? WHERE url=?", (str(exc), url))
                self.db.commit()
                self.log(url, 'parse_or_fetch_error', None, str(exc))
                print(f'Failed {url}: {exc}', flush=True)
        if self.args.download_images:
            self.download_images()
        print('Run finished; inspect discovery/queue/venue_crawl for completeness.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--district-id', type=int, help='Foody district ID in TP.HCM (default: registry default_district_id).')
    parser.add_argument('--allow-unregistered', action='store_true', help='Crawl a district that is not in config/districts.json.')
    parser.add_argument('--max-images-per-venue', type=int, default=5, help='Maximum downloaded images per venue (default: 5).')
    parser.add_argument('--delay', type=float, default=3.0)
    parser.add_argument('--max-pages', type=int, default=10000)
    parser.add_argument('--skip-discovery', action='store_true')
    parser.add_argument('--download-images', action='store_true')
    args = parser.parse_args()
    if args.district_id is None:
        args.district_id = default_district_id()
    if args.max_images_per_venue < 1:
        parser.error('max-images-per-venue must be positive')
    if args.district_id <= 0:
        parser.error('district-id must be positive')
    if args.delay < 3 or args.max_pages < 1:
        parser.error('delay must be >=3 seconds; max-pages must be positive')
    record = district_record(args.district_id)
    if not record.registered and not args.allow_unregistered:
        parser.error(f'District {args.district_id} is not registered in config/districts.json (use --allow-unregistered to override).')
    if record.status == 'legacy_unavailable':
        parser.error(f'District {args.district_id} is marked legacy_unavailable in the registry; refusing to create a new database.')
    Crawler(args).run()
