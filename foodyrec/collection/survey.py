"""Comparable, resumable Foody pilot; never writes training databases.

Only observed reviews become interactions. Raw responses stay in ignored data/.
An anonymous sample is a lower bound, not a complete district census.
"""
import argparse
import copy
from collections import Counter, defaultdict
import hashlib
import hmac
import html
import json
from pathlib import Path
import random
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

from foodyrec.analysis.audit import core
from foodyrec.collection.foody import BASE, ROOT, Blocked, SourceBusy, check_response, date_value, embedded, now, price_range

DISTRICTS = {1: 'Quận 1', 5: 'Quận 3', 11: 'Quận 9', 12: 'Quận 10', 15: 'Bình Thạnh', 17: 'Phú Nhuận', 693: 'TP. Thủ Đức'}


def flatten(items):
    for item in items:
        yield item
        yield from flatten(item.get('SubItems') or [])


def category(categories):
    cafe = any(c.get('Id') == 2 for c in categories)
    food = any(c.get('CategoryGroupKey') == 'food' and c.get('Id') != 2 or
               c.get('Name') in ('Quán ăn', 'Nhà hàng', 'Ăn vặt/vỉa hè', 'Tiệm bánh', 'Ăn chay', 'Buffet', 'Quán nhậu') for c in categories)
    return 'both' if cafe and food else 'cafe' if cafe else 'food' if food else 'unknown'


def select_sample(items, limit):
    # Equal food/cafe quotas when available, two review-count strata per group.
    groups = defaultdict(list)
    for item in items:
        c = category(item.get('Categories') or [])
        if c != 'unknown':
            groups['cafe' if c in ('cafe', 'both') else 'food'].append(item)
    strata = []
    rng = random.Random(300)
    for group in ('food', 'cafe'):
        ranked = sorted(groups[group], key=lambda x: (-(x.get('TotalReview') or 0), str(x['Id'])))
        half = (len(ranked) + 1) // 2
        for part in (ranked[:half], ranked[half:]):
            rng.shuffle(part)
            strata.append(part)
    chosen = []
    while len(chosen) < limit and any(strata):
        for part in strata:
            if part and len(chosen) < limit:
                chosen.append(part.pop())
    return chosen


class Transport:
    def __init__(self, folder, delay, context=None):
        self.folder, self.delay, self.context, self.last = folder, delay, context, 0
        folder.mkdir(parents=True, exist_ok=True)

    def get(self, url):
        path = self.folder / (hashlib.sha256(url.encode()).hexdigest() + '.body')
        if path.exists():
            body = path.read_bytes()
            check_response(body)
            return body
        for attempt in range(3):
            time.sleep(max(0, self.delay - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            try:
                headers = {'User-Agent': 'AcademicFoodRec/0.1 (public-data research)',
                           'Referer': BASE + '/ho-chi-minh', 'X-Requested-With': 'XMLHttpRequest'}
                if self.context:
                    response = self.context.request.get(url, headers=headers, timeout=45000, max_redirects=0)
                    try:
                        if response.status in (401, 403, 429) or 300 <= response.status < 400:
                            raise Blocked(f'HTTP {response.status}; login/access required')
                        if response.status >= 500:
                            raise SourceBusy(f'HTTP {response.status}')
                        if response.status >= 400:
                            raise ValueError(f'HTTP {response.status}')
                        body = response.body()
                    finally:
                        response.dispose()
                else:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
                        if 'login' in response.url.lower():
                            raise Blocked('Login redirect')
                        body = response.read()
                check_response(body)
                path.write_bytes(body)
                return body
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403, 429):
                    raise Blocked(f'HTTP {exc.code}; stop without bypass') from exc
                if exc.code < 500 or attempt == 2:
                    raise
            except (SourceBusy, urllib.error.URLError):
                if attempt == 2:
                    raise
            print(f'Temporary source error, retry {attempt + 2}/3', flush=True)
            time.sleep(5 * (attempt + 1))
        raise RuntimeError('No response')

    def json(self, url):
        text = self.get(url).decode('utf-8-sig')
        try:
            value = json.loads(text)
        except ValueError:
            value = embedded(text, 'jsonData')
        if not isinstance(value, dict):
            raise ValueError('Expected object')
        if value.get('message') == 'nli':
            raise Blocked('Login required')
        return value


def read_venue(transport, item, district_id, key, pages):
    url = urllib.parse.urljoin(BASE, item['DetailUrl'])
    text = transport.get(url).decode('utf-8-sig')
    data = embedded(text, 'initData')
    vid = str(data['RestaurantID'])
    if data.get('DistrictID') != district_id or vid != str(item['Id']):
        raise ValueError('Source identity/district mismatch')
    result = {'venue_id': vid, 'district_id': district_id, 'name': data['Name'], 'url': url,
              'category': category(data.get('LstCategory') or []), 'source_review_count': data.get('TotalReview'),
              'price_status': price_range(data.get('PriceMin'), data.get('PriceMax'))[2],
              'description': data.get('MetaDescription') or '', 'categories': data.get('LstCategory') or [],
              'cuisines': data.get('Cuisines') or [], 'cover_url': (data.get('PictureModel') or {}).get('FullSizeImageUrl'),
              'is_inactive_raw': data.get('IsInactive'), 'restaurant_status_raw': data.get('RestaurantStatus'),
              'observed_at': now(), 'reviews': []}
    if data.get('TotalReview') == 0:
        result.update(review_status='complete_zero', endpoint_totals=[])
        return result
    payload = embedded(text, 'initDataReviews')
    reviews, cursors, totals = {}, set(), []
    status = 'sample_page_limit'
    for index in range(pages + 1):
        if not isinstance(payload.get('Items'), list):
            raise ValueError('Invalid review payload')
        totals.append(payload.get('Total'))
        for r in payload['Items']:
            owner = (r.get('Owner') or {}).get('Id')
            if not owner or not r.get('Id') or r.get('Type') != 1 or r.get('IsDraft'):
                continue
            if r.get('ResId') and str(r['ResId']) != vid:
                raise ValueError('Review venue mismatch')
            rating = r.get('AvgRating')
            try:
                rating = float(rating) if rating is not None else None
            except (TypeError, ValueError):
                rating = None
            if rating is not None and not 0 <= rating <= 10:
                rating = None
            reviews[str(r['Id'])] = {
                'review_id': str(r['Id']), 'venue_id': vid,
                'user_hash': hmac.new(key, str(owner).encode(), hashlib.sha256).hexdigest(),
                'rating': rating, 'text': r.get('Description') or '', 'reviewed_at': date_value(r.get('CreatedDate')),
                'image_urls': [p['Url'] for p in r.get('Pictures') or [] if p.get('Url')]}
        if len(reviews) >= (data.get('TotalReview') or 0):
            status = 'complete'; break
        if not payload['Items']:
            status = 'incomplete_empty'; break
        cursor = payload.get('LastId')
        if cursor is None or str(cursor) in cursors:
            status = 'incomplete_cursor'; break
        cursors.add(str(cursor))
        if index == pages:
            break
        query = urllib.parse.urlencode({'ResId': vid, 'LastId': cursor, 'Count': payload.get('Count') or 10,
                                        'Type': 1, 'fromOwner': '', 'isLatest': 'true', 'HasPicture': '', 'ExcludeIds': ''})
        try:
            payload = transport.json(BASE + '/__get/Review/ResLoadMore?' + query)
        except Blocked as exc:
            # Login needed is recorded as a partial pilot; HTTP access denials stop the run.
            if 'HTTP' in str(exc):
                raise
            status = 'login_required'; break
    result.update(reviews=list(reviews.values()), review_status=status, endpoint_totals=totals)
    return result


def summarize(venues):
    rows = [r for v in venues for r in v['reviews']]
    # Latest dated review per pair; deterministic ID tie-break. Unknown dates never guessed.
    latest = {}
    for r in rows:
        pair = (r['user_hash'], r['venue_id'])
        old = latest.get(pair)
        if old is None or (r['reviewed_at'] or '', r['review_id']) > (old['reviewed_at'] or '', old['review_id']):
            latest[pair] = r
    all_edges = set(latest)
    normalized_text = Counter(' '.join(html.unescape(r['text']).lower().split()) for r in rows)
    out = {'venues': len(venues), 'reviews': len(rows), 'users': len({u for u, _ in all_edges}),
           'pairs': len(all_edges), 'categories': dict(Counter(v['category'] for v in venues)),
           'review_status': dict(Counter(v['review_status'] for v in venues)),
           'source_review_count_sum': sum(v['source_review_count'] or 0 for v in venues),
           'endpoint_total_below_page_total': sum(any(t is not None and t < (v['source_review_count'] or 0) for t in v['endpoint_totals']) for v in venues),
           'reviews_missing_rating': sum(r['rating'] is None for r in rows),
           'reviews_missing_time': sum(not r['reviewed_at'] for r in rows),
           'reviews_missing_text': sum(not r['text'].strip() for r in rows),
           'extra_repeated_normalized_text': sum(n - 1 for text, n in normalized_text.items() if text and n > 1),
           'reviews_normalized_text_under_20_chars': sum(len(' '.join(html.unescape(r['text']).split())) < 20 for r in rows),
           'extra_reviews_same_user_venue': len(rows) - len(all_edges),
           'review_years': dict(sorted(Counter(r['reviewed_at'][:4] for r in rows if r['reviewed_at']).items())),
           'source_inactive_flags_uninterpreted': dict(Counter(str(v.get('is_inactive_raw')) for v in venues)),
           'source_restaurant_status_uninterpreted': dict(Counter(str(v.get('restaurant_status_raw')) for v in venues)),
           'venues_valid_price': sum(v['price_status'] == 'valid' for v in venues),
           'venues_non_address_description': sum(bool(v['description'].strip()) and not v['description'].lstrip().startswith('Địa chỉ:') for v in venues),
           'venues_with_cuisines': sum(bool(v['cuisines']) for v in venues),
           'venues_with_review_image_url': sum(any(r['image_urls'] for r in v['reviews']) for v in venues),
           'thresholds': {}}
    for label, threshold in [('observed', None), ('rating_ge_7', 7)]:
        edges = {p for p, r in latest.items() if threshold is None or r['rating'] is not None and r['rating'] >= threshold}
        degrees = Counter(u for u, _ in edges)
        histories = defaultdict(list)
        for p in edges:
            r = latest[p]
            if r['reviewed_at']:
                histories[p[0]].append(r)
        train, holdout = set(), []
        eligible = 0
        for u, history in histories.items():
            history.sort(key=lambda r: (r['reviewed_at'], r['review_id']))
            if len(history) >= 5:
                eligible += 1
                train.update(r['venue_id'] for r in history[:-2])
                holdout.append((history[-2]['venue_id'], history[-1]['venue_id']))
            else:
                train.update(r['venue_id'] for r in history)
        out['thresholds'][label] = {
            'pairs': len(edges), 'users_ge_2': sum(n >= 2 for n in degrees.values()),
            'users_ge_3': sum(n >= 3 for n in degrees.values()), 'users_ge_5': sum(n >= 5 for n in degrees.values()),
            'core_5_3': core(edges, 5, 3), 'core_5_5': core(edges, 5, 5),
            'dated_users_3train_1val_1test': eligible,
            'warm_item_eval_users': sum(a in train and b in train for a, b in holdout)}
    return out


def save_report(out, results, args):
    report = {'generated_at': now(), 'arguments': vars(args), 'districts': results,
              'limitations': ['Bounded pilot, not all venues or all reviews on Foody.',
                'Popular search ranking, fixed-seed food/cafe and review-count strata; not a representative random sample of a district.',
                'Same request budget does not guarantee equal actual review counts. Missing data is not a zero interaction.',
                'User overlap and retained cores are lower bounds. A failed small pilot does not prove the whole district is unusable.',
                'Image URL coverage is not valid downloaded/decoded image coverage.',
                'Split diagnostic is per-user temporal leave-two-out, not a global-time evaluation or a trained-model result.',
                'Latest observed review defines a pair; an unseen later review can change the label.']}
    report_name = getattr(args, 'report_name', 'district_survey')
    observation_file = ROOT / 'data/survey' / (report_name + '_observations.json')
    observation_file.parent.mkdir(parents=True, exist_ok=True)
    observation_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    public_report = copy.deepcopy(report)
    public_report['observation_file'] = str(observation_file.relative_to(ROOT))
    for district in public_report['districts']:
        district['venues'] = [{k: v for k, v in venue.items() if k not in ('reviews', 'description')}
                              | {'observed_reviews': len(venue['reviews'])} for venue in district['venues']]
    (out / (report_name + '.json')).write_text(json.dumps(public_report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# Khảo sát khu vực Foody', f"Thời điểm: {report['generated_at']}",
             'Mẫu thực thu có giới hạn; không phải toàn bộ dữ liệu Foody. Nhãn quận theo nguồn, không suy ra địa giới hành chính hiện tại.',
             '| Khu vực | Tổng listing nguồn | Quán mẫu | Review thực | User | User ≥3/≥5 quán | User ≥5 quán điểm ≥7 | Core 5/3 (user/item/pair) |',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for d in results:
        s = d['summary']; a = s['thresholds']['observed']; p = s['thresholds']['rating_ge_7']; c = p['core_5_3']
        lines.append(f"| {d['name']} ({d['id']}) | {d.get('listing_total')} | {s['venues']} | {s['reviews']} | {s['users']} | {a['users_ge_3']}/{a['users_ge_5']} | {p['users_ge_5']} | {c['users']}/{c['items']}/{c['pairs']} |")
    lines += ['', '## Giới hạn', *['- ' + x for x in report['limitations']], '',
              '## Cổng quyết định trước huấn luyện',
              '- Mục tiêu quản lý, không phải định luật: ≥100 user đánh giá được, ≥100 quán, ≥2.000 cặp trong tập giữ lại. Báo cả observed và điểm ≥7, không đổi nhãn chỉ để đạt ngưỡng.',
              '- Xác minh tải đủ review trong mẫu, ID xuyên quán, giá/ngày, ảnh tải và giải mã được. Không lấy tổng đếm nguồn làm số bản ghi thực.',
              '- Chỉ metadata + review train được tạo đặc trưng; ảnh gắn held-out review không được lọt vào feature. BM3 gốc dùng văn bản metadata, dùng review là điều chỉnh cần ghi rõ.',
              '- BM3 gốc có ảnh + text cho từng item; thiếu modality cần thiết kế riêng và cùng catalog giữa baseline, không giả định code gốc tự xử lý.',
              '- Python 3.12 hiện tại không tương thích nguyên bộ pin Python 3.7/PyTorch 1.11 của repo gốc. Cần môi trường mới và smoke test sau khi dữ liệu đạt; chưa cài/hạ phiên bản môi trường đang dùng.',
              '- Chưa có kết quả huấn luyện hoặc benchmark tốc độ; GPU, pretrained tiếng Việt, tải ảnh, split và chống leakage còn phải kiểm chứng.']
    (out / (report_name + '.md')).write_text('\n\n'.join(lines[:3]) + '\n\n' + '\n'.join(lines[3:]) + '\n', encoding='utf-8')


def run(args, context=None):
    folder = ROOT / 'data/survey'
    folder.mkdir(parents=True, exist_ok=True)
    keyfile = ROOT / 'data/.user_hmac_key'
    if not keyfile.exists():
        # Do not create a replacement key in a nonempty collection.
        if list((ROOT / 'data').rglob('*.sqlite')):
            raise RuntimeError('Existing database without HMAC key; restore the original key')
        keyfile.write_bytes(secrets.token_bytes(32))
    key = keyfile.read_bytes()
    mode = 'authenticated' if context else 'anonymous'
    transport = Transport(folder / ('raw_' + mode), args.delay, context)
    out = ROOT / 'reports/surveys'
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for did in args.district_ids:
        items, listing_error, total = {}, None, None
        signatures = set()
        for page in range(1, args.listing_pages + 1):
            query = urllib.parse.urlencode({'ds': 'Restaurant', 'vt': 'row', 'st': 1, 'dtids': did,
                                            'page': page, 'provinceId': 217, 'append': 'true'})
            try:
                value = transport.json(BASE + '/ho-chi-minh/dia-diem?' + query)
                if not isinstance(value.get('searchItems'), list):
                    raise ValueError('Listing missing searchItems')
                total = value.get('totalResult')
                signature = tuple(str(x['Id']) for x in value['searchItems'])
                if signature in signatures:
                    listing_error = 'repeated_page'; break
                signatures.add(signature)
                for item in flatten(value['searchItems']):
                    if item.get('DistrictId') == did and item.get('DetailUrl'):
                        items[str(item['Id'])] = item
            except Blocked as exc:
                if 'HTTP' in str(exc):
                    raise
                listing_error = str(exc); break
        sample = select_sample(list(items.values()), args.venues_per_district)
        district = {'id': did, 'name': DISTRICTS.get(did, str(did)), 'listing_total': total,
                    'listing_error': listing_error, 'candidate_venues': len(items),
                    'selected_ids': [str(i['Id']) for i in sample], 'errors': [], 'venues': []}
        results.append(district)
        for index, item in enumerate(sample, 1):
            try:
                v = read_venue(transport, item, did, key, args.review_pages)
                district['venues'].append(v)
                print(f"{district['name']} {index}/{len(sample)}: {v['venue_id']} reviews={len(v['reviews'])}/{v['source_review_count']} {v['review_status']}", flush=True)
            except Blocked:
                raise
            except (ValueError, KeyError, urllib.error.URLError, SourceBusy) as exc:
                district['errors'].append({'venue_id': str(item['Id']), 'error': str(exc)})
                print(f"Venue {item['Id']}: {type(exc).__name__}: {exc}", flush=True)
            district['summary'] = summarize(district['venues'])
            save_report(out, results, args)
        district['summary'] = summarize(district['venues'])
        save_report(out, results, args)
        print(json.dumps({'district': district['name'], 'summary': district['summary']}, ensure_ascii=False), flush=True)
    print(f'Saved reports/surveys/{args.report_name}.md and .json; training databases unchanged.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--district-ids', nargs='+', type=int, default=[1, 5, 11, 12, 15, 17])
    parser.add_argument('--venues-per-district', type=int, default=12)
    parser.add_argument('--listing-pages', type=int, default=3)
    parser.add_argument('--review-pages', type=int, default=2, help='Additional review requests after embedded first page; 9 usually probes 100 reviews.')
    parser.add_argument('--delay', type=float, default=3)
    parser.add_argument('--login', action='store_true')
    parser.add_argument('--report-name', default='district_survey', help='Report basename, e.g. district_survey_expanded; raw cache is shared.')
    args = parser.parse_args()
    if args.delay < 3 or min(args.venues_per_district, args.listing_pages, *args.district_ids) < 1 or args.review_pages < 0:
        parser.error('delay >=3; positive IDs/sample/pages; review-pages >=0')
    if not args.report_name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.report_name):
        parser.error('report-name must contain only letters, numbers, underscore or hyphen')
    if args.login:
        from playwright.sync_api import sync_playwright
        from foodyrec.collection.authenticated import single_worker
        with single_worker(), sync_playwright() as pw:
            browser = pw.chromium.launch(headless=False)
            try:
                context = browser.new_context(locale='vi-VN')
                page = context.new_page()
                page.goto(BASE + '/ho-chi-minh', wait_until='domcontentloaded')
                input('Dang nhap Foody, quay ve Foody, roi nhan Enter tai terminal: ')
                run(args, context)
            finally:
                browser.close()
    else:
        run(args)


if __name__ == '__main__':
    main()
