"""Basic EDA from a consistent read-only SQLite snapshot; stdlib only."""
from collections import Counter, defaultdict
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import statistics

from foodyrec.analysis.audit import core
from foodyrec.collection.foody import district_paths, district_record

from foodyrec.paths import ROOT


def describe(values):
    values = sorted(values)
    if not values:
        return {'min': None, 'median': None, 'mean': None, 'p90': None, 'max': None}
    return {'min': values[0], 'median': statistics.median(values),
            'mean': round(statistics.mean(values), 3),
            'p90': values[min(len(values)-1, int((len(values)-1)*0.9))], 'max': values[-1]}


def table(headers, rows):
    def cell(value):
        return str(value).replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |'] +
                     ['| ' + ' | '.join(cell(x) for x in row) + ' |' for row in rows])


def percentage(n, total):
    return f'{n:,} ({n/total:.1%})' if total else '0 (N/A)'


def main(district_id=None):
    district = district_record(district_id)
    district_id = district.district_id
    db_path, _, out = district_paths(district_id)
    if not db_path.is_file():
        raise SystemExit(f'No database for district {district_id} ({district.name}): {db_path}')
    with sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        venues = [dict(r) for r in db.execute('SELECT * FROM venues')]
        reviews = [dict(r) for r in db.execute('SELECT * FROM reviews')]
        images = [dict(r) for r in db.execute('SELECT * FROM images')]
        queue = dict(db.execute('SELECT status,COUNT(*) FROM crawl_queue GROUP BY status'))
        gallery = dict(db.execute('SELECT status,COUNT(*) FROM gallery_crawl GROUP BY status'))
        active = dict(db.execute('SELECT is_active,COUNT(*) FROM venue_crawl GROUP BY is_active'))
        price_flags = dict(db.execute('SELECT status,COUNT(*) FROM venue_price_observations GROUP BY status'))
        discovery = [dict(r) for r in db.execute('SELECT * FROM discovery ORDER BY page')]
        db.rollback()
    # Vietnam's current report time is UTC+7; no external tzdata is required.
    stamp = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')
    user_items, item_users = defaultdict(set), defaultdict(set)
    positive = set()
    for r in reviews:
        user_items[r['user_id_hash']].add(r['venue_id'])
        item_users[r['venue_id']].add(r['user_id_hash'])
        if r['rating'] is not None and r['rating'] >= 7:
            positive.add((r['user_id_hash'], r['venue_id']))
    positive_users = Counter(u for u, _ in positive)
    pairs = {(u, i) for u, items in user_items.items() for i in items}
    venue_ids = {v['venue_id'] for v in venues}
    image_venues = {im['venue_id'] for im in images}
    text_lengths = [len((r['text'] or '').strip()) for r in reviews]
    rating_values = [r['rating'] for r in reviews if r['rating'] is not None]
    years = Counter(r['reviewed_at'][:4] for r in reviews if r['reviewed_at'])
    review_counts = Counter(r['venue_id'] for r in reviews)
    ratings = Counter('<5' if r < 5 else '5–<7' if r < 7 else '7–<9' if r < 9 else '9–10' for r in rating_values)
    missing = {
        'Mô tả trống': sum(not (v['description'] or '').strip() for v in venues),
        'Thiếu một/hai đầu khoảng giá': sum(v['price_min_vnd'] is None or v['price_max_vnd'] is None for v in venues),
        'Quán chưa có URL ảnh': len(venue_ids - image_venues),
        'Review thiếu điểm': sum(r['rating'] is None for r in reviews),
        'Review thiếu thời gian': sum(not r['reviewed_at'] for r in reviews),
        'Review nội dung trống': sum(not (r['text'] or '').strip() for r in reviews),
    }
    on_disk = sum(bool(im['local_path']) and (ROOT / im['local_path']).is_file() for im in images)
    density = len(pairs) / (len(user_items)*len(venues)) if user_items and venues else 0
    rated_density = len(pairs)/(len(user_items)*len(item_users)) if user_items and item_users else 0
    core_stats = {f'user{u}_item{i}': core(positive, u, i) for u,i in [(3,2),(5,3),(5,5)]}
    user_hist = Counter('1' if len(x)==1 else '2' if len(x)==2 else '3–4' if len(x)<5 else '5–9' if len(x)<10 else '10+' for x in user_items.values())
    stats = {'snapshot_at': stamp, 'venues': len(venues), 'reviews': len(reviews), 'users': len(user_items),
             'distinct_user_item_pairs': len(pairs), 'extra_reviews_same_pair': len(reviews)-len(pairs),
             'venues_with_reviews': len(item_users), 'venues_without_reviews': len(venue_ids-set(item_users)),
             'image_urls': len(images), 'image_files_exist': on_disk,
             'interaction_density_full_catalog': density, 'interaction_density_rated_items': rated_density,
             'user_distinct_items': describe([len(x) for x in user_items.values()]),
             'venue_review_counts_including_zero': describe([review_counts[v['venue_id']] for v in venues]),
             'rating': describe(rating_values), 'review_text_characters': describe(text_lengths),
             'users_with_at_least_5_items': sum(len(x)>=5 for x in user_items.values()),
             'positive_pairs_rating_at_least_7_any_review': len(positive),
             'positive_users_with_at_least_5_items': sum(n>=5 for n in positive_users.values()),
             'positive_cores': core_stats, 'missing': missing, 'category_counts': dict(Counter(v['category'] for v in venues)),
             'queue': queue, 'gallery_status': gallery, 'source_active_flags': active, 'price_status': price_flags,
             'review_year_counts': dict(sorted(years.items())), 'rating_bins': dict(ratings),
             'discovery_reached_end': any(r['status']=='end' for r in discovery),
             'review_time_min': min((r['reviewed_at'] for r in reviews if r['reviewed_at']), default=None),
             'review_time_max': max((r['reviewed_at'] for r in reviews if r['reviewed_at']), default=None)}
    top = sorted(venues, key=lambda v: review_counts[v['venue_id']], reverse=True)[:10]
    top10_share = sum(review_counts[v['venue_id']] for v in top)/len(reviews) if reviews else 0
    enough = core_stats['user5_item3']['users'] >= 200 and core_stats['user5_item3']['pairs'] >= 2000
    parts = [
        f'# EDA cơ bản — dữ liệu Foody, district ID {district_id} ({district.name})',
        f'Snapshot: **{stamp}**. Bảng này chỉ mô tả dữ liệu đã thu, theo nhãn địa lý của Foody. Không suy rộng thành toàn bộ quận.',
        '## 1. Quy mô',
        table(['Chỉ số', 'Giá trị'], [
            ['Quán', f'{len(venues):,}'], ['Review', f'{len(reviews):,}'], ['Người dùng ẩn danh', f'{len(user_items):,}'],
            ['Cặp user–quán phân biệt', f'{len(pairs):,}'], ['Review bổ sung trên cùng cặp (không tự coi là lỗi trùng)', f'{len(reviews)-len(pairs):,}'],
            ['Quán có review', percentage(len(item_users), len(venues))], ['Quán chưa có review', percentage(len(venue_ids-set(item_users)), len(venues))],
            ['URL ảnh / file ảnh thực sự có trên đĩa', f'{len(images):,} / {on_disk:,}'],
            ['Mật độ user–item: toàn danh mục / chỉ quán có review', f'{density:.4%} / {rated_density:.4%}']]),
        '## 2. Loại hình và dữ liệu thiếu',
        table(['Loại hình', 'Số quán'], sorted(stats['category_counts'].items())),
        table(['Trường hợp', 'Số lượng (tỷ lệ)'], [(k, percentage(v, len(reviews) if k.startswith('Review') else len(venues))) for k,v in missing.items()]),
        f'Trạng thái giá gốc: `{price_flags}`; bảng kiểm tra giá mới chỉ phủ {sum(price_flags.values())}/{len(venues)} quán do được thêm sau đợt crawl đầu. Flag hoạt động theo nguồn (1=còn hoạt động, 0=ngừng): `{active}`; chưa kiểm chứng thực tế. Nếu toàn bộ đều bị gắn ngừng hoạt động, cần đối chiếu ý nghĩa trường nguồn/template trước khi dùng để loại quán khỏi demo. Mô tả có thể là SEO, có dữ liệu không đồng nghĩa nội dung giàu thông tin.',
        '## 3. Mức độ tương tác — yếu tố quyết định cho CF',
        table(['Số quán phân biệt/người dùng', 'Số người'], [(k,user_hist[k]) for k in ['1','2','3–4','5–9','10+']]),
        f"Số quán/người dùng: **{stats['user_distinct_items']}**. Số review/quán (gồm quán 0 review): **{stats['venue_review_counts_including_zero']}**.",
        f"Người dùng có ≥5 quán bất kỳ: **{stats['users_with_at_least_5_items']:,}**; có ≥5 quán dương tính (điểm ≥7): **{stats['positive_users_with_at_least_5_items']:,}**.",
        table(['Core dương tính (lọc lặp đến hội tụ)', 'Users', 'Items', 'Cặp'], [(k,v['users'],v['items'],v['pairs']) for k,v in core_stats.items()]),
        'Dương tính ở EDA tính một cặp nếu có bất kỳ review ≥7. Đây là thống kê thăm dò; trước train phải chốt cách gộp review lặp và split. Chưa chia train/validation/test nên số user trên chưa phải số user đánh giá hợp lệ.',
        '## 4. Điểm, thời gian và nội dung',
        f"Điểm (0–10): **{stats['rating']}**. Độ dài nội dung theo ký tự: **{stats['review_text_characters']}**.",
        table(['Khoảng điểm', 'Số review'], [(k,ratings[k]) for k in ['<5','5–<7','7–<9','9–10']]),
        f"Thời gian review: `{stats['review_time_min']}` → `{stats['review_time_max']}` (UTC). Ngày crawl không thay cho ngày review.",
        table(['Năm review', 'Số lượng'], sorted(years.items())),
        '## 5. Quán có nhiều review nhất',
        table(['Quán', 'Loại', 'Review', 'User phân biệt'], [(v['name'],v['category'],review_counts[v['venue_id']],len(item_users[v['venue_id']])) for v in top]),
        f'Top 10 quán chiếm **{top10_share:.1%}** số review đã thu. Thứ tự crawl và giới hạn truy cập có thể làm mẫu lệch về quán phổ biến.',
        '## 6. Độ đầy đủ và nhận xét sơ bộ',
        f"Queue: `{queue}`. Gallery: `{gallery}`. Discovery đã chạm trang cuối rỗng: **{stats['discovery_reached_end']}**. Các lần trước nguồn đã trả trang 50 cho yêu cầu trang 51; không coi danh sách này là đầy đủ.",
        ('- Core user≥5/item≥3 đạt ngưỡng thăm dò đã đề ra; vẫn phải kiểm tra lượng dữ liệu còn lại sau split trước khi huấn luyện.' if enough else '- Core user≥5/item≥3 chưa đạt ngưỡng thăm dò 200 user và 2.000 cặp. Chưa nên khẳng định đủ cho so sánh CF/BPR/LGMRec.'),
        '- Giữ quán 0 review cho danh mục và content-based/cold-start; không thêm tương tác giả hoặc xem thiếu review là điểm 0.',
        '- Dùng cặp user–quán phân biệt để phân tích độ thưa; nhiều review từ cùng user tại một quán không tạo thêm độ phủ giữa các quán.',
        '- Rà soát spam, review lặp nội dung, giá bất thường và chất lượng ảnh. Số file ảnh có trên đĩa chưa xác nhận giải mã được hoặc không trùng nội dung.',
        '- Review và ảnh gắn review chỉ được tạo đặc trưng từ train. Metadata hiện tại là snapshot hồi cứu, cần ghi rõ giới hạn thời gian.',
        f'\nTái tạo: `run.cmd eda --district-id {district_id}`. Mã chỉ dùng thư viện chuẩn; không sửa database hay tạo interaction.'
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / 'eda_basic.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
    (out / 'eda_basic.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:stats[k] for k in ['venues','reviews','users','distinct_user_item_pairs','venues_without_reviews','users_with_at_least_5_items','positive_users_with_at_least_5_items','interaction_density_full_catalog','positive_cores','rating']},ensure_ascii=False,indent=2))
    print(f'Saved {out / "eda_basic.md"} and {out / "eda_basic.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--district-id', type=int, help='Default: registry default_district_id.')
    main(parser.parse_args().district_id)
