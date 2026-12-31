"""Xuất demo thành trang tĩnh trong web-demo/site (Netlify không chạy được Streamlit).

Chạy:  .venv-models/Scripts/python.exe web-demo/build.py
Chỉ xuất 4 hồ sơ mẫu, không xuất lịch sử người dùng khác. Không đọc test.jsonl.
Khách mới: trình duyệt tính lại đúng Recommender.guest_scores từ ma trận quán-quán đã gộp.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageOps
from foodyrec.registry import load_registry
from foodyrec.scope import Scope
from foodyrec.serving.photo_kinds import load_kinds
from foodyrec.serving.recommender import Recommender
from foodyrec.serving.sample_profiles import sample_profiles
from foodyrec.serving.venue_details import venue_details

HIDDEN = {17}
PRIVATE = re.compile(r'(?:\+?84|0)(?:[ .-]?\d){8,10}|[\w.+-]+@[\w-]+(?:\.[\w-]+)+')  # số điện thoại, email
NAMES = {'tmlp': 'TMLP', 'bm3': 'BM3', 'bpr': 'BPR-MF', 'graph': 'Graph 3 bước', 'embedding': 'Cosine nội dung',
         'popularity': 'Độ phổ biến'}
HERE = Path(__file__).parent
SITE = HERE / 'site'
if SITE.exists():
    shutil.rmtree(SITE)
(SITE / 'img').mkdir(parents=True)

registry = load_registry()
scope = Scope((1, 5, 12, 17), 'multi')
rec = Recommender(scope, 'static', scope.dataset_folder('static'))
shown = [i for i, ids in enumerate(rec.item_districts) if not ids or set(ids) - HIDDEN]
at = {item: k for k, item in enumerate(shown)}
details = {}
databases = [Path(registry.get(d).path('database')) for d in rec.districts()]
ids = [str(rec.items[i]['venue_id']) for i in shown]
for start in range(0, len(ids), 400):
    details |= venue_details(databases, ids[start:start + 400], photos=8)
kinds = load_kinds()


def quote(review):
    if not review:
        return None
    text = PRIVATE.sub('[đã ẩn]', ' '.join(review['text'].split()))
    if len(text) > 220:
        text = text[:220].rsplit(' ', 1)[0].rstrip(' ,.;:') + '…'
    date = review['date']
    return [review['rating'], f'{date[5:7]}/{date[:4]}' if len(date) >= 7 else '', text]


def save(job):
    source, target, size = job
    try:
        with Image.open(source) as im:
            ImageOps.fit(ImageOps.exif_transpose(im).convert('RGB'), size).save(target, 'WEBP', quality=72)
        return True
    except (OSError, ValueError):
        return False


venues, jobs = [], []
for k, i in enumerate(shown):
    v, d = rec.items[i], details[str(rec.items[i]['venue_id'])]
    photos = [p for p in d['photos'] if kinds.get(Path(p).name) != 'person'][:4]
    for n, p in enumerate(photos):
        jobs.append((p, SITE / 'img' / f'{k}-{n}.webp', (480, 360) if n == 0 else (200, 150)))
    venues.append({'n': v.get('name') or 'Quán chưa có tên', 'a': v.get('address') or 'Chưa có địa chỉ', 'c': v.get('category'),
                   'd': [x for x in rec.item_districts[i] if x not in HIDDEN], 'p': [v.get('price_min_vnd'), v.get('price_max_vnd')],
                   'u': v.get('source_url') or '', 'r': [d['count'], d['average'] and round(d['average'], 4), d['liked'], d['disliked']],
                   'h': quote(d['highest']), 'l': quote(d['lowest']), 'i': len(photos)})
with ThreadPoolExecutor(6) as pool:
    bad = [str(j[1].name) for j, ok in zip(jobs, pool.map(save, jobs)) if not ok]
if bad:
    raise SystemExit(f'Ảnh lỗi: {bad[:5]}')

models = {}
for option in rec.models():
    if option['model'] not in models and (option['model'] != 'tmlp' or '[full]' in option['label']):
        models[option['model']] = option
hidden_venues = {str(rec.items[i]['venue_id']) for i in range(rec.n_items) if i not in at}
keep = lambda v: str(v['venue_id']) not in hidden_venues  # noqa: E731
profiles = []
for s in sample_profiles([v.get('name') for v in rec.items], rec.train_history):
    past = [i for i in dict.fromkeys([*s['matches'], *sorted(rec.history[s['user']])]) if i in at]
    ranks = {m: [at[r['item_id']] for r in rec.recommend(s['user'], models[m]['key'], rec.n_items, keep=keep)['items']]
             for m in NAMES}
    profiles.append({'label': s['label'], 'history': [at[i] for i in past], 'ranks': ranks})

# Nửa trên của ma trận quán-quán: tổng 1/(số quán của người dùng) và số người đánh giá chung.
n = len(shown)
weight, people = np.zeros((n, n)), np.zeros((n, n), np.int32)
for items in rec.train_history.values():
    mine = np.array([at[i] for i in items if i in at], dtype=int)
    weight[np.ix_(mine, mine)] += 1 / len(items)
    people[np.ix_(mine, mine)] += 1
rows, cols = np.nonzero(np.triu(people))
(SITE / 'graph.bin').write_bytes(np.bincount(rows, minlength=n).astype('<u4').tobytes() + weight[rows, cols].astype('<f4').tobytes()
                                 + cols.astype('<u2').tobytes() + people[rows, cols].astype('<u2').tobytes())
data = {'venues': venues, 'districts': {d: registry.get(d).name for d in rec.districts() if d not in HIDDEN},
        'models': NAMES, 'profiles': profiles, 'degree': [len(rec.train_users[i]) for i in shown], 'pairs': len(rows)}
(SITE / 'data.json').write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
for f in ('index.html', 'style.css', 'app.js', '_headers', 'robots.txt'):
    shutil.copy(HERE / 'src' / f, SITE / f)

# Đáp án của bản Python để đối chiếu với trình duyệt.
rng = np.random.default_rng(1)
cases = []
for size in (1, 2, 3, 5, 8):
    for _ in range(8):
        liked = sorted(int(x) for x in rng.choice(n, size, replace=False))
        result = rec.recommend(None, 'popularity', 30, liked_items=[shown[k] for k in liked], keep=keep)
        cases.append({'liked': liked, 'top': [at[r['item_id']] for r in result['items']]})
(HERE / 'expected.json').write_text(json.dumps(cases), encoding='utf-8')
size = sum(f.stat().st_size for f in SITE.rglob('*') if f.is_file())
print(f'{n} quán, {len(jobs)} ảnh, {len(rows)} cặp quán, {len(profiles)} hồ sơ, {size / 1e6:.1f} MB')
