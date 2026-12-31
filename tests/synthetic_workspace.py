"""Isolated synthetic workspace for end-to-end tests (two small districts).

Everything lives in a temporary folder used as FOODYREC_ROOT, with its own
config/districts.json, HMAC key file and SQLite databases. All users, venues and
reviews are invented; nothing touches research data. Deliberate edge cases:
  * venue '9999' appears in both district databases (border venue) with a different description;
  * review 'r-shared' is stored in both databases (repeated crawl);
  * the same user hashes review in both districts (cross-district users);
  * one district can be extended later to check that dataset versions change.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = (CODE_ROOT / 'schema.sql').read_text(encoding='utf-8')
USERS = [hashlib.sha256(f'synthetic-user-{i}'.encode()).hexdigest() for i in range(18)]


def registry(default=12, districts=(12, 13)):
    names = {12: 'Quận 10 (synthetic)', 13: 'Quận 11 (synthetic)', 14: 'Quận mới (synthetic)'}
    return {'schema_version': 1, 'default_district_id': default,
            'defaults': json.loads((CODE_ROOT / 'config/districts.json').read_text(encoding='utf-8'))['defaults'],
            'districts': [{'district_id': d, 'name': names.get(d, f'D{d}'), 'status': 'collected'} for d in districts]}


def create_db(path, district_id, extra_reviews=0, seed=0):
    rng = random.Random(f'{district_id}:{seed}')
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    # Same auxiliary tables the crawlers create (foody.Crawler / authenticated.AuthCrawler).
    db.executescript('''
        CREATE TABLE IF NOT EXISTS crawl_queue(url TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'pending', error TEXT);
        CREATE TABLE IF NOT EXISTS venue_crawl(venue_id TEXT PRIMARY KEY, expected_reviews INTEGER, fetched_reviews INTEGER, review_status TEXT, is_active INTEGER, restaurant_status INTEGER);
        CREATE TABLE IF NOT EXISTS discovery(page INTEGER PRIMARY KEY, item_count INTEGER, total_reported INTEGER, status TEXT);
        CREATE TABLE IF NOT EXISTS review_details(review_id TEXT PRIMARY KEY, title TEXT, expected_images INTEGER);
        CREATE TABLE IF NOT EXISTS venue_details(venue_id TEXT PRIMARY KEY, latitude REAL, longitude REAL, categories_json TEXT, cuisines_json TEXT, expected_images INTEGER);
        CREATE TABLE IF NOT EXISTS gallery_crawl(venue_id TEXT PRIMARY KEY, expected_images INTEGER, observed_images INTEGER, status TEXT);
        CREATE TABLE IF NOT EXISTS image_details(image_id TEXT PRIMARY KEY, source_photo_id TEXT, title TEXT);''')
    db.execute("INSERT INTO discovery VALUES (1, 11, 11, 'nonempty')")
    venues = [f'{district_id}{j:03d}' for j in range(10)] + ['9999']
    for v in venues:
        description = 'Quán biên giới' + (' (bản quận 13)' if district_id == 13 and v == '9999' else '')
        db.execute('INSERT INTO venues VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                   (v, f'Quán {v}', f'{v} Đường Tổng Hợp', f'District {district_id}', 'synthetic', 'food',
                    description if v == '9999' else f'Món ngon {v}', 20000, 60000,
                    f'https://www.foody.vn/ho-chi-minh/synthetic-{v}', f'2026-10-0{1 + district_id % 2}T00:00:00+00:00'))
        db.execute('INSERT INTO crawl_queue VALUES (?,?,NULL)', (f'https://www.foody.vn/ho-chi-minh/synthetic-{v}', 'complete'))
        db.execute('INSERT INTO venue_crawl VALUES (?,?,?,?,?,?)', (v, None, None, 'complete', 1, 1))
        db.execute("INSERT INTO venue_price_observations VALUES (?,?,?,?,?,?)", (v, '20000', '60000', 'valid', 'synthetic', '2026-10-01'))
    users = USERS[:14] if district_id == 12 else USERS[6:]
    day = 0
    for u in users:
        for v in rng.sample(venues[:-1], 7):
            day += 1
            rating = rng.choice([8.0, 9.0, 10.0, 8.5, 3.0])
            rid = f'r{district_id}-{u[:8]}-{v}'
            db.execute('INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?)',
                       (rid, u, v, rating, f'Nhận xét {rid}', f'2024-{1 + day % 12:02d}-{1 + day % 27:02d}T10:00:00+07:00',
                        f'https://www.foody.vn/review/{rid}', '2026-10-01T00:00:00+00:00'))
            url = f'https://images.example.invalid/{rid}.jpg'
            db.execute('INSERT INTO images(image_id,venue_id,source_url,origin,review_id,uploaded_at,collected_at) VALUES (?,?,?,?,?,?,?)',
                       (hashlib.sha256(f'{v}|{url}'.encode()).hexdigest(), v, url, 'review', rid, None, '2026-10-01T00:00:00+00:00'))
    # Border venue: enough users so it survives the 5-core in each district.
    for u in users[:6]:
        rid = f'r{district_id}-{u[:8]}-9999'
        db.execute('INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?)',
                   (rid, u, '9999', 9.0, 'Nhận xét quán biên giới', '2024-06-01T10:00:00+07:00',
                    f'https://www.foody.vn/review/{rid}', '2026-10-01T00:00:00+00:00'))
    # The same Foody review (same review ID, same content) captured by both district crawls.
    db.execute('INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?)',
               ('r-shared', USERS[13], '9999', 8.0, 'Review trùng giữa hai lần crawl', '2024-07-01T10:00:00+07:00',
                'https://www.foody.vn/review/r-shared', '2026-10-01T00:00:00+00:00'))
    for i in range(extra_reviews):
        u, v = USERS[(i * 5) % len(USERS)], venues[i % 10]
        db.execute('INSERT OR IGNORE INTO reviews VALUES (?,?,?,?,?,?,?,?)',
                   (f'extra-{district_id}-{i}', u, v, 9.0, 'Review mới', '2025-01-01T10:00:00+07:00',
                    f'https://www.foody.vn/review/extra-{i}', '2026-11-01T00:00:00+00:00'))
    db.commit()
    db.close()


def build(root, districts=(12, 13)):
    root = Path(root)
    (root / 'config').mkdir(parents=True, exist_ok=True)
    (root / 'config/districts.json').write_text(json.dumps(registry(districts=districts), ensure_ascii=False, indent=2), encoding='utf-8')
    (root / 'config/encoders.json').write_text((CODE_ROOT / 'config/encoders.json').read_text(encoding='utf-8'), encoding='utf-8')
    (root / 'data').mkdir(exist_ok=True)
    (root / 'data/.user_hmac_key').write_bytes(b'synthetic-test-key-not-for-research-data')
    for d in districts:
        create_db(root / f'data/districts/{d}/foody.sqlite', d)
    return root


def cli(root, *args, check=True):
    env = dict(os.environ, FOODYREC_ROOT=str(root), PYTHONIOENCODING='utf-8')
    env.pop('FOODYREC_REGISTRY', None)
    result = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'foodyrec', *map(str, args)], cwd=CODE_ROOT, env=env,
                            capture_output=True, text=True, encoding='utf-8')
    if check and result.returncode:
        raise AssertionError(f'foodyrec {" ".join(map(str, args))} failed ({result.returncode}):\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}')
    return result


def pointer(root, scope_dir, protocol='static'):
    return Path(root) / json.loads((Path(root) / scope_dir / f'prepared_{protocol}.json').read_text(encoding='utf-8'))['dataset']


def write_features(root, dataset, images_per_item=5, missing=(), dim=(16, 12), seed=0):
    """Synthetic frozen-feature folder with a correct manifest (not real encoder output)."""
    import numpy as np
    from foodyrec.data.prepare import digest
    dataset = Path(dataset)
    tag = dataset.name if dataset.parent.name.isdigit() else dataset.parent.name + '_' + dataset.name
    folder = Path(root) / 'artifacts' / f'features_{tag}_i{images_per_item}'
    folder.mkdir(parents=True, exist_ok=True)
    items = json.loads((dataset / 'id_maps.json').read_text(encoding='utf-8'))['items']
    rng = np.random.default_rng(seed)
    text = rng.normal(size=(len(items), dim[0])).astype('float32')
    image = rng.normal(size=(len(items), dim[1])).astype('float32')
    mask = np.ones(len(items), dtype=bool)
    for i in missing:
        mask[i] = False
        image[i] = 0
    text /= np.linalg.norm(text, axis=1, keepdims=True)
    norms = np.linalg.norm(image, axis=1, keepdims=True)
    image = np.divide(image, norms, out=np.zeros_like(image), where=norms > 0)
    np.save(folder / 'text.npy', text, allow_pickle=False)
    np.save(folder / 'image.npy', image, allow_pickle=False)
    np.save(folder / 'image_mask.npy', mask, allow_pickle=False)
    (folder / 'download_manifest.json').write_text('{"synthetic": true}\n', encoding='utf-8')
    manifest = {'dataset_manifest_sha256': digest(dataset / 'manifest.json'), 'item_order_sha256': digest(dataset / 'id_maps.json'),
                'text_model': 'synthetic', 'image_model': 'synthetic', 'text_prefix': 'query: ',
                'images_per_item_requested': images_per_item, 'missing_image_items': int((~mask).sum()),
                'missing_image_policy': 'mask' if missing else 'fail',
                'artifact_sha256': {n: digest(folder / n) for n in ['text.npy', 'image.npy', 'image_mask.npy', 'download_manifest.json']}}
    (folder / 'feature_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return folder
