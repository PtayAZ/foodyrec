"""Display-only venue context for the demo: review highlights, rating summary, local photos.

Nothing here feeds a model or changes a ranking. Reviews are read from the collected district
databases (read-only) and carry no author. Photos are limited to files already downloaded to
data/model_images, so the demo makes no network request.
"""
import base64
from collections import defaultdict
import hashlib
import io
from pathlib import Path
import sqlite3

from foodyrec.paths import ROOT
from foodyrec.serving.photo_kinds import load_kinds

LIKED_FROM = 7      # same threshold as the positive label of the District 10 dataset
DISLIKED_BELOW = 5
PHOTO_ORDER = {'dish': 0, 'place': 1, None: 2, 'menu': 3, 'person': 4}
MIN_TEXT = 40       # shorter reviews say too little to quote


def _connect(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def _pick(reviews, best):
    """Highest/lowest rating; ties go to a comfortable reading length, then to the newest review."""
    sign = -1 if best else 1
    by_date = sorted(reviews, key=lambda r: r['date'], reverse=True)
    return min(by_date, key=lambda r: (sign * r['rating'], abs(min(len(r['text']), 1200) - 260) // 120))


def summarize(reviews):
    """reviews: dicts with rating, text, date. A rating of 0 is Foody's 'not scored', so it is left out."""
    rated = [r for r in reviews if r['rating']]
    if not rated:
        return {'count': 0, 'average': None, 'liked': 0, 'disliked': 0, 'highest': None, 'lowest': None}
    quotable = [r for r in rated if len(r['text']) >= MIN_TEXT]
    highest = _pick(quotable, True) if quotable else None
    lowest = _pick(quotable, False) if quotable else None
    if lowest is not None and lowest['rating'] >= highest['rating']:
        lowest = None  # one review, or every review gave the same score
    return {'count': len(rated), 'average': sum(r['rating'] for r in rated) / len(rated),
            'liked': sum(r['rating'] >= LIKED_FROM for r in rated),
            'disliked': sum(r['rating'] < DISLIKED_BELOW for r in rated),
            'highest': highest, 'lowest': lowest}


def local_photos(rows, folder, limit, kinds=None):
    """rows: (review_id, url). Dishes and rooms lead, people come last; then one photo per review first."""
    kinds = kinds or {}
    first, rest, seen = [], [], set()
    for review_id, url in rows:
        path = folder / (hashlib.sha256(url.encode()).hexdigest() + '.img')
        if path.is_file():
            (rest if review_id in seen else first).append(str(path))
            seen.add(review_id)
    ordered = list(dict.fromkeys(first + rest))
    return sorted(ordered, key=lambda p: PHOTO_ORDER[kinds.get(Path(p).name)])[:limit]


def venue_details(databases, venue_ids, photos=4, root=None):
    """{venue_id: summary + 'photos'} for the given venues; a missing database is simply skipped."""
    ids = [str(v) for v in venue_ids]
    marks = ','.join('?' * len(ids))
    reviews, images = defaultdict(dict), defaultdict(dict)
    for path in databases:
        if not ids or not path.is_file():
            continue
        db = _connect(path)
        try:
            for review_id, venue, rating, text, date in db.execute(
                    f'SELECT review_id, venue_id, rating, text, reviewed_at FROM reviews WHERE venue_id IN ({marks})', ids):
                reviews[venue][review_id] = {'rating': rating, 'text': (text or '').strip(), 'date': date or ''}
            for review_id, venue, url in db.execute(
                    f'SELECT review_id, venue_id, source_url FROM images WHERE venue_id IN ({marks})', ids):
                images[venue][url] = review_id
        finally:
            db.close()
    folder = (root or ROOT) / 'data' / 'model_images'
    kinds = load_kinds(root)
    return {v: summarize(list(reviews[v].values()))
            | {'photos': local_photos([(r, u) for u, r in images[v].items()], folder, photos, kinds)} for v in ids}


def thumbnail(path, width, height):
    """Cropped JPEG as a data URI, or None when the file is not a readable image."""
    from PIL import Image, ImageOps
    try:
        with Image.open(path) as source:
            image = ImageOps.fit(ImageOps.exif_transpose(source).convert('RGB'), (width, height))
    except (OSError, ValueError):
        return None
    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()
