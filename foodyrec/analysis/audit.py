"""Audit real observations. Gate thresholds are planning heuristics, not guarantees."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


def core(edges, min_user, min_item):
    edges = set(edges)
    while edges:
        users = Counter(u for u, _ in edges)
        items = Counter(i for _, i in edges)
        kept = {(u, i) for u, i in edges if users[u] >= min_user and items[i] >= min_item}
        if kept == edges:
            break
        edges = kept
    return {'users': len({u for u, _ in edges}), 'items': len({i for _, i in edges}), 'pairs': len(edges)}


def audit(db, threshold):
    groups = defaultdict(list)
    for row in db.execute('SELECT venue_id, district_source, boundary_version, description, price_min_vnd, price_max_vnd FROM venues'):
        groups[(row[1], row[2])].append(row)
    result = []
    for (district, boundary), venues in sorted(groups.items()):
        ids = {v[0] for v in venues}
        rows = [r for r in db.execute('SELECT user_id_hash, venue_id, rating, reviewed_at FROM reviews') if r[1] in ids]
        all_pairs = {(u, i) for u, i, _, _ in rows}
        positive = {(u, i) for u, i, rating, _ in rows if rating is not None and rating >= threshold}
        counts = Counter(u for u, _ in positive)
        retained = core(positive, 5, 3)
        img_ids = {r[0] for r in db.execute('SELECT DISTINCT venue_id FROM images')}
        result.append({
            'district_source': district, 'boundary_version': boundary,
            'venues': len(ids), 'reviews': len(rows), 'distinct_pairs': len(all_pairs),
            'duplicate_user_item_reviews': len(rows) - len(all_pairs),
            'users': len({u for u, _ in all_pairs}), 'positive_pairs': len(positive),
            'users_with_3_positive_items': sum(n >= 3 for n in counts.values()),
            'users_with_5_positive_items': sum(n >= 5 for n in counts.values()),
            'users_with_10_positive_items': sum(n >= 10 for n in counts.values()),
            'positive_density': len(positive) / (len(counts) * len(ids)) if counts else 0,
            'rating_coverage': sum(r[2] is not None for r in rows) / len(rows) if rows else 0,
            'time_coverage': sum(bool(r[3]) for r in rows) / len(rows) if rows else 0,
            'description_coverage': sum(bool(v[3]) for v in venues) / len(ids),
            'price_coverage': sum(v[4] is not None and v[5] is not None for v in venues) / len(ids),
            'image_url_coverage': len(ids & img_ids) / len(ids),
            'core_user5_item3': retained,
            'pilot_gate': 'candidate_for_full_collection' if retained['users'] >= 200 and retained['items'] >= 100 and retained['pairs'] >= 2000 else 'expand_pilot_or_reconsider_scope',
        })
    return {'status': 'observations_present' if result else 'no_data',
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'positive_threshold': threshold,
            'caveat': 'Pilot only; duplicate pairs use any-positive for audit, not final training labels. Full-data and split checks are still required.',
            'districts': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--positive-threshold', type=float, default=7.0)
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error('Database not found; run init_db.py first.')
    if not 0 <= args.positive_threshold <= 10:
        parser.error('Threshold must be in [0, 10].')
    with sqlite3.connect(args.db.resolve().as_uri() + '?mode=ro', uri=True) as db:
        report = audit(db, args.positive_threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"{report['status']}: {args.out}")
