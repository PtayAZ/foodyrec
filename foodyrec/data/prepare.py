"""Freeze, clean and split actual observations; stdlib only, source SQLite read-only.

Scopes (see foodyrec.scope):
  MODE A  --district-id 12              one district (historical layout, unchanged IDs)
  MODE B  --district-ids 12,13          a combined dataset of selected districts
  MODE C  --all-districts               every registry district with status collected/locked

Every dataset version is immutable and content-addressed: its folder name is a hash
of the source tables and the preparation config, so changed source data always
yields a new version and old versions stay readable.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import random
import sqlite3
import unicodedata

from foodyrec.collection.foody import ROOT, district_paths, key_fingerprint
from foodyrec.registry import load_registry
from foodyrec.scope import Scope, add_scope_arguments, scope_from_args

VERSION = 'prepare-1'              # single district; unchanged so existing dataset IDs stay valid
MULTI_VERSION = 'prepare-multi-1'  # combined districts with explicit identity mapping


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def clean_text(value):
    return ' '.join(unicodedata.normalize('NFKC', html.unescape(value or '')).split())


def utc(value):
    if not value:
        return None
    try:
        t = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return t.astimezone(timezone.utc).isoformat() if t.tzinfo else None
    except (ValueError, TypeError):
        return None


def clean_pairs(reviews, venue_ids):
    """First observed review with valid rating/date anchors a pair; no future relabeling."""
    groups, flags = defaultdict(list), Counter()
    for raw in reviews:
        r = dict(raw)
        if r['venue_id'] not in venue_ids or not r['user_id_hash']:
            raise ValueError('Orphan venue or missing user identity')
        r['text'] = clean_text(r.get('text'))
        r['reviewed_at'] = utc(r.get('reviewed_at'))
        r['rating'] = float(r['rating']) if r['rating'] is not None else None
        if r['rating'] is None or not 0 <= r['rating'] <= 10:
            flags['invalid_or_missing_rating'] += 1
            continue
        if r['reviewed_at'] is None:
            flags['missing_or_invalid_time'] += 1
            continue
        groups[(r['user_id_hash'], r['venue_id'])].append(r)
    pairs = []
    for (user, item), rows in sorted(groups.items()):
        rows.sort(key=lambda r: (r['reviewed_at'], str(r['review_id'])))
        first = rows[0]
        pairs.append({'user_id_hash': user, 'venue_id': item, 'rating': first['rating'],
                      'reviewed_at': first['reviewed_at'], 'anchor_review_id': first['review_id'],
                      'observed_review_count': len(rows)})
        flags['additional_reviews_same_pair'] += len(rows) - 1
        flags['pairs_with_conflicting_ratings'] += len({r['rating'] for r in rows}) > 1
    return pairs, dict(flags)


def core_edges(edges, min_user=5, min_item=5):
    edges = set(edges)
    while edges:
        users = Counter(u for u, _ in edges)
        items = Counter(i for _, i in edges)
        kept = {(u, i) for u, i in edges if users[u] >= min_user and items[i] >= min_item}
        if kept == edges:
            break
        edges = kept
    return edges


def partition(pairs, threshold=7, protocol='static', seed=42, min_user=5, min_item=5, mmrec_split=False):
    positive = {(p['user_id_hash'], p['venue_id']) for p in pairs if p['rating'] >= threshold}
    notes = {'all_positive_pairs': len(positive), 'cutoffs_utc': None}
    if protocol == 'static':
        selected = core_edges(positive, min_user, min_item)
        notes['core_before_split'] = {'users': len({u for u, _ in selected}),
                                      'items': len({i for _, i in selected}), 'pairs': len(selected)}
        if not selected:
            raise ValueError('Empty selected core; cannot construct a ranking dataset')
        histories = defaultdict(list)
        for p in pairs:
            if (p['user_id_hash'], p['venue_id']) in selected:
                histories[p['user_id_hash']].append(p)
        assigned = {}
        for user, history in sorted(histories.items()):
            history.sort(key=lambda p: p['venue_id'])
            random.Random(f'{seed}:{user}').shuffle(history)
            n_val = max(1, int(len(history) * .1))
            n_test = max(1, int(len(history) * .1))
            if mmrec_split and len(history) >= 10:
                n_test = len(history) // 5 - n_val
            if len(history) - n_val - n_test < 3:
                raise ValueError('A selected user cannot retain 3 training positives')
            for index, p in enumerate(history):
                assigned[(user, p['venue_id'])] = 'validation' if index < n_val else 'test' if index < n_val + n_test else 'train'
        # Low-rated pairs are observed training history for masking, never synthetic negatives.
        cohort = set(histories)
        for p in pairs:
            key = p['user_id_hash'], p['venue_id']
            if key not in assigned:
                assigned[key] = 'train' if p['user_id_hash'] in cohort and p['rating'] < threshold else 'outside_cohort'
    else:
        stamps = sorted(p['reviewed_at'] for p in pairs)
        if len(stamps) < 10:
            raise ValueError('Too few dated pairs for temporal split')
        t1, t2 = stamps[int(len(stamps)*.8)], stamps[int(len(stamps)*.9)]
        if t1 >= t2:
            raise ValueError('Temporal quantiles collapse to the same timestamp')
        notes['cutoffs_utc'] = {'train_before': t1, 'test_from': t2}
        notes['core_before_split'] = None  # Never filter temporal train graph using future degrees.
        selected = positive
        assigned = {(p['user_id_hash'], p['venue_id']):
                    'train' if p['reviewed_at'] < t1 else 'validation' if p['reviewed_at'] < t2 else 'test' for p in pairs}
    for p in pairs:
        p['split'] = assigned[(p['user_id_hash'], p['venue_id'])]
        p['positive'] = (p['user_id_hash'], p['venue_id']) in selected
    return notes


def validate(pairs, feature_reviews, feature_images, train, val, test, catalog, protocol, cutoffs):
    ids = [r['review_id'] for r in feature_reviews]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate feature review IDs')
    pair_map = {(p['user_id_hash'], p['venue_id']): p for p in pairs}
    if len(pair_map) != len(pairs):
        raise ValueError('Repeated user-item pair')
    for r in feature_reviews:
        p = pair_map[(r['user_id_hash'], r['venue_id'])]
        if p['split'] != 'train' or r['venue_id'] not in catalog:
            raise ValueError('Held-out/outside-catalog review entered features')
        if protocol == 'temporal' and r['reviewed_at'] >= cutoffs['train_before']:
            raise ValueError('Future review entered temporal features')
    feature_ids = set(ids)
    if any(im['review_id'] not in feature_ids for im in feature_images):
        raise ValueError('Image without an eligible training review')
    sets = [{(r['user_id'], r['item_id']) for r in rows} for rows in (train, val, test)]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError('Pair overlap across splits')
    return {'pair_disjoint': True, 'review_features_train_only': True,
            'image_review_links_train_only': True, 'temporal_feature_cutoff_checked': protocol == 'temporal'}


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


# ---------------------------------------------------------------- source access

def read_tables(db_path):
    """One consistent read-only transaction over the observation tables (connection closed after)."""
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        venues = [dict(r) for r in db.execute('SELECT * FROM venues ORDER BY venue_id')]
        reviews = [dict(r) for r in db.execute('SELECT * FROM reviews ORDER BY review_id')]
        images = [dict(r) for r in db.execute('SELECT * FROM images ORDER BY image_id')]
        has_queue = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='crawl_queue'").fetchone()
        crawl_counts = dict(db.execute('SELECT status,COUNT(*) FROM crawl_queue GROUP BY status')) if has_queue else {}
        db.rollback()
    return venues, reviews, images, crawl_counts


def tables_hash(venues, reviews, images):
    return hashlib.sha256(json.dumps([venues, reviews, images], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def freeze_snapshot(source, snapshot_dir, expected_hash):
    """Back up the source only when a new dataset is built; reuse an identical snapshot.

    The backup is re-read and must hash to the same tables that were split. If a
    crawler changed the database meanwhile, the partial snapshot is discarded and
    preparation stops instead of mixing two states.
    """
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    index_path = snapshot_dir / 'index.json'
    index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.is_file() else {}
    known = index.get(expected_hash)
    if known and (snapshot_dir / known['file']).is_file() and digest(snapshot_dir / known['file']) == known['sha256']:
        return snapshot_dir / known['file']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    partial = snapshot_dir / (stamp + '.sqlite.partial')
    # closing(): sqlite3's own context manager commits but does not close (Windows keeps the file locked).
    with closing(sqlite3.connect(Path(source).resolve().as_uri() + '?mode=ro', uri=True)) as original:
        with closing(sqlite3.connect(partial)) as frozen:
            original.backup(frozen)
    frozen_hash = tables_hash(*read_tables(partial)[:3])
    if frozen_hash != expected_hash:
        partial.unlink()
        raise RuntimeError(f'Source database changed during preparation: {source}. Stop the crawler and retry.')
    snapshot = snapshot_dir / (stamp + '.sqlite')
    partial.replace(snapshot)
    index[expected_hash] = {'file': snapshot.name, 'sha256': digest(snapshot), 'created_at': stamp}
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return snapshot


# ---------------------------------------------------------------- identity

def entity_key(namespace, raw_id):
    """Stable cross-source key. 'foody' IDs stay raw so Foody datasets keep their historical IDs."""
    if raw_id is None:
        return None
    raw_id = str(raw_id)
    return raw_id if namespace == 'foody' else f'{namespace}:{raw_id}'


def user_key_evidence(district, root=None):
    """Which HMAC key produced this district's user hashes; None when unknown."""
    metadata = district.path('crawl_metadata', root)
    if metadata.is_file():
        events = json.loads(metadata.read_text(encoding='utf-8')).get('events', [])
        prints = {e['user_key_fingerprint'] for e in events if e.get('user_key_fingerprint')}
        if len(prints) == 1:
            return {'fingerprint': prints.pop(), 'evidence': 'crawl_metadata'}
        if len(prints) > 1:
            return {'fingerprint': None, 'evidence': 'conflicting_keys_in_crawl_metadata'}
    key_file = (Path(root) if root else ROOT) / district.identity.get('user_hash_key_file', 'data/.user_hmac_key')
    if key_file.is_file():
        # The crawler refuses to run when reviews exist but the key file is missing, so the
        # current key file is the one used unless it was replaced by hand (documented caveat).
        return {'fingerprint': key_fingerprint(key_file.read_bytes()), 'evidence': 'registry_key_file'}
    return {'fingerprint': None, 'evidence': 'missing'}


def merge_sources(payloads, merge_users=True):
    """Combine district observations with explicit, auditable identity rules.

    payloads: [{'district': District, 'venues', 'reviews', 'images', 'user_key': {...}}]
    - Venues/reviews/images use source IDs inside their namespace; duplicates across
      districts (border venues, repeated crawls) collapse to one record, latest
      collected_at wins, and any content difference is reported.
    - Users are merged across districts only when every district uses the same user
      namespace and the same HMAC key (same Foody account => same hash). Otherwise the
      user key is prefixed with the district, so no cross-district merge happens.
      Names are never used for matching.
    """
    namespaces = {p['district'].identity.get('user_namespace', 'foody') for p in payloads}
    fingerprints = {p['user_key']['fingerprint'] for p in payloads}
    can_merge = merge_users and len(namespaces) == 1 and len(fingerprints) == 1 and None not in fingerprints
    report = {'user_merge_requested': merge_users, 'cross_district_user_merge': can_merge,
              'user_key_evidence': {str(p['district'].district_id): p['user_key'] for p in payloads},
              'venue_duplicates': 0, 'venue_conflicts': [], 'review_duplicates_identical': 0,
              'review_duplicates_conflicting': [], 'image_duplicates': 0,
              'users_in_multiple_districts': 0}

    def user_key(district, raw):
        ns = district.identity.get('user_namespace', 'foody')
        base = entity_key(ns, raw)
        return base if can_merge else f'd{district.district_id}:{base}'

    venues, venue_sources = {}, defaultdict(set)
    compared = ('name', 'address', 'category', 'description', 'price_min_vnd', 'price_max_vnd')
    for p in payloads:
        d = p['district']
        ns = d.identity.get('venue_namespace', 'foody')
        for raw in p['venues']:
            key = entity_key(ns, raw['venue_id'])
            row = dict(raw, venue_id=key, source_venue_id=str(raw['venue_id']), source_district_id=d.district_id)
            venue_sources[key].add(d.district_id)
            if key in venues:
                report['venue_duplicates'] += 1
                old = venues[key]
                if any(old.get(f) != row.get(f) for f in compared):
                    report['venue_conflicts'].append({'venue_id': key, 'districts': sorted(venue_sources[key]),
                                                      'fields': [f for f in compared if old.get(f) != row.get(f)]})
                if (row['collected_at'], -d.district_id) <= (old['collected_at'], -old['source_district_id']):
                    continue
            venues[key] = row
    for key, row in venues.items():
        row['district_ids'] = sorted(venue_sources[key])
        row['primary_district_id'] = row['source_district_id']

    reviews, user_districts, raw_user = {}, defaultdict(set), {}
    for p in payloads:
        d = p['district']
        vns = d.identity.get('venue_namespace', 'foody')
        rns = d.identity.get('review_namespace', 'foody')
        for raw in p['reviews']:
            key = entity_key(rns, raw['review_id'])
            row = dict(raw, review_id=key, venue_id=entity_key(vns, raw['venue_id']),
                       user_id_hash=user_key(d, raw['user_id_hash']), source_district_id=d.district_id)
            if key in reviews:
                old = reviews[key]
                # Without a user merge the copies carry district-prefixed user keys; they are still one event
                # when the source user hash is equal (compared in memory only, never written out).
                if old['venue_id'] != row['venue_id'] or raw_user[key] != raw['user_id_hash']:
                    raise ValueError(f'Review {key} has inconsistent venue/user identity across districts')
                if all(old.get(f) == row.get(f) for f in ('rating', 'text', 'reviewed_at')):
                    report['review_duplicates_identical'] += 1
                else:
                    report['review_duplicates_conflicting'].append(key)
                # Merged users: latest crawl wins. Separate users: keep the first district's copy so the
                # same person is not attached to two district-prefixed identities.
                if not can_merge or row['collected_at'] <= old['collected_at']:
                    continue
            raw_user.setdefault(key, raw['user_id_hash'])
            user_districts[row['user_id_hash']].add(d.district_id)
            reviews[key] = row
    report['users_in_multiple_districts'] = sum(len(v) > 1 for v in user_districts.values())

    images = {}
    for p in payloads:
        d = p['district']
        vns = d.identity.get('venue_namespace', 'foody')
        rns = d.identity.get('review_namespace', 'foody')
        for raw in p['images']:
            key = raw['image_id']
            row = dict(raw, venue_id=entity_key(vns, raw['venue_id']),
                       review_id=entity_key(rns, raw['review_id']), source_district_id=d.district_id)
            if key in images:
                report['image_duplicates'] += 1
                if images[key]['venue_id'] != row['venue_id'] or images[key]['source_url'] != row['source_url']:
                    raise ValueError(f'Image {key} has inconsistent venue/source across districts')
                continue
            images[key] = row
    report['review_duplicates_conflicting_count'] = len(report['review_duplicates_conflicting'])
    report['review_duplicates_conflicting'] = report['review_duplicates_conflicting'][:50]
    return ([venues[k] for k in sorted(venues)], [reviews[k] for k in sorted(reviews)],
            [images[k] for k in sorted(images)], report)


# ---------------------------------------------------------------- dataset build

LIMITATIONS = ['Foody listing/review collection is incomplete; snapshot is not a district census.',
               'Static split is retrospective; other training events can be later than a held-out event. No future-prediction claim.',
               'Core filtering before static split selects an active-user/item cohort using the full observed graph.',
               'Global temporal cutoff is a diagnostic alternative with no full-data core filtering.',
               'First observed review is not necessarily the true first visit because Foody truncates history.',
               'Metadata and image attachments are current snapshots; historical availability is not proven.',
               'Image selections are URLs, not validated downloaded images. Missing modality is not imputed.',
               'Primary text is metadata only. Train-review text is an optional extension, with repeated-text/spam risk.',
               'No test metrics or model-based tuning performed by this preparation script.']


def build_dataset(folder, venues, reviews, images, crawl_counts, args, extra_objects=None):
    """Clean, split and write one immutable dataset; returns (summary, checks, artifacts)."""
    pairs, cleaning = clean_pairs(reviews, {v['venue_id'] for v in venues})
    notes = partition(pairs, args.threshold, args.protocol, args.seed, args.min_user_core, args.min_item_core,
                      mmrec_split=getattr(args, 'mmrec_split', False))
    training = [p for p in pairs if p['split'] == 'train' and p['positive']]
    users = sorted({p['user_id_hash'] for p in training})
    items = sorted({p['venue_id'] for p in training})
    user_map = {u: i for i, u in enumerate(users)}
    item_map = {v: i for i, v in enumerate(items)}
    train_degrees = Counter(p['user_id_hash'] for p in training)
    if not training:
        raise ValueError('No positive training edges')
    dropped, split_rows = Counter(), {s: [] for s in ('train', 'validation', 'test')}
    excluded = []
    for p in pairs:
        if p['split'] not in split_rows or not p['positive']:
            continue
        reason = ('cold_user' if p['user_id_hash'] not in user_map else
                  'cold_item' if p['venue_id'] not in item_map else
                  'insufficient_train_history' if p['split'] != 'train' and train_degrees[p['user_id_hash']] < 3 else None)
        if reason:
            dropped[p['split'] + ':' + reason] += 1
            excluded.append(p | {'exclusion_reason': reason})
            continue
        split_rows[p['split']].append({'user_id': user_map[p['user_id_hash']], 'item_id': item_map[p['venue_id']],
                                     'rating': p['rating'], 'reviewed_at': p['reviewed_at'], 'anchor_review_id': p['anchor_review_id']})
    # Do not condition validation eligibility on future test activity.
    eval_users = {s: sorted({r['user_id'] for r in split_rows[s]}) for s in ('validation', 'test')}
    pair_map = {(p['user_id_hash'], p['venue_id']): p for p in pairs}
    t1 = (notes['cutoffs_utc'] or {}).get('train_before')
    eligible_reviews = []
    for raw in reviews:
        r = dict(raw)
        r['reviewed_at'] = utc(r['reviewed_at'])
        p = pair_map.get((r['user_id_hash'], r['venue_id']))
        if p and p['split'] == 'train' and r['venue_id'] in item_map and r['reviewed_at'] and (not t1 or r['reviewed_at'] < t1):
            r['text'] = clean_text(r['text'])
            eligible_reviews.append(r)
    eligible_by_id = {r['review_id']: r for r in eligible_reviews}
    candidate_images, seen_urls = [], defaultdict(set)
    for im in sorted(images, key=lambda x: ((eligible_by_id.get(x['review_id']) or {}).get('reviewed_at', ''), x['image_id'])):
        r = eligible_by_id.get(im['review_id'])
        if not r or im['origin'] != 'review':
            continue
        if im['venue_id'] != r['venue_id']:
            raise ValueError('Image and review refer to different venues')
        uploaded = utc(im.get('uploaded_at'))
        if t1 and uploaded and uploaded >= t1:
            continue
        canonical = im['source_url'].split('@')[0]
        used = seen_urls[im['venue_id']]
        if canonical in used or len(used) >= args.max_images:
            continue
        used.add(canonical)
        candidate_images.append(im | {'item_id': item_map[im['venue_id']]})
    checks = validate(pairs, eligible_reviews, candidate_images, split_rows['train'], split_rows['validation'],
                      split_rows['test'], set(items), args.protocol, notes['cutoffs_utc'])
    seen_rows = []
    for p in pairs:
        if p['user_id_hash'] in user_map and p['venue_id'] in item_map and p['split'] in ('train', 'validation'):
            seen_rows.append({'user_id': user_map[p['user_id_hash']], 'item_id': item_map[p['venue_id']], 'observed_in': p['split']})
    text_rows = []
    for v in venues:
        if v['venue_id'] in item_map:
            text_rows.append({'item_id': item_map[v['venue_id']], 'venue_id': v['venue_id'],
                              'text': ' | '.join(clean_text(v[k]) for k in ('name', 'category', 'description') if v.get(k)),
                              'source': 'current_metadata_snapshot_not_historical'})
    normalized = Counter(clean_text(r['text']).casefold() for r in reviews if clean_text(r['text']))
    summary = {'venues_catalog': len(venues), 'reviews_source': len(reviews), 'clean_pairs': len(pairs),
               'cleaning': cleaning, 'extra_repeated_normalized_text': sum(n-1 for n in normalized.values()),
               'users_in_train': len(users), 'warm_items': len(items),
               'positive_rows': {s: len(rows) for s, rows in split_rows.items()},
               'eval_users': {s: len(u) for s, u in eval_users.items()}, 'excluded_positive_targets': dict(dropped),
               'feature_train_reviews': len(eligible_reviews), 'selected_image_urls': len(candidate_images),
               'items_with_selected_image_url': len(seen_urls), 'crawl_queue': crawl_counts, **notes}
    folder.mkdir(parents=True, exist_ok=True)
    datasets = {'catalog.jsonl': venues, 'clean_pairs.jsonl': pairs, 'train.jsonl': split_rows['train'],
                'validation.jsonl': split_rows['validation'], 'test.jsonl': split_rows['test'],
                'excluded_targets.jsonl': excluded, 'seen_history.jsonl': seen_rows,
                'feature_reviews_train.jsonl': eligible_reviews, 'image_selection_train.jsonl': candidate_images,
                'metadata_text.jsonl': text_rows}
    for name, rows in datasets.items():
        write_jsonl(folder / name, rows)
    objects = {'id_maps.json': {'users': users, 'items': items}, 'eval_users.json': eval_users, 'summary.json': summary}
    if extra_objects:
        district_of = {v['venue_id']: v.get('district_ids') for v in venues}
        resolved = {name: (value(items, district_of) if callable(value) else value) for name, value in extra_objects.items()}
        objects.update(resolved)
    for name, value in objects.items():
        (folder / name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    artifacts = {name: digest(folder / name) for name in sorted(datasets.keys() | objects.keys())}
    return summary, checks, artifacts


def verify_existing(folder):
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['artifact_sha256'].items():
        if not (folder / name).is_file() or digest(folder / name) != expected:
            raise ValueError(f'Existing immutable artifact changed or missing: {name}')
    return manifest


def relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def publish(scope, folder, manifest_path, protocol, summary, checks, reused, extra=None):
    """Update the scope's latest pointer and append to its version history (never rewritten)."""
    report_dir = scope.report_dir(ROOT)
    report_dir.mkdir(parents=True, exist_ok=True)
    pointer = report_dir / f'prepared_{protocol}.json'
    dataset_id = f'{scope.key}/{folder.name}'
    result = {'dataset': relative(folder), 'manifest': relative(manifest_path), 'summary': summary, 'checks': checks}
    current = json.loads(pointer.read_text(encoding='utf-8')) if pointer.is_file() else None
    if current is None or (ROOT / current['dataset']).resolve() != folder.resolve():
        if extra:
            result.update(extra)
        pointer.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    history = report_dir / 'dataset_versions.jsonl'
    known = set()
    if history.is_file():
        known = {json.loads(line)['dataset_id'] for line in history.read_text(encoding='utf-8').splitlines() if line.strip()}
    if dataset_id not in known:
        with history.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'dataset_id': dataset_id, 'protocol': protocol, 'dataset': relative(folder),
                                'manifest_sha256': digest(manifest_path), 'scope': scope.describe(),
                                'registered_at': datetime.now(timezone.utc).isoformat(), 'reused_existing': reused},
                               ensure_ascii=False, sort_keys=True) + '\n')
    return result


def base_config(args):
    config = {'version': VERSION, 'protocol': args.protocol, 'seed': args.seed, 'positive_threshold': args.threshold,
            'min_user_core': args.min_user_core, 'min_item_core': args.min_item_core,
            'min_train_positives_for_eval': 3, 'max_images': args.max_images,
            'pair_rule': 'first_observed_review_with_valid_rating_and_aware_time'}
    if getattr(args, 'mmrec_split', False):
        config['split_rule'] = 'mmrec_per_user_random_80_10_10'
    return config


def prepare_single(scope, args, registry):
    district = scope.districts(registry)[0]
    source = district.path('database', ROOT)
    if not source.is_file():
        raise FileNotFoundError(f'No database for district {district.district_id} ({district.name}): {source}')
    venues, reviews, images, crawl_counts = read_tables(source)
    config = base_config(args)
    source_hash = tables_hash(venues, reviews, images)
    run_id = hashlib.sha256(json.dumps([source_hash, config], sort_keys=True).encode()).hexdigest()[:16]
    folder = scope.processed_dir(ROOT, registry) / (args.protocol + '_' + run_id)
    manifest_path = folder / 'manifest.json'
    if manifest_path.exists():
        verify_existing(folder)
        print(f'Reused verified dataset: {folder}')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        publish(scope, folder, manifest_path, args.protocol, manifest['summary'], manifest['checks'], True)
        return folder
    # A real SQLite backup freezes all tables, including collection provenance, but only
    # when a new dataset version is actually created.
    snapshot = freeze_snapshot(source, district.path('snapshots', ROOT), source_hash)
    summary, checks, artifacts = build_dataset(folder, venues, reviews, images, crawl_counts, args)
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'config': config, 'source_tables_sha256': source_hash,
                'snapshot_path': relative(snapshot), 'snapshot_sha256': digest(snapshot),
                'dataset_id': f'{scope.key}/{folder.name}', 'scope': scope.describe(),
                'sources': [{'district_id': district.district_id, 'district_name': district.name,
                             'source_tables_sha256': source_hash, 'snapshot_path': relative(snapshot)}],
                'artifact_sha256': artifacts, 'checks': checks, 'summary': summary, 'limitations': LIMITATIONS}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    result = publish(scope, folder, manifest_path, args.protocol, summary, checks, False)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return folder


def item_districts(items, district_of):
    return {'item_district_ids': [district_of[v] for v in items],
            'note': 'District IDs where each warm item (id_maps.json order) was observed; used for inference-time filtering.'}


def prepare_multi(scope, args, registry):
    payloads = []
    for district in scope.districts(registry):
        source = district.path('database', ROOT)
        if not source.is_file():
            raise FileNotFoundError(f'No database for district {district.district_id} ({district.name}): {source}')
        if not district.registered:
            raise ValueError(f'District {district.district_id} is not registered; register it before combining datasets')
        venues, reviews, images, crawl_counts = read_tables(source)
        payloads.append({'district': district, 'source': source, 'venues': venues, 'reviews': reviews, 'images': images,
                         'crawl_counts': crawl_counts, 'hash': tables_hash(venues, reviews, images),
                         'user_key': user_key_evidence(district, ROOT)})
    policy = {'merge_users_across_districts': not args.no_user_merge, 'namespaces_from': 'config/districts.json identity',
              'duplicate_rule': 'same namespaced ID collapses; latest collected_at wins; conflicts reported'}
    config = base_config(args) | {'version': MULTI_VERSION, 'district_ids': list(scope.district_ids), 'identity_policy': policy}
    source_hash = hashlib.sha256(json.dumps([[p['district'].district_id, p['hash'], p['user_key']['fingerprint']] for p in payloads],
                                            sort_keys=True).encode()).hexdigest()
    run_id = hashlib.sha256(json.dumps([source_hash, config], sort_keys=True).encode()).hexdigest()[:16]
    folder = scope.processed_dir(ROOT, registry) / (args.protocol + '_' + run_id)
    manifest_path = folder / 'manifest.json'
    extra = {'requested_mode': scope.requested_mode, 'district_ids': list(scope.district_ids)}
    if manifest_path.exists():
        manifest = verify_existing(folder)
        print(f'Reused verified dataset: {folder}')
        publish(scope, folder, manifest_path, args.protocol, manifest['summary'], manifest['checks'], True, extra)
        return folder
    venues, reviews, images, identity = merge_sources(payloads, merge_users=not args.no_user_merge)
    crawl_counts = {str(p['district'].district_id): p['crawl_counts'] for p in payloads}
    sources = []
    for p in payloads:
        snapshot = freeze_snapshot(p['source'], p['district'].path('snapshots', ROOT), p['hash'])
        sources.append({'district_id': p['district'].district_id, 'district_name': p['district'].name,
                        'source_tables_sha256': p['hash'], 'snapshot_path': relative(snapshot),
                        'snapshot_sha256': digest(snapshot), 'user_key': p['user_key'],
                        'venues': len(p['venues']), 'reviews': len(p['reviews']), 'images': len(p['images'])})
    summary, checks, artifacts = build_dataset(folder, venues, reviews, images, crawl_counts, args,
                                               {'identity_report.json': identity, 'item_districts.json': item_districts})
    summary_by_district = Counter()
    for v in json.loads((folder / 'item_districts.json').read_text(encoding='utf-8'))['item_district_ids']:
        for d in v:
            summary_by_district[str(d)] += 1
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'config': config, 'source_tables_sha256': source_hash,
                'dataset_id': f'{scope.key}/{folder.name}', 'scope': scope.describe() | extra, 'sources': sources,
                'identity': {k: v for k, v in identity.items() if k != 'venue_conflicts'} | {'venue_conflicts': len(identity['venue_conflicts'])},
                'warm_items_by_district': dict(summary_by_district),
                'artifact_sha256': artifacts, 'checks': checks, 'summary': summary,
                'limitations': LIMITATIONS + ['Combined districts: venue IDs are Foody IDs; users are merged only by the shared HMAC of the Foody account ID, never by name.']}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    result = publish(scope, folder, manifest_path, args.protocol, summary, checks, False, extra)
    print(json.dumps(result | {'identity': manifest['identity']}, ensure_ascii=False, indent=2))
    return folder


def prepare(args):
    registry = load_registry()
    scope = getattr(args, 'scope', None) or scope_from_args(args, registry)
    if scope.is_multi:
        return prepare_multi(scope, args, registry)
    return prepare_single(scope, args, registry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--protocol', choices=['static', 'temporal'], default='static')
    # Defaults stay int: they are hashed into the dataset ID (7 and 7.0 hash differently).
    parser.add_argument('--threshold', type=float, default=7)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-user-core', type=int, default=5)
    parser.add_argument('--min-item-core', type=int, default=5)
    parser.add_argument('--max-images', type=int, default=5)
    parser.add_argument('--mmrec-split', action='store_true', help='Static split with MMRec holdout rounding per user.')
    parser.add_argument('--no-user-merge', action='store_true',
                        help='Multi-district only: never merge users across districts, even with a shared hash key.')
    args = parser.parse_args(argv)
    if args.mmrec_split and args.protocol != 'static':
        parser.error('--mmrec-split requires --protocol static')
    if args.threshold == int(args.threshold):
        args.threshold = int(args.threshold)
    if not 0 <= args.threshold <= 10 or args.min_user_core < 5 or args.min_item_core < 1 or args.max_images < 1:
        parser.error('threshold 0..10; user core >=5; item core/images >=1')
    prepare(args)


if __name__ == '__main__':
    main()
