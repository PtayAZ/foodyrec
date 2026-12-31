"""Read crawler progress without making network requests or modifying observations."""
import json
import argparse
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from foodyrec.collection.foody import district_paths, district_record

from foodyrec.paths import ROOT


def status(district_id=None, write=True):
    district = district_record(district_id)
    district_id = district.district_id
    db_path, _, folder = district_paths(district_id)
    if not db_path.is_file():
        raise SystemExit(f'No database for district {district_id} ({district.name}, registry status {district.status}): {db_path}')
    with sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True) as db:
        result = {'generated_at': datetime.now(timezone.utc).isoformat(), 'scope': f'Foody district ID {district_id} (source boundaries)',
                  'district_id': district_id, 'district_name': district.name, 'registry_status': district.status}
        for table in ('venues', 'reviews', 'images'):
            result[table] = db.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0]
        result['users'] = db.execute('SELECT COUNT(DISTINCT user_id_hash) FROM reviews').fetchone()[0]
        result['images_downloaded'] = db.execute('SELECT COUNT(*) FROM images WHERE local_path IS NOT NULL').fetchone()[0]
        result['queue'] = dict(db.execute('SELECT status,COUNT(*) FROM crawl_queue GROUP BY status'))
        result['review_status'] = dict(db.execute('SELECT review_status,COUNT(*) FROM venue_crawl GROUP BY review_status'))
        result['listing_pages_saved'] = db.execute('SELECT COUNT(*) FROM discovery').fetchone()[0]
        result['listing_total_reported'] = db.execute('SELECT MAX(total_reported) FROM discovery').fetchone()[0]
        result['discovery_reached_empty_page'] = bool(db.execute("SELECT 1 FROM discovery WHERE status='end'").fetchone())
        result['recent_errors'] = [{'url': u, 'status': s, 'detail': d} for u,s,d in db.execute("SELECT source_url,status,detail FROM crawl_log WHERE status != 'fetched' ORDER BY id DESC LIMIT 10")]
        result['reviews_missing_time'] = db.execute('SELECT COUNT(*) FROM reviews WHERE reviewed_at IS NULL').fetchone()[0]
        result['reviews_with_partial_image_list'] = db.execute('''
            SELECT COUNT(*) FROM review_details d
            LEFT JOIN (SELECT review_id, COUNT(*) AS n FROM images
                       WHERE review_id IS NOT NULL GROUP BY review_id) i
              ON i.review_id=d.review_id
            WHERE d.expected_images > COALESCE(i.n, 0)
        ''').fetchone()[0]
        result['complete_district_dataset'] = False
        result['completeness_note'] = 'Do not claim the entire district: discovery, category exclusions, review totals, gallery images, and source access must be checked.'
    metadata = district.path('crawl_metadata')
    if metadata.is_file():
        result['crawl_metadata_last_event'] = json.loads(metadata.read_text(encoding='utf-8')).get('last_event')
    if write:
        folder.mkdir(parents=True, exist_ok=True)
        # crawl_status.json is the latest view; the history file keeps every earlier status.
        with (folder / 'crawl_status_history.jsonl').open('a', encoding='utf-8') as history:
            history.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + '\n')
        (folder / 'crawl_status.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--district-id', type=int, help='Default: registry default_district_id.')
    parser.add_argument('--no-write', action='store_true', help='Print only; leave crawl_status.json unchanged.')
    arguments = parser.parse_args()
    status(arguments.district_id, write=not arguments.no_write)
