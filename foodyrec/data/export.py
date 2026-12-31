"""Export research tables as UTF-8 JSONL plus a reproducible completeness report."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sqlite3
from foodyrec.collection.foody import district_paths, district_record

from foodyrec.paths import ROOT


def export_all(district_id=None):
    district = district_record(district_id)
    district_id = district.district_id
    db_path, folder, reports = district_paths(district_id)
    if not db_path.is_file():
        raise FileNotFoundError(f'No database for district {district_id}: {db_path}')
    folder.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        available = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        tables = ('venues', 'reviews', 'images', 'review_details', 'venue_details', 'venue_price_observations', 'image_details', 'venue_crawl', 'gallery_crawl', 'discovery', 'crawl_queue')
        counts = {}
        for table in tables:
            if table not in available:
                continue
            count = 0
            temporary = folder / (table + '.jsonl.tmp')
            with temporary.open('w', encoding='utf-8') as output:
                for row in db.execute('SELECT * FROM ' + table):
                    output.write(json.dumps(dict(row), ensure_ascii=False) + '\n')
                    count += 1
            temporary.replace(folder / (table + '.jsonl'))
            counts[table] = count
        from foodyrec.analysis.audit import audit
        report = audit(db, 7)
        reports.mkdir(parents=True, exist_ok=True)
        (reports / 'data_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        queue = dict(db.execute('SELECT status,COUNT(*) FROM crawl_queue GROUP BY status'))
        galleries = dict(db.execute('SELECT status,COUNT(*) FROM gallery_crawl GROUP BY status')) if 'gallery_crawl' in available else {}
        summary = {'generated_at': datetime.now(timezone.utc).isoformat(), 'district_id': district_id, 'counts': counts,
                   'queue': queue, 'galleries': galleries,
                   'discovery_reached_end': bool(db.execute("SELECT 1 FROM discovery WHERE status='end'").fetchone()),
                   'downloaded_images': db.execute('SELECT COUNT(*) FROM images WHERE local_path IS NOT NULL').fetchone()[0],
                   'note': 'Run finished does not imply all source data was accessible. Inspect discovery, incomplete/error queue entries, gallery totals and missing images.'}
        (reports / 'collection_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Exported JSONL to {folder}; reports to {reports}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--district-id', type=int, help='Default: registry default_district_id.')
    export_all(parser.parse_args().district_id)
