"""Initialize the observation database; does not insert observations."""
import argparse
import sqlite3
from pathlib import Path
from foodyrec.paths import ROOT

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--db', type=Path, required=True)
    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.db) as db:
        db.executescript((ROOT / 'schema.sql').read_text(encoding='utf-8'))
    print(f'Initialized {args.db}')
