"""List registered districts, their status and which data actually exists.

  run.cmd districts            table
  run.cmd districts --json     full machine-readable description
  run.cmd districts --check    validate config/districts.json (isolation, statuses) and exit
"""
import argparse
import json

from foodyrec.registry import load_registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    registry = load_registry()
    if args.check:
        print(f'Registry OK: {registry.source} ({len(registry.ids())} districts, default {registry.default_district_id})')
        return 0
    rows = [d.describe() for d in registry.all()]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    print(f'Registry: {registry.source}  (default district: {registry.default_district_id})\n')
    print(f"{'ID':>5}  {'Name':24s} {'Status':20s} {'DB':4s} {'MB':>7s}  Prepared datasets")
    for r in rows:
        a = r['availability']
        prepared = ', '.join(f'{k}:{v.split("/")[-1].split(chr(92))[-1]}' for k, v in a['prepared_datasets'].items()) or '-'
        print(f"{r['district_id']:>5}  {r['name'][:24]:24s} {r['status']:20s} {'yes' if a['database_exists'] else 'no':4s} "
              f"{a['database_bytes'] / 1e6:7.1f}  {prepared}")
    usable = [r['district_id'] for r in rows if r['usable_for_all_mode']]
    print(f'\nUsable for --all-districts (status collected/locked + database present): {usable or "none"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
