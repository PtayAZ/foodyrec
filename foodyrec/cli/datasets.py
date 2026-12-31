"""List prepared dataset versions of a scope (latest pointer + full history).

  run.cmd datasets --district-id 12
  run.cmd datasets --district-ids 12,13
Older versions stay usable with --dataset <folder> on train/graph/popularity/compare.
"""
import argparse
import json
from pathlib import Path

from foodyrec.data.prepare import digest
from foodyrec.paths import ROOT
from foodyrec.scope import add_scope_arguments, scope_from_args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scope_arguments(parser)
    parser.add_argument('--verify', action='store_true', help='Recompute every artifact checksum.')
    args = parser.parse_args(argv)
    scope = scope_from_args(args)
    print(f'Scope {scope.key} ({scope.mode}); processed folder {scope.processed_dir(ROOT)}')
    pointers = {p: json.loads(scope.pointer(p, ROOT).read_text(encoding='utf-8'))['dataset'].replace('\\', '/')
                for p in ('static', 'temporal') if scope.pointer(p, ROOT).is_file()}
    folders = sorted(scope.processed_dir(ROOT).glob('*/manifest.json')) if scope.processed_dir(ROOT).is_dir() else []
    if not folders:
        print('No prepared dataset. Run: run.cmd prepare ' + ('--district-ids ' + ','.join(map(str, scope.district_ids)) if scope.is_multi else f'--district-id {scope.district_id}'))
        return 1
    for manifest_path in folders:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        folder = manifest_path.parent
        rel = folder.relative_to(ROOT).as_posix()
        latest = [p for p, d in pointers.items() if d == rel]
        state = ''
        if args.verify:
            bad = [n for n, sha in manifest['artifact_sha256'].items() if not (folder / n).is_file() or digest(folder / n) != sha]
            state = ' OK' if not bad else ' CHANGED: ' + ', '.join(bad)
        s = manifest['summary']
        print(f"- {folder.name}  protocol={manifest['config']['protocol']} version={manifest['config']['version']} "
              f"created={manifest['created_at'][:19]} users={s['users_in_train']} items={s['warm_items']} "
              f"train/val/test={s['positive_rows']['train']}/{s['positive_rows']['validation']}/{s['positive_rows']['test']} "
              f"manifest_sha256={digest(manifest_path)[:12]}" + (' [LATEST ' + ','.join(latest) + ']' if latest else '') + state)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
