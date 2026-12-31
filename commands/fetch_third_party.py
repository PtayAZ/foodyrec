"""Download the BM3 and TMLP author code at the pinned commits and check SHA-256.

The authors' files are not redistributed here: BM3 is GPL-3.0 and TMLP has no licence file.
Usage: python commands/fetch_third_party.py
"""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'third_party'


def main():
    for name in ('BM3', 'TMLP'):
        spec = json.loads((ROOT / name / 'UPSTREAM.json').read_text(encoding='utf-8'))
        base = spec['repository'].replace('https://github.com/', 'https://raw.githubusercontent.com/')
        for path, expected in spec['files_sha256'].items():
            target = ROOT / name / path
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
                continue
            with urllib.request.urlopen(f"{base}/{spec['commit']}/{path}", timeout=60) as response:
                data = response.read()
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise SystemExit(f'{name}/{path}: SHA-256 {actual}, expected {expected}')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            print('OK', name, path)


if __name__ == '__main__':
    main()
