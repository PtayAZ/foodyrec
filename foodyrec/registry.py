"""District registry: metadata, isolated storage paths and data availability.

The registry is configuration (config/districts.json), not code. A district that
is not registered can still be resolved with default path templates, but it is
marked registered=False and collection commands refuse it unless explicitly
allowed. Availability is always computed from the filesystem, never assumed.
"""
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path

from foodyrec.paths import CODE_ROOT, ROOT

STATUSES = ('planned', 'collecting', 'collected', 'locked', 'legacy_unavailable', 'retired')
USABLE_STATUSES = ('collected', 'locked')
PATH_KEYS = ('database', 'exports', 'raw_cache', 'public_raw_cache', 'crawl_metadata', 'stop_file',
             'reports', 'processed', 'snapshots')


def registry_path(root=None):
    """FOODYREC_REGISTRY wins; then <data root>/config; then the code checkout."""
    if os.environ.get('FOODYREC_REGISTRY'):
        return Path(os.environ['FOODYREC_REGISTRY'])
    for base in (Path(root) if root else ROOT, CODE_ROOT):
        candidate = base / 'config' / 'districts.json'
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('config/districts.json not found')


def merge(base, override):
    result = deepcopy(base)
    for key, value in (override or {}).items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


@dataclass(frozen=True)
class District:
    district_id: int
    name: str
    city: str
    data_source: str
    status: str
    registered: bool
    path_templates: dict
    crawl: dict
    identity: dict
    dataset_version: dict = field(default_factory=dict)
    notes: str = ''
    source_province_id: int = 217

    def paths(self, root=None):
        base = Path(root) if root else ROOT
        return {key: base / template.format(district_id=self.district_id)
                for key, template in self.path_templates.items()}

    def path(self, key, root=None):
        return self.paths(root)[key]

    def availability(self, root=None):
        paths = self.paths(root)
        prepared = {}
        for protocol in ('static', 'temporal'):
            pointer = paths['reports'] / f'prepared_{protocol}.json'
            if pointer.is_file():
                try:
                    prepared[protocol] = json.loads(pointer.read_text(encoding='utf-8'))['dataset']
                except (ValueError, KeyError):
                    prepared[protocol] = 'unreadable_pointer'
        return {'database_exists': paths['database'].is_file(),
                'database_bytes': paths['database'].stat().st_size if paths['database'].is_file() else 0,
                'crawl_metadata_exists': paths['crawl_metadata'].is_file(),
                'prepared_datasets': prepared}

    def usable(self, root=None):
        """Eligible for MODE C (all available districts)."""
        return self.status in USABLE_STATUSES and self.paths(root)['database'].is_file()

    def describe(self, root=None):
        return {'district_id': self.district_id, 'name': self.name, 'city': self.city,
                'data_source': self.data_source, 'status': self.status, 'registered': self.registered,
                'dataset_version': self.dataset_version, 'crawl': self.crawl, 'identity': self.identity,
                'paths': {k: str(v) for k, v in self.paths(root).items()},
                'availability': self.availability(root), 'usable_for_all_mode': self.usable(root),
                'notes': self.notes}


class Registry:
    def __init__(self, data, source=None):
        self.source = source
        self.data = data
        if data.get('schema_version') != 1:
            raise ValueError('Unsupported district registry schema_version')
        self.defaults = data.get('defaults') or {}
        missing = [k for k in PATH_KEYS if k not in self.defaults.get('paths', {})]
        if missing:
            raise ValueError('Registry defaults.paths missing: ' + ', '.join(missing))
        self._entries = {}
        for entry in data.get('districts', []):
            district_id = entry.get('district_id')
            if type(district_id) is not int or district_id <= 0:
                raise ValueError(f'Invalid district_id in registry: {district_id!r}')
            if district_id in self._entries:
                raise ValueError(f'Duplicate district_id in registry: {district_id}')
            if entry.get('status', self.defaults.get('status', 'planned')) not in STATUSES:
                raise ValueError(f'Invalid status for district {district_id}: {entry.get("status")}')
            self._entries[district_id] = entry
        self.default_district_id = int(data.get('default_district_id') or 0) or None
        self._check_isolation()

    @classmethod
    def load(cls, path=None, root=None):
        path = Path(path) if path else registry_path(root)
        return cls(json.loads(path.read_text(encoding='utf-8')), path)

    def _check_isolation(self):
        """Two districts must never share a database, report folder or processed folder."""
        for key in ('database', 'reports', 'processed', 'snapshots', 'crawl_metadata', 'exports'):
            seen = {}
            for district in self.all():
                target = district.path_templates[key].format(district_id=district.district_id)
                if target in seen:
                    raise ValueError(f'Districts {seen[target]} and {district.district_id} share {key}: {target}')
                seen[target] = district.district_id

    def get(self, district_id, strict=False):
        district_id = int(district_id)
        if district_id <= 0:
            raise ValueError('district-id must be positive')
        entry = self._entries.get(district_id)
        if entry is None and strict:
            raise KeyError(f'District {district_id} is not registered in {self.source}. Add it to config/districts.json first.')
        config = merge(self.defaults, entry or {})
        return District(district_id=district_id, name=config.get('name') or f'Foody district {district_id}',
                        city=config.get('city', ''), data_source=config.get('data_source', 'foody'),
                        status=config.get('status', 'planned') if entry else 'unregistered',
                        registered=entry is not None, path_templates=config['paths'],
                        crawl=config.get('crawl', {}), identity=config.get('identity', {}),
                        dataset_version=config.get('dataset_version') or {}, notes=config.get('notes', ''),
                        source_province_id=config.get('source_province_id', 217))

    def all(self):
        return [self.get(i) for i in sorted(self._entries)]

    def ids(self):
        return sorted(self._entries)

    def available(self, root=None):
        return [d for d in self.all() if d.usable(root)]

    def default(self):
        if not self.default_district_id:
            raise ValueError('No default_district_id configured; pass --district-id')
        return self.get(self.default_district_id)


def load_registry(root=None):
    return Registry.load(root=root)
