"""Dataset scope: one district, several selected districts, or all usable districts.

Single-district scopes keep the historical layout (data/processed/<id>,
reports/districts/<id>). Multi-district scopes get their own folders keyed by the
sorted district list, so a combined dataset never mixes silently with a
single-district one.
"""
from dataclasses import dataclass
import json
from pathlib import Path

from foodyrec.paths import ROOT
from foodyrec.registry import load_registry

MODES = ('single', 'multi', 'all')


@dataclass(frozen=True)
class Scope:
    district_ids: tuple
    requested_mode: str = 'single'

    def __post_init__(self):
        ids = tuple(sorted({int(i) for i in self.district_ids}))
        if not ids or any(i <= 0 for i in ids):
            raise ValueError('A scope needs at least one positive district ID')
        if len(ids) != len(self.district_ids):
            raise ValueError('Duplicate district IDs in scope')
        object.__setattr__(self, 'district_ids', ids)
        if self.requested_mode not in MODES:
            raise ValueError('Unknown scope mode: ' + str(self.requested_mode))

    @property
    def is_multi(self):
        return len(self.district_ids) > 1

    @property
    def mode(self):
        """Effective mode. 'all' that resolves to one district is a single scope."""
        return 'multi' if self.is_multi else 'single'

    @property
    def key(self):
        return str(self.district_ids[0]) if not self.is_multi else 'multi-' + '-'.join(map(str, self.district_ids))

    @property
    def district_id(self):
        if self.is_multi:
            raise ValueError('This command needs one district; scope has ' + self.key)
        return self.district_ids[0]

    def districts(self, registry=None):
        registry = registry or load_registry()
        return [registry.get(i) for i in self.district_ids]

    def report_dir(self, root=None, registry=None):
        if not self.is_multi:
            return self.districts(registry)[0].path('reports', root)
        return (Path(root) if root else ROOT) / 'reports' / 'scopes' / self.key

    def processed_dir(self, root=None, registry=None):
        if not self.is_multi:
            return self.districts(registry)[0].path('processed', root)
        return (Path(root) if root else ROOT) / 'data' / 'processed' / self.key

    def pointer(self, protocol, root=None):
        return self.report_dir(root) / f'prepared_{protocol}.json'

    def dataset_folder(self, protocol, root=None):
        pointer = self.pointer(protocol, root)
        if not pointer.is_file():
            raise FileNotFoundError(f'No prepared {protocol} dataset for scope {self.key}: {pointer}. Run prepare first.')
        return (Path(root) if root else ROOT) / json.loads(pointer.read_text(encoding='utf-8'))['dataset']

    def describe(self):
        return {'scope_key': self.key, 'mode': self.mode, 'requested_mode': self.requested_mode,
                'district_ids': list(self.district_ids)}


def parse_ids(text):
    try:
        values = [int(x) for x in str(text).replace(';', ',').replace(' ', ',').split(',') if x.strip()]
    except ValueError as exc:
        raise ValueError('District IDs must be integers, e.g. 12,13') from exc
    if not values:
        raise ValueError('Empty district ID list')
    return values


def add_scope_arguments(parser, allow_multi=True):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--district-id', type=int, help='One Foody district ID (default: registry default_district_id).')
    if allow_multi:
        group.add_argument('--district-ids', help='Comma-separated Foody district IDs, e.g. 12,13 (multi-district dataset).')
        group.add_argument('--all-districts', action='store_true',
                           help='All registry districts with status collected/locked and an existing database.')
    return parser


def scope_from_args(args, registry=None, root=None):
    registry = registry or load_registry()
    if getattr(args, 'all_districts', False):
        districts = registry.available(root)
        if not districts:
            raise ValueError('No usable district in registry (status collected/locked and database present)')
        return Scope(tuple(d.district_id for d in districts), 'all')
    if getattr(args, 'district_ids', None):
        ids = parse_ids(args.district_ids)
        return Scope(tuple(ids), 'multi' if len(set(ids)) > 1 else 'single')
    if getattr(args, 'district_id', None) is not None:
        return Scope((args.district_id,), 'single')
    return Scope((registry.default().district_id,), 'single')


def as_scope(value):
    """Accept Scope, int or numeric string for backward-compatible helpers."""
    if isinstance(value, Scope):
        return value
    if isinstance(value, (list, tuple)):
        return Scope(tuple(value), 'multi' if len(value) > 1 else 'single')
    return Scope((int(value),), 'single')
