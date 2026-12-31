"""Artifact folder naming shared by features, training, topology and reports.

Single-district datasets keep their historical names (features_static_<hash>_i5,
trained_bm3_static_<hash>_<config>), so existing artifacts stay addressable.
Multi-district datasets add the scope key to avoid any name collision.
"""
from pathlib import Path

from foodyrec.paths import ROOT


def dataset_tag(dataset_folder):
    folder = Path(dataset_folder)
    return folder.name if folder.parent.name.isdigit() else folder.parent.name + '_' + folder.name


def artifacts_root(override=None):
    return Path(override).resolve() if override else ROOT / 'artifacts'


def feature_dir(dataset_folder, images_per_item, variant_suffix='', root=None):
    return artifacts_root(root) / f'features_{dataset_tag(dataset_folder)}_i{images_per_item}{variant_suffix}'


def trained_dir(model, dataset_folder, config_hash, root=None):
    return artifacts_root(root) / f'trained_{model}_{dataset_tag(dataset_folder)}_{config_hash}'


def relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
