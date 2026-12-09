#!/usr/bin/env python3
"""Final metadata pass for a dataset package, run after its patch script and before validation.

1. Writes `label_encoding` on each annotation_schema block and `source_values` on its classes,
   from the dataset config, so users can decode the source annotation files.
2. Applies the label taxonomy registry (`taxonomy_registry.conform_metadata`), so registry-owned
   class fields, mapping types and taxonomy versions never depend on a patch script.

run_pipeline.py runs the same pass after enrichment.

Usage: python finalize_package_metadata.py --config configs/<dataset>.yaml --package datasets/<dataset>
"""

import argparse
import json
from pathlib import Path

import yaml

from taxonomy_registry import conform_metadata, load_registry

KIND_BY_FORMAT = {
    'png_masks': 'mask_pixel_value',
    'yolo': 'yolo_class_index',
    'coco': 'coco_category_id',
    'voc': 'label_name',
    'image_folder': 'folder_name',
}
# Kinds whose class source_values are strings: label names, folder paths or mask file suffixes.
NAME_KINDS = {'label_name', 'folder_name', 'mask_file_per_class'}
KIND_NOTES = {
    'label_name': 'Each object is labelled by a class name in the source annotation files; '
                  'source_values lists the exact names used.',
    'folder_name': 'Each image is labelled by the folder it is stored in; '
                   'source_values lists the folder paths in the source download.',
}


def _int_keyed(mapping):
    return {int(k): str(v) for k, v in (mapping or {}).items()}


def _split_specs(config):
    return config.get('splits') or (config.get('data') or {}).get('splits') or {}


def _class_map(config):
    data = config.get('data') or {}
    return data.get('class_map') or config.get('class_map') or {}


def _excluded(config, split_spec=None):
    data = config.get('data') or {}
    values = list(data.get('class_exclude') or [])
    if split_spec is not None:
        values += (split_spec or {}).get('class_exclude') or []
    return {str(v) for v in values}


def _split_class_maps(config, default_map):
    """Group splits by the integer class map they use; None when every split shares one map."""
    groups = []
    for split, spec in _split_specs(config).items():
        excluded = _excluded(config, spec)
        mapping = (spec or {}).get('class_map') or default_map
        values = {k: v for k, v in _int_keyed(mapping).items() if str(k) not in excluded and v not in excluded}
        for group in groups:
            if group['values'] == values:
                group['splits'].append(split)
                break
        else:
            groups.append({'splits': [split], 'values': values})
    return groups if len(groups) > 1 else None


def _default_name_values(class_map, name):
    """Source names for a class when the config lists none: class_map keys that map to it, else its own name."""
    sources = [str(k) for k, v in class_map.items() if str(v) == name]
    return sources or [name]


def build_label_encoding(config):
    """Return (block-level encoding, function giving a class name's source values) for a dataset config."""
    spec = dict(config.get('label_encoding') or {})
    kind = spec.get('kind') or KIND_BY_FORMAT.get(config.get('format'))
    if kind is None:
        raise ValueError(f"no label encoding for format {config.get('format')!r}")
    encoding = {'kind': kind}
    for field in ('read_as', 'other_values', 'non_class_values'):
        if spec.get(field):
            encoding[field] = spec[field]
    class_map = _class_map(config)

    if kind in NAME_KINDS:
        if spec.get('values'):
            by_class = {}
            for source, name in spec['values'].items():
                by_class.setdefault(str(name), []).append(str(source))
            source_values = lambda name: by_class.get(name, [])
        else:
            source_values = lambda name: _default_name_values(class_map, name)
        note = spec.get('note') or KIND_NOTES.get(kind)
        if note:
            encoding['note'] = note
        return encoding, source_values

    excluded = _excluded(config)
    values = _int_keyed(spec.get('values') or {k: v for k, v in class_map.items() if str(k) not in excluded})
    groups = _split_class_maps(config, class_map) if kind == 'yolo_class_index' else None
    if groups:
        encoding['values_by_split'] = [
            {'splits': g['splits'], 'values': {str(k): v for k, v in sorted(g['values'].items())}} for g in groups
        ]
    if spec.get('note'):
        encoding['note'] = spec['note']

    by_class = {}
    if not groups:
        for value, name in sorted(values.items()):
            by_class.setdefault(name, []).append(value)
    return encoding, lambda name: by_class.get(name, [])


def apply_label_encoding(metadata, config):
    encoding, source_values = build_label_encoding(config)
    schema_names = {cls.get('name') for block in metadata.get('annotation_schema') or []
                    for cls in block.get('classes') or []}
    named = {str(v) for v in ((config.get('label_encoding') or {}).get('values') or {}).values()}
    if named - schema_names:
        raise ValueError(f'label_encoding.values names classes missing from annotation_schema: '
                         f'{sorted(named - schema_names)}')
    counts = (metadata.get('statistics') or {}).get('class_distribution') or {}
    for block in metadata.get('annotation_schema') or []:
        block['label_encoding'] = encoding
        for cls in block.get('classes') or []:
            if cls.get('instances') is None and cls.get('name') in counts:
                cls['instances'] = int(counts[cls['name']])
            values = source_values(cls.get('name'))
            if values:
                cls['source_values'] = values
            else:
                cls.pop('source_values', None)
    return metadata


def _dump(data, template_text):
    body = template_text.lstrip('﻿')
    newline = '\r\n' if '\r\n' in body else '\n'
    text = json.dumps(data, indent=2, ensure_ascii=body.isascii()).replace('\n', newline)
    if body.endswith('\n'):
        text += newline
    return ('﻿' if template_text.startswith('﻿') else '') + text


def finalize(config_path, package_dir):
    config = yaml.safe_load(Path(config_path).read_text(encoding='utf-8-sig'))
    metadata_path = Path(package_dir) / 'METADATA.json'
    raw = metadata_path.read_text(encoding='utf-8')
    metadata = json.loads(raw.lstrip('﻿'))
    apply_label_encoding(metadata, config)
    registry_path = Path(package_dir) / 'scripts' / 'label_taxonomy_registry.json'
    conform_metadata(metadata, load_registry(registry_path) if registry_path.exists() else None)
    text = _dump(metadata, raw)
    if text != raw:
        metadata_path.write_text(text, encoding='utf-8', newline='')
    return text != raw


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', required=True)
    parser.add_argument('--package', required=True)
    args = parser.parse_args()
    changed = finalize(args.config, args.package)
    print(f"{'Finalized' if changed else 'Already final'}: {args.package}")


if __name__ == '__main__':
    main()
