"""Registry-backed helpers for METADATA.json class taxonomies.

The label taxonomy registry is the single source of truth for every field that
describes a canonical class (display name, family, roles, status). Dataset
metadata only decides which source labels map to which canonical class.
`conform_metadata` enforces that split; `validate_metadata` reports violations.
"""

import json
import re
from pathlib import Path

REGISTRY_PATH = Path(__file__).with_name('label_taxonomy_registry.json')

# Fields owned by the registry; dataset metadata must not override them.
REGISTRY_OWNED_FIELDS = (
    'display_name',
    'description',
    'damage_family',
    'damage_subtype',
    'role',
    'semantic_role',
    'training_role',
    'status',
)

# Registry-owned fields that only some classes carry; absent in the registry means absent in metadata.
OPTIONAL_REGISTRY_FIELDS = ('resolved_attributes',)

LEGACY_MAPPING_TYPES = {'codebook-based': 'codebook'}
# Confidence for a derived mapping when the dataset sets none; a dataset may state its own.
DEFAULT_MAPPING_CONFIDENCE = {'exact': 'high', 'normalized': 'high', 'codebook': 'high'}
LEGACY_SCHEMA_TYPES = {'image_level_label': 'classification'}

SCHEMA_TYPE_TASKS = {
    'classification': 'classification',
    'bounding_box': 'object_detection',
    'segmentation_mask': 'segmentation',
}

# How a source dataset encodes each class in its annotation files, mapped to the type of
# the source_values every class must list.
LABEL_ENCODING_KINDS = {
    'mask_pixel_value': int,
    'yolo_class_index': int,
    'coco_category_id': int,
    'label_name': str,
    'folder_name': str,
    'mask_file_per_class': str,
}
NON_CLASS_TRAINING_ROLES = {'background', 'ignore'}

# Key order for class entries, so packages built by different scripts serialize identically.
TAXONOMY_KEY_ORDER = (
    'canonical_name', 'display_name', 'damage_family', 'damage_subtype', 'role', 'semantic_role',
    'training_role', 'status', 'is_damage_target', 'aliases', 'source_labels', 'taxonomy_source',
    'taxonomy_unresolved', 'mapping_type', 'mapping_confidence', 'description', 'mapping_note',
    'resolved_attributes',
)
SCHEMA_CLASS_KEY_ORDER = ('id', 'name', 'description', 'color', 'canonical_name', 'instances', 'source_values')


def load_registry(path=REGISTRY_PATH):
    with Path(path).open('r', encoding='utf-8-sig') as f:
        return json.load(f)


_DEFAULT_REGISTRY = None


def registry_roles(canonical_name):
    """(semantic_role, training_role) of a canonical class in the default registry, or None if it is not there."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = _canonical_index(load_registry())
    entry = _DEFAULT_REGISTRY.get(str(canonical_name or '').strip())
    if entry is None:
        return None
    return entry.get('semantic_role'), entry.get('training_role')


def norm_label(value):
    return re.sub(r'[\s_\-]+', ' ', str(value or '').strip().lower())


def _canonical_index(registry):
    return {c['canonical_name']: c for c in registry.get('canonical_classes', []) if c.get('canonical_name')}


def _primary_task(metadata):
    project = metadata.get('project_context') or {}
    task = project.get('task') or project.get('task_type') or ''
    return str(task).split(',')[0].strip().lower()


def _schema_classes(metadata):
    for block in metadata.get('annotation_schema') or []:
        for cls in block.get('classes') or []:
            yield block, cls


def _target_families(classes):
    families = []
    for cls in classes:
        family = cls.get('damage_family')
        if cls.get('training_role') == 'target' and family and family not in families:
            families.append(family)
    return families


def registry_class_meta(canonical_name, registry=None):
    """Registry-owned fields for one canonical class, for scripts that build class_taxonomy entries."""
    registry = registry or load_registry()
    entry = _canonical_index(registry).get(canonical_name)
    if entry is None:
        raise KeyError(f"'{canonical_name}' is not in the label taxonomy registry")
    meta = {field: entry.get(field) for field in REGISTRY_OWNED_FIELDS}
    for field in OPTIONAL_REGISTRY_FIELDS:
        if field in entry:
            meta[field] = entry[field]
    meta['is_damage_target'] = entry.get('training_role') == 'target'
    return meta


def _edit_distance(a, b, limit):
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _spelling_variant(a, b):
    """True when two normalized labels differ only by a small typo or plural (not for short codes)."""
    if a == b:
        return True
    return min(len(a), len(b)) > 5 and _edit_distance(a, b, 2) <= 2


def _dataset_id(metadata):
    info = metadata.get('basic_info') or {}
    return info.get('id') or info.get('dataset_id')


def _override_for(registry, dataset_id, label):
    key = norm_label(label)
    found = None
    for item in registry.get('mapping_overrides') or []:
        if norm_label(item.get('source_label')) != key:
            continue
        scope = item.get('source_dataset_id') or '*'
        if scope == dataset_id:
            return item
        if scope == '*' and found is None:
            found = item
    return found


def derive_mapping(cls, entry, registry, dataset_id):
    """Return (mapping_type, mapping_note) for a class_taxonomy entry from its source labels.

    lossy: several distinct source labels collapse into one class;
    codebook: an opaque dataset code (e.g. RDD 'D00') resolved through a dataset codebook;
    exact: the label names the class itself; normalized: a known alias or a spelling variant;
    inferred: a dataset-specific judgement with no lexical link to the class.
    Registry overrides and codebook entries may set the type and note explicitly.
    """
    labels = [str(l) for l in (cls.get('source_labels') or []) if str(l).strip()]
    codebook = ((registry.get('dataset_codebooks') or {}).get(dataset_id) or {}).get('mappings') or {}
    codes = [codebook[l] for l in labels if l in codebook]
    notes = [c.get('mapping_note') for c in codes if c.get('mapping_note')]

    concepts = []
    for label in labels:
        key = norm_label(label)
        if label in codebook or not any(_spelling_variant(key, other) for other in concepts):
            concepts.append(key)
    if len(concepts) > 1:
        merged = ', '.join(labels)
        return 'lossy', ' '.join(notes) or f'Merges distinct source labels into one class: {merged}.'

    if len(labels) == 1:
        override = _override_for(registry, dataset_id, labels[0])
        if override and override.get('canonical_name') == cls.get('canonical_name') and override.get('mapping_type'):
            return override['mapping_type'], override.get('mapping_note')
    if codes:
        return codes[0].get('mapping_type') or 'codebook', ' '.join(notes) or None
    if not labels or not entry:
        return cls.get('mapping_type') or 'inferred', cls.get('mapping_note')

    name = entry.get('canonical_name') or ''
    exact_names = {norm_label(v) for v in (name, name.split('.')[-1], entry.get('display_name'), entry.get('damage_subtype')) if v}
    alias_names = {norm_label(a) for a in entry.get('aliases') or []}
    key = norm_label(labels[0])
    if key in exact_names:
        return 'exact', None
    if key in alias_names or any(_spelling_variant(key, n) for n in exact_names | alias_names):
        return 'normalized', None
    return 'inferred', None


def _ordered(entry, order):
    rank = {key: i for i, key in enumerate(order)}
    return dict(sorted(entry.items(), key=lambda item: rank.get(item[0], len(order))))


def _backfill_schema_canonicals(metadata, classes):
    """Point every annotation_schema class at the class_taxonomy entry that lists its name as a source label."""
    exact, normalized = {}, {}
    for cls in classes:
        for label in cls.get('source_labels') or []:
            exact.setdefault(str(label), cls.get('canonical_name'))
            normalized.setdefault(norm_label(label), cls.get('canonical_name'))
    known = {cls.get('canonical_name') for cls in classes}
    for _, schema_cls in _schema_classes(metadata):
        if schema_cls.get('canonical_name') in known and schema_cls.get('canonical_name'):
            continue
        name = schema_cls.get('name')
        target = exact.get(str(name)) or normalized.get(norm_label(name))
        if target:
            schema_cls['canonical_name'] = target


def conform_metadata(metadata, registry=None):
    """Rewrite registry-owned taxonomy fields in place and drop stale entries.

    - registry-owned fields and `is_damage_target` come from the registry;
    - annotation_schema classes without a known canonical_name get the class that lists them as a source label;
    - taxonomy entries not referenced by `annotation_schema` are removed;
    - mapping_type and mapping_note are derived from the source labels (see `derive_mapping`),
      with a default mapping_confidence when the dataset gives none;
    - aliases are the registry display name plus the dataset's own source labels;
    - source labels live only in class_taxonomy, and class entries use a fixed key order;
    - taxonomy versions and damage-type summaries follow the registry;
    - legacy annotation_schema type names are replaced by canonical ones.
    """
    if isinstance(metadata, dict):
        for block in metadata.get('annotation_schema') or []:
            if isinstance(block, dict) and block.get('type') in LEGACY_SCHEMA_TYPES:
                block['type'] = LEGACY_SCHEMA_TYPES[block['type']]

    taxonomy = metadata.get('class_taxonomy') if isinstance(metadata, dict) else None
    if not isinstance(taxonomy, dict) or not isinstance(taxonomy.get('classes'), list):
        return metadata

    registry = registry or load_registry()
    canonical = _canonical_index(registry)

    _backfill_schema_canonicals(metadata, taxonomy['classes'])
    referenced = {cls.get('canonical_name') for _, cls in _schema_classes(metadata) if cls.get('canonical_name')}
    classes = [c for c in taxonomy['classes'] if not referenced or c.get('canonical_name') in referenced]

    dataset_id = _dataset_id(metadata)
    for cls in classes:
        name = cls.get('canonical_name')
        entry = canonical.get(name)
        if entry:
            for field in REGISTRY_OWNED_FIELDS:
                cls[field] = entry.get(field)
            for field in OPTIONAL_REGISTRY_FIELDS:
                if field in entry:
                    cls[field] = entry[field]
                else:
                    cls.pop(field, None)
            cls['is_damage_target'] = entry.get('training_role') == 'target'

        mapping_type, mapping_note = derive_mapping(cls, entry, registry, dataset_id)
        cls['mapping_type'] = LEGACY_MAPPING_TYPES.get(mapping_type, mapping_type)
        if not cls.get('mapping_confidence'):
            cls['mapping_confidence'] = DEFAULT_MAPPING_CONFIDENCE.get(cls['mapping_type'], 'medium')
        if mapping_note:
            cls['mapping_note'] = mapping_note
        else:
            cls.pop('mapping_note', None)

        aliases, seen = [], set()
        for alias in [cls.get('display_name'), *(cls.get('source_labels') or [])]:
            key = norm_label(alias)
            if key and key not in seen:
                seen.add(key)
                aliases.append(alias)
        cls['aliases'] = aliases

    taxonomy['classes'] = [_ordered(cls, TAXONOMY_KEY_ORDER) for cls in classes]
    taxonomy['version'] = registry.get('version')
    for block in metadata.get('annotation_schema') or []:
        if isinstance(block, dict) and isinstance(block.get('classes'), list):
            # Source labels belong to class_taxonomy; a schema copy can only drift from it.
            block['classes'] = [
                _ordered({k: v for k, v in cls.items() if k != 'source_labels'}, SCHEMA_CLASS_KEY_ORDER)
                if isinstance(cls, dict) else cls
                for cls in block['classes']
            ]
    families = _target_families(classes)
    if 'damage_types' in taxonomy:
        taxonomy['damage_types'] = families

    project = metadata.get('project_context')
    if isinstance(project, dict):
        project['label_taxonomy_version'] = registry.get('version')
        if 'damage_types' in project:
            project['damage_types'] = families

    return metadata


def _non_class_values(encoding, where, issues):
    """Integer values the encoding reserves for background or ignore, with value_range expanded."""
    values = set()
    for item in encoding.get('non_class_values') or []:
        if 'value' in item:
            values.add(item['value'])
        elif 'value_range' in item:
            low_high = item['value_range']
            if (isinstance(low_high, list) and len(low_high) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in low_high)
                    and low_high[0] <= low_high[1]):
                values.update(range(low_high[0], low_high[1] + 1))
            else:
                issues.append(f'{where}.non_class_values: value_range {low_high!r} is not [low, high]')
        else:
            issues.append(f"{where}.non_class_values: {item.get('canonical_name')!r} has no value or value_range")
    return values


def _split_value_issues(where, groups, classes, non_class, split_names):
    issues = []
    covered, grouped = set(), {}
    for group in groups:
        splits = group.get('splits') or []
        values = group.get('values') or {}
        if not splits or not values:
            issues.append(f'{where}.values_by_split has a group without splits or values')
            continue
        for split in splits:
            if split in grouped:
                issues.append(f'{where}.values_by_split lists split {split!r} in more than one group')
            grouped[split] = values
        for key, name in values.items():
            try:
                value = int(key)
            except (TypeError, ValueError):
                issues.append(f'{where}.values_by_split {splits}: key {key!r} is not an integer')
                continue
            if value in non_class:
                issues.append(f'{where}.values_by_split {splits}: value {value} is also a non-class value')
            covered.add(name)
    if split_names:
        if set(grouped) - split_names:
            issues.append(f'{where}.values_by_split names unknown splits {sorted(set(grouped) - split_names)}')
        if split_names - set(grouped):
            issues.append(f'{where}.values_by_split does not cover splits {sorted(split_names - set(grouped))}')
    names = {c.get('name') for c in classes}
    if covered - names:
        issues.append(f'{where}.values_by_split names unknown classes {sorted(covered - names)}')
    if names - covered:
        issues.append(f'{where}.values_by_split does not cover classes {sorted(names - covered)}')
    return issues


def _valid_source_value(value, value_type):
    if value_type is str:
        return isinstance(value, str) and bool(value.strip())
    return isinstance(value, int) and not isinstance(value, bool)


def _label_encoding_issues(block, index, canonical, split_names=()):
    """Check that an annotation_schema block says how its classes appear in the source files."""
    where = f'annotation_schema[{index}].label_encoding'
    encoding = block.get('label_encoding')
    if not isinstance(encoding, dict):
        return [f'{where} is missing']
    kind = encoding.get('kind')
    if kind not in LABEL_ENCODING_KINDS:
        return [f'{where}.kind {kind!r} is not one of {sorted(LABEL_ENCODING_KINDS)}']
    value_type = LABEL_ENCODING_KINDS[kind]
    classes = block.get('classes') or []
    issues = []
    non_class = _non_class_values(encoding, where, issues)
    other = encoding.get('other_values')
    if other is not None:
        # Only a mask can map every unlisted pixel value to one class.
        if kind != 'mask_pixel_value':
            issues.append(f'{where}.other_values is only allowed for mask_pixel_value')
        elif other not in {c.get('name') for c in classes}:
            issues.append(f'{where}.other_values {other!r} is not a class of this block')
    groups = encoding.get('values_by_split')
    if groups:
        issues.extend(_split_value_issues(where, groups, classes, non_class, set(split_names)))
    else:
        seen = {}
        for cls in classes:
            values = cls.get('source_values')
            if kind == 'mask_pixel_value' and cls.get('name') == other and not values:
                continue
            if not values or not all(_valid_source_value(v, value_type) for v in values):
                issues.append(f"annotation_schema class {cls.get('name')!r} has no {value_type.__name__} source_values for {kind}")
                continue
            for value in values:
                if value in seen:
                    issues.append(f'{where}: value {value!r} is used by {seen[value]!r} and {cls.get("name")!r}')
                seen[value] = cls.get('name')
        if value_type is int:
            for value in sorted(non_class & set(seen), key=str):
                issues.append(f'{where}: non-class value {value} is also used by class {seen[value]!r}')
    for item in encoding.get('non_class_values') or []:
        entry = canonical.get(item.get('canonical_name'))
        if not entry:
            issues.append(f"{where}.non_class_values: {item.get('canonical_name')!r} is not in the registry")
        elif entry.get('training_role') not in NON_CLASS_TRAINING_ROLES:
            issues.append(f"{where}.non_class_values: {item.get('canonical_name')!r} is not a background or ignore class")
    return issues


def validate_metadata(metadata, registry=None):
    """Return a list of human-readable registry conformance issues."""
    registry = registry or load_registry()
    canonical = _canonical_index(registry)
    issues = []

    taxonomy = metadata.get('class_taxonomy') or {}
    classes = taxonomy.get('classes') or []
    version = registry.get('version')
    if taxonomy.get('version') != version:
        issues.append(f"class_taxonomy.version is {taxonomy.get('version')!r}, registry is {version!r}")
    project_version = (metadata.get('project_context') or {}).get('label_taxonomy_version')
    if project_version != version:
        issues.append(f"project_context.label_taxonomy_version is {project_version!r}, registry is {version!r}")

    task = _primary_task(metadata)
    quality_levels = set(registry.get('mapping_quality_levels') or [])
    by_name = {}
    for cls in classes:
        name = cls.get('canonical_name')
        by_name[name] = cls
        entry = canonical.get(name)
        if not entry:
            issues.append(f"canonical '{name}' is not in the registry")
            continue
        for field in REGISTRY_OWNED_FIELDS:
            if cls.get(field) != entry.get(field):
                issues.append(f"'{name}'.{field} is {cls.get(field)!r}, registry says {entry.get(field)!r}")
        if bool(cls.get('is_damage_target')) != (entry.get('training_role') == 'target'):
            issues.append(f"'{name}'.is_damage_target disagrees with training_role {entry.get('training_role')!r}")
        if task and task not in (entry.get('valid_tasks') or []):
            issues.append(f"'{name}' is not valid for task '{task}' (valid: {entry.get('valid_tasks')})")
        for field in OPTIONAL_REGISTRY_FIELDS:
            if cls.get(field) != entry.get(field):
                issues.append(f"'{name}'.{field} is {cls.get(field)!r}, registry says {entry.get(field)!r}")
        mapping_type = cls.get('mapping_type')
        if mapping_type and quality_levels and mapping_type not in quality_levels:
            issues.append(f"'{name}'.mapping_type {mapping_type!r} is not one of {sorted(quality_levels)}")
        expected_type, _ = derive_mapping(cls, entry, registry, _dataset_id(metadata))
        if mapping_type != expected_type:
            issues.append(f"'{name}'.mapping_type is {mapping_type!r}, its source labels make it {expected_type!r}")

    referenced = set()
    for block, cls in _schema_classes(metadata):
        schema_task = SCHEMA_TYPE_TASKS.get(str(block.get('type') or '').strip().lower())
        if schema_task is None:
            issues.append(f"annotation_schema type {block.get('type')!r} is not one of {sorted(SCHEMA_TYPE_TASKS)}")
        elif task and schema_task != task:
            issues.append(f"annotation_schema type {block.get('type')!r} does not match task '{task}'")
        name = cls.get('canonical_name')
        if not name:
            issues.append(f"annotation_schema class {cls.get('name')!r} has no canonical_name")
            continue
        referenced.add(name)
        if name not in by_name:
            issues.append(f"annotation_schema class {cls.get('name')!r} maps to '{name}', which is missing from class_taxonomy")
        elif cls.get('name') not in (by_name[name].get('source_labels') or []):
            issues.append(f"annotation_schema class {cls.get('name')!r} is not a source label of '{name}'")

    for name in by_name:
        if name not in referenced:
            issues.append(f"class_taxonomy entry '{name}' is not used by annotation_schema")

    split_names = list(((metadata.get('statistics') or {}).get('split') or {}).keys())
    for index, block in enumerate(metadata.get('annotation_schema') or []):
        issues.extend(_label_encoding_issues(block, index, canonical, split_names))

    owners = {}
    for cls in classes:
        for label in [*(cls.get('source_labels') or []), *(cls.get('aliases') or [])]:
            owners.setdefault(norm_label(label), set()).add(cls.get('canonical_name'))
    for label, names in sorted(owners.items()):
        if len(names) > 1:
            issues.append(f"label '{label}' resolves to several classes: {sorted(names)}")

    return issues
