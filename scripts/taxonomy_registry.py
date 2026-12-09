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

LEGACY_MAPPING_TYPES = {'codebook-based': 'codebook'}
LEGACY_SCHEMA_TYPES = {'image_level_label': 'classification'}

SCHEMA_TYPE_TASKS = {
    'classification': 'classification',
    'bounding_box': 'object_detection',
    'segmentation_mask': 'segmentation',
}


def load_registry(path=REGISTRY_PATH):
    with Path(path).open('r', encoding='utf-8-sig') as f:
        return json.load(f)


def norm_label(value):
    return re.sub(r'[\s_\-]+', ' ', str(value or '').strip().lower())


def _canonical_index(registry):
    return {c['canonical_name']: c for c in registry.get('canonical_classes', []) if c.get('canonical_name')}


def _registry_alias_owners(registry):
    owners = {}
    for c in registry.get('canonical_classes', []):
        name = c.get('canonical_name')
        for alias in [*(c.get('aliases') or []), c.get('display_name'), name]:
            key = norm_label(alias)
            if key:
                owners.setdefault(key, set()).add(name)
    return owners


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


def conform_metadata(metadata, registry=None):
    """Rewrite registry-owned taxonomy fields in place and drop stale entries.

    - registry-owned fields and `is_damage_target` come from the registry;
    - taxonomy entries not referenced by `annotation_schema` are removed;
    - aliases that name another class (in this dataset or in the registry) are removed,
      so a source label resolves to exactly one canonical class;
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
    alias_owners = _registry_alias_owners(registry)

    referenced = {cls.get('canonical_name') for _, cls in _schema_classes(metadata) if cls.get('canonical_name')}
    classes = [c for c in taxonomy['classes'] if not referenced or c.get('canonical_name') in referenced]

    source_owner = {}
    for cls in classes:
        for label in cls.get('source_labels') or []:
            source_owner.setdefault(norm_label(label), cls.get('canonical_name'))

    for cls in classes:
        name = cls.get('canonical_name')
        entry = canonical.get(name)
        if entry:
            for field in REGISTRY_OWNED_FIELDS:
                cls[field] = entry.get(field)
            cls['is_damage_target'] = entry.get('training_role') == 'target'

        mapping_type = cls.get('mapping_type')
        if mapping_type in LEGACY_MAPPING_TYPES:
            cls['mapping_type'] = LEGACY_MAPPING_TYPES[mapping_type]

        kept = []
        for alias in cls.get('aliases') or []:
            key = norm_label(alias)
            other_source = source_owner.get(key)
            if other_source and other_source != name:
                continue
            owners = alias_owners.get(key)
            if owners and name not in owners:
                continue
            if alias not in kept:
                kept.append(alias)
        if 'aliases' in cls:
            cls['aliases'] = kept

    taxonomy['classes'] = classes
    taxonomy['version'] = registry.get('version')
    families = _target_families(classes)
    if 'damage_types' in taxonomy:
        taxonomy['damage_types'] = families

    project = metadata.get('project_context')
    if isinstance(project, dict):
        project['label_taxonomy_version'] = registry.get('version')
        if 'damage_types' in project:
            project['damage_types'] = families

    return metadata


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
        mapping_type = cls.get('mapping_type')
        if mapping_type and quality_levels and mapping_type not in quality_levels:
            issues.append(f"'{name}'.mapping_type {mapping_type!r} is not one of {sorted(quality_levels)}")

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

    owners = {}
    for cls in classes:
        for label in [*(cls.get('source_labels') or []), *(cls.get('aliases') or [])]:
            owners.setdefault(norm_label(label), set()).add(cls.get('canonical_name'))
    for label, names in sorted(owners.items()):
        if len(names) > 1:
            issues.append(f"label '{label}' resolves to several classes: {sorted(names)}")

    return issues
